// ocr-quantize <in.gguf> <out.gguf> --preset q8|q6|q5|q4m|q4 | --rules <file> [--threads n]
// Quantizes the matrices of a bf16 language-model GGUF; the vision side (mmproj) stays as it is. The same input and
// rules give the same file on every machine.
// Rules are lines "<tensor> <type>", the first match decides: the type is Q8_0, Q6_K, Q5_K, Q4_K or BF16 (kept), the
// layer of a tensor a number, a range or a star: blk.*.attn_q.weight, blk.2-5.attn_q.weight. A tensor without a rule
// and a rule without a tensor are errors. Norms, the MoE router and the routing tensors of Unlimited-OCR-2 are always
// kept. Rows that are no whole number of blocks are stored zero-padded.
#include "gguf.h"
#include "quant.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace eng;

namespace {

const char * VERSION = "1";

// ---- SHA-256 (FIPS 180-4)

std::string sha256(const uint8_t * p, size_t n) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    auto rot = [](uint32_t x, int r) { return x >> r | x << (32 - r); };
    auto block = [&](const uint8_t * b) {
        uint32_t w[64], s[8];
        for (int i = 0; i < 16; i++) w[i] = (uint32_t) b[4 * i] << 24 | b[4 * i + 1] << 16 | b[4 * i + 2] << 8 | b[4 * i + 3];
        for (int i = 16; i < 64; i++)
            w[i] = w[i - 16] + (rot(w[i - 15], 7) ^ rot(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (rot(w[i - 2], 17) ^ rot(w[i - 2], 19) ^ w[i - 2] >> 10);
        memcpy(s, h, sizeof(s));
        for (int i = 0; i < 64; i++) {
            const uint32_t t1 = s[7] + (rot(s[4], 6) ^ rot(s[4], 11) ^ rot(s[4], 25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) + k[i] + w[i];
            const uint32_t t2 = (rot(s[0], 2) ^ rot(s[0], 13) ^ rot(s[0], 22)) + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
            memmove(s + 1, s, 28);
            s[4] += t1;
            s[0] = t1 + t2;
        }
        for (int i = 0; i < 8; i++) h[i] += s[i];
    };
    size_t i = 0;
    for (; n - i >= 64; i += 64) block(p + i);
    uint8_t last[128] = {};
    const size_t rest = n - i, len = rest < 56 ? 64 : 128;
    memcpy(last, p + i, rest);
    last[rest] = 0x80;
    for (int j = 0; j < 8; j++) last[len - 1 - j] = (uint8_t) ((uint64_t) n * 8 >> 8 * j);
    for (size_t j = 0; j < len; j += 64) block(last + j);
    char hex[65];
    for (int j = 0; j < 8; j++) snprintf(hex + 8 * j, 9, "%08x", h[j]);
    return hex;
}

// ---- rules

struct rule {
    std::string text, kind;        // kind: the name without its layer
    int         lo = -1, hi = -1;  // layers; -1: not a layer's tensor
    uint32_t    type = 0;
    bool        used = false;
};

bool split_layer(const std::string & name, std::string & layer, std::string & kind) {
    const size_t dot = name.find('.', 4);
    if (name.compare(0, 4, "blk.") != 0 || dot == std::string::npos) { layer.clear(); kind = name; return false; }
    layer = name.substr(4, dot - 4);
    kind = name.substr(dot + 1);
    return true;
}

bool parse_rules(const std::string & text, std::vector<rule> & rules, std::string & err) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::string name, type, more, layer;
        if (!(words >> name)) continue;
        rule r;
        if (!(words >> type) || words >> more) { err = "rule \"" + line + "\": expected <tensor> <type>"; return false; }
        for (uint32_t t : { TENSOR_Q8_0, TENSOR_Q6_K, TENSOR_Q5_K, TENSOR_Q4_K, TENSOR_BF16 })
            if (type == tensor_type_name(t)) r.type = t;
        if (!r.type) { err = "rule \"" + line + "\": unknown type"; return false; }
        if (split_layer(name, layer, r.kind)) {
            int used = 0;
            if (layer == "*") { r.lo = 0; r.hi = 1 << 30; }
            else if (sscanf(layer.c_str(), "%d-%d%n", &r.lo, &r.hi, &used) == 2 && used == (int) layer.size()) {}
            else if (sscanf(layer.c_str(), "%d%n", &r.lo, &used) == 1 && used == (int) layer.size()) r.hi = r.lo;
            else { err = "rule \"" + line + "\": bad layer"; return false; }
        }
        r.text = name + " " + type;
        rules.push_back(r);
    }
    return true;
}

rule * find_rule(std::vector<rule> & rules, const std::string & name) {
    std::string layer, kind;
    const int il = split_layer(name, layer, kind) ? atoi(layer.c_str()) : -1;
    for (rule & r : rules) if (r.kind == kind && r.lo <= il && il <= r.hi) return &r;
    return nullptr;
}

// these decide which weights run at all, or hold no matrix
bool always_kept(const std::string & name) {
    std::string layer, kind;
    split_layer(name, layer, kind);
    const std::string norm = "_norm.weight";
    return kind == "ffn_gate_inp.weight" || kind.compare(0, 5, "dash_") == 0 ||
           (kind.size() >= norm.size() && kind.compare(kind.size() - norm.size(), norm.size(), norm) == 0);
}

// One type for every matrix, or q4m: Q4_K for the routed experts (their down matrices Q5_K) and the token table, Q6_K
// for the rest.
bool preset_rules(const std::string & preset, std::string & text) {
    const char * type = preset == "q8" ? "Q8_0" : preset == "q6" ? "Q6_K" : preset == "q5" ? "Q5_K" : preset == "q4" ? "Q4_K" : nullptr;
    if (!type && preset != "q4m") return false;
    for (const char * name : { "output", "token_embd", "blk.*.attn_q", "blk.*.attn_k", "blk.*.attn_v", "blk.*.attn_output",
                               "blk.*.ffn_up", "blk.*.ffn_gate", "blk.*.ffn_down", "blk.*.ffn_up_shexp", "blk.*.ffn_gate_shexp",
                               "blk.*.ffn_down_shexp", "blk.*.ffn_up_exps", "blk.*.ffn_gate_exps", "blk.*.ffn_down_exps" }) {
        const std::string n = name;
        const char * mixed = n == "blk.*.ffn_down_exps" ? "Q5_K" : n == "token_embd" || n.find("_exps") != std::string::npos ? "Q4_K" : "Q6_K";
        text += n + ".weight " + (type ? type : mixed) + "\n";
    }
    return true;
}

// llama.cpp's number for a file that is mostly of one type
uint32_t file_type(uint32_t type) {
    switch (type) {
        case TENSOR_Q8_0: return 7;
        case TENSOR_Q4_K: return 14;
        case TENSOR_Q5_K: return 16;
        case TENSOR_Q6_K: return 18;
        default: return 32;
    }
}

// ---- writing

template <typename T> void put(std::string & s, T v) { s.append((const char *) &v, sizeof(v)); }
void put_str(std::string & s, const std::string & v) { put<uint64_t>(s, v.size()); s += v; }

struct out_tensor {
    std::string           name;
    const gguf_tensor *   in;
    std::vector<uint64_t> dims;
    uint32_t              type;
    uint64_t              bytes;
};

// rows of a bf16 matrix into blocks; false if a weight is not finite
bool quantize_tensor(const out_tensor & t, uint8_t * out, int n_threads) {
    const size_t width = t.in->dims[0], stored = t.dims[0], rows = t.in->count() / width, row_bytes = t.bytes / rows;
    std::atomic<size_t> next{ 0 };
    std::atomic<bool> finite{ true };
    auto work = [&] {
        std::vector<float> x(stored, 0.f);
        const size_t step = 64;
        for (size_t r0; (r0 = next.fetch_add(step)) < rows;)
            for (size_t r = r0; r < std::min(rows, r0 + step); r++) {
                const uint8_t * p = t.in->data + r * width * 2;
                for (size_t i = 0; i < width; i++) {
                    uint16_t v;
                    memcpy(&v, p + 2 * i, 2);
                    x[i] = bf16_to_f32(v);
                    if ((v & 0x7f80) == 0x7f80) finite = false;
                }
                quantize_row(t.type, x.data(), out + r * row_bytes, stored);
            }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < n_threads; i++) pool.emplace_back(work);
    work();
    for (auto & th : pool) th.join();
    return finite;
}

int fail(const std::string & msg) { fprintf(stderr, "ocr-quantize: %s\n", msg.c_str()); return 1; }

} // namespace

int main(int argc, char ** argv) {
    std::string in_path, out_path, preset, rules_path, err;
    int n_threads = std::max(1u, std::thread::hardware_concurrency());
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--preset") preset = val();
        else if (a == "--rules") rules_path = val();
        else if (a == "--threads") n_threads = std::max(1, atoi(val()));
        else if (a[0] != '-' && in_path.empty()) in_path = a;
        else if (a[0] != '-' && out_path.empty()) out_path = a;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (out_path.empty() || preset.empty() == rules_path.empty()) {
        fprintf(stderr, "usage: ocr-quantize <in.gguf> <out.gguf> --preset q8|q6|q5|q4m|q4 | --rules <file> [--threads n]\n");
        return 2;
    }

    std::string text;
    if (!preset.empty()) {
        if (!preset_rules(preset, text)) return fail("unknown preset " + preset);
    } else {
        std::ifstream f(rules_path);
        if (!f) return fail("cannot open " + rules_path);
        std::stringstream ss;
        ss << f.rdbuf();
        text = ss.str();
        preset = "custom";
    }
    std::vector<rule> rules;
    if (!parse_rules(text, rules, err)) return fail(err);

    gguf_file in;
    if (!in.open(in_path, err)) return fail(err);
    std::error_code ec;
    if (std::filesystem::equivalent(in_path, out_path, ec)) return fail("input and output are the same file");
    if (in.kv("ocr_engine.quantize.version")) return fail(in_path + " is quantized already");

    // the tensors in the order of the file
    std::vector<out_tensor> tensors;
    for (const auto & it : in.tensors()) tensors.push_back({ it.first, &it.second, it.second.dims, it.second.type, 0 });
    std::sort(tensors.begin(), tensors.end(), [](const out_tensor & a, const out_tensor & b) {
        return a.in->offset != b.in->offset ? a.in->offset < b.in->offset : a.name < b.name; });
    uint64_t by_type[32] = {};
    for (out_tensor & t : tensors) {
        if (!always_kept(t.name)) {
            rule * r = find_rule(rules, t.name);
            if (!r) return fail("no rule for tensor " + t.name);
            if (t.type != TENSOR_BF16 || t.dims.size() < 2) return fail("tensor " + t.name + " is not a bf16 matrix");
            r->used = true;
            t.type = r->type;
            t.dims[0] = quant_stored_width(t.type, t.dims[0]);
        }
        uint64_t n = 1;
        for (uint64_t d : t.dims) n *= d;
        const quant_format f = quant_format_of(t.type);
        if (f.n) t.bytes = n / f.n * f.bytes;
        else if (t.type == TENSOR_F32) t.bytes = n * 4;
        else if (t.type == TENSOR_BF16 || t.type == TENSOR_F16) t.bytes = n * 2;
        else return fail("tensor " + t.name + " has a type this tool does not know");
        by_type[t.type] += t.bytes;
    }
    for (const rule & r : rules) if (!r.used) return fail("rule \"" + r.text + "\" matches no tensor");
    const uint32_t most = (uint32_t) (std::max_element(by_type, by_type + 32) - by_type);

    // header: the keys of the input as they are, but for the file type, and ours
    std::string kv((const char *) in.base() + 24, in.kv_end() - 24);
    if (const gguf_kv * k = in.kv("general.file_type"); k && k->type == GGUF_U32) {
        const uint32_t v = file_type(most);
        memcpy(&kv[k->data - in.base() - 24], &v, 4);
    }
    uint64_t n_kv;
    memcpy(&n_kv, in.base() + 16, 8);
    std::string table;
    for (const rule & r : rules) table += r.text + "\n";
    const std::pair<const char *, std::string> added[] = {
        { "ocr_engine.quantize.version", VERSION }, { "ocr_engine.quantize.preset", preset },
        { "ocr_engine.quantize.rules", table }, { "ocr_engine.quantize.input_sha256", sha256(in.base(), in.size()) } };
    for (const auto & a : added) {
        put_str(kv, a.first);
        put<uint32_t>(kv, GGUF_STR);
        put_str(kv, a.second);
        n_kv++;
    }
    int64_t align = 32;
    in.get_int("general.alignment", align);
    auto pad = [&](uint64_t n) { return (n + align - 1) / align * align; };
    std::string head = "GGUF";
    put<uint32_t>(head, 3);
    put<uint64_t>(head, tensors.size());
    put<uint64_t>(head, n_kv);
    head += kv;
    uint64_t offset = 0;
    for (const out_tensor & t : tensors) {
        put_str(head, t.name);
        put<uint32_t>(head, t.dims.size());
        for (uint64_t d : t.dims) put<uint64_t>(head, d);
        put<uint32_t>(head, t.type);
        put<uint64_t>(head, offset);
        offset += pad(t.bytes);
    }
    head.resize(pad(head.size()), '\0');

    const std::string part = out_path + ".part";
    FILE * f = fopen(part.c_str(), "wb");
    if (!f) return fail("cannot write " + part);
    auto give_up = [&](const std::string & msg) { fclose(f); remove(part.c_str()); return fail(msg); };
    bool ok = fwrite(head.data(), 1, head.size(), f) == head.size();
    std::vector<uint8_t> buf;
    for (const out_tensor & t : tensors) {
        if (!ok) break;
        const uint8_t * data = t.in->data;
        if (quant_format_of(t.type).n) {
            buf.resize(t.bytes);
            if (!quantize_tensor(t, buf.data(), n_threads)) return give_up("tensor " + t.name + " has a weight that is not finite");
            data = buf.data();
        }
        const std::string zeros(pad(t.bytes) - t.bytes, '\0');
        ok = fwrite(data, 1, t.bytes, f) == t.bytes && fwrite(zeros.data(), 1, zeros.size(), f) == zeros.size();
    }
    if (!ok) return give_up("cannot write " + part);
    if (fclose(f) != 0) { remove(part.c_str()); return fail("cannot write " + part); }
    std::filesystem::rename(part, out_path, ec);
    if (ec) return fail("cannot rename " + part);

    for (uint32_t t = 0; t < 32; t++) if (by_type[t]) printf("%-5s %8.1f MB\n", tensor_type_name(t), by_type[t] / 1e6);
    printf("%s: %.1f MB\n", out_path.c_str(), (head.size() + offset) / 1e6);
    return 0;
}
