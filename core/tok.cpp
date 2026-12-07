// Parts follow llama.cpp (MIT): src/llama-vocab.cpp (llm_tokenizer_bpe_session, tokenizer_st_partition, token_to_piece) and src/unicode.cpp (byte-level alphabet, regex split by offsets).
#include "tok.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <queue>
#include <set>

namespace eng {

namespace {

// Unicode 14.0.0, what the regex engine of the release's tokenizers 0.20.3 knows. Later tokenizers builds class
// the code points assigned since then, so the two disagree on text that holds them.
#include "tok_unicode.inc"

// tokenizer.ggml.token_type values the family uses
enum : uint8_t { TOKEN_NORMAL = 1, TOKEN_CONTROL = 3, TOKEN_USER = 4, TOKEN_UNUSED = 5 };

// what the pre-tokenizer regexes tell apart; the first six are the classes of the table
enum : uint8_t { K_OTHER, K_L, K_M, K_N, K_P, K_S, K_SPACE, K_NEWLINE };

// One code point from s[0..n). Every maximal ill-formed part reads as one U+FFFD, which is what Python's
// errors="replace" and Rust's from_utf8_lossy (HF decode) do.
size_t utf8_next(const uint8_t * s, size_t n, uint32_t & cp) {
    const uint8_t b = s[0];
    if (b < 0x80) { cp = b; return 1; }
    size_t  len;
    uint8_t lo = 0x80, hi = 0xbf;   // bounds of the second byte: no overlong forms, no surrogates, nothing above U+10FFFF
    if (b >= 0xc2 && b <= 0xdf) {
        len = 2; cp = b & 0x1f;
    } else if (b >= 0xe0 && b <= 0xef) {
        len = 3; cp = b & 0x0f;
        if (b == 0xe0) lo = 0xa0;
        if (b == 0xed) hi = 0x9f;
    } else if (b >= 0xf0 && b <= 0xf4) {
        len = 4; cp = b & 0x07;
        if (b == 0xf0) lo = 0x90;
        if (b == 0xf4) hi = 0x8f;
    } else {
        cp = 0xfffd;
        return 1;
    }
    for (size_t i = 1; i < len; i++) {
        if (i >= n || s[i] < lo || s[i] > hi) { cp = 0xfffd; return i; }
        cp = cp << 6 | (s[i] & 0x3f);
        lo = 0x80; hi = 0xbf;
    }
    return len;
}

void append_utf8(std::string & s, uint32_t cp) {
    if (cp < 0x80) {
        s += (char) cp;
    } else if (cp < 0x800) {
        s += (char) (0xc0 | cp >> 6);
        s += (char) (0x80 | (cp & 0x3f));
    } else if (cp < 0x10000) {
        s += (char) (0xe0 | cp >> 12);
        s += (char) (0x80 | (cp >> 6 & 0x3f));
        s += (char) (0x80 | (cp & 0x3f));
    } else {
        s += (char) (0xf0 | cp >> 18);
        s += (char) (0x80 | (cp >> 12 & 0x3f));
        s += (char) (0x80 | (cp >> 6 & 0x3f));
        s += (char) (0x80 | (cp & 0x3f));
    }
}

// GPT-2 byte-level alphabet: printable Latin-1 stands for itself, the other 68 bytes are U+0100..U+0143
int byte_of(uint32_t cp) {
    if ((cp >= 0x21 && cp <= 0x7e) || (cp >= 0xa1 && cp <= 0xff && cp != 0xad)) return (int) cp;
    if (cp >= 0x100 && cp <= 0x120) return (int) cp - 0x100;
    if (cp >= 0x121 && cp <= 0x142) return (int) cp - 0x121 + 0x7f;
    return cp == 0x143 ? 0xad : -1;
}

// appends the bytes a vocabulary spelling stands for; false if it is not written in the alphabet
bool byte_level_decode(std::string_view spelling, std::string & out) {
    for (size_t i = 0; i < spelling.size(); ) {
        uint32_t cp;
        i += utf8_next((const uint8_t *) spelling.data() + i, spelling.size() - i, cp);
        const int b = byte_of(cp);
        if (b < 0) return false;
        out += (char) b;
    }
    return true;
}

// \s of Oniguruma, the regex engine of HF tokenizers: Unicode White_Space
bool is_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0d) || cp == 0x20 || cp == 0x85 || cp == 0xa0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

uint8_t kind_of(uint32_t cp) {
    if (cp == '\r' || cp == '\n') return K_NEWLINE;
    if (is_space(cp)) return K_SPACE;
    return std::upper_bound(std::begin(unicode_runs), std::end(unicode_runs), cp << 3 | 7)[-1] & 7;
}

bool is_alpha(uint32_t cp) { return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'); }
bool is_punct(uint32_t cp) { return (cp >= '!' && cp <= '/') || (cp >= ':' && cp <= '@') || (cp >= '[' && cp <= '`') || (cp >= '{' && cp <= '~'); }
bool is_lm(uint8_t k) { return k == K_L || k == K_M; }
bool is_ps(uint8_t k) { return k == K_P || k == K_S; }
bool is_ws(uint8_t k) { return k >= K_SPACE; }

// A matcher is one regex of the pre-tokenizer, written out: the length of its match at position i of a piece of
// n code points, 0 if there is none.
using matcher = size_t (*)(const uint32_t * cp, const uint8_t * kind, size_t n, size_t i);

// \p{N}{1,3}
size_t match_number(const uint32_t *, const uint8_t * kind, size_t n, size_t i) {
    size_t j = i;
    while (j < n && j < i + 3 && kind[j] == K_N) j++;
    return j - i;
}

// [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+
size_t match_cjk(const uint32_t * cp, const uint8_t *, size_t n, size_t i) {
    size_t j = i;
    while (j < n && ((cp[j] >= 0x4e00 && cp[j] <= 0x9fa5) || (cp[j] >= 0x3040 && cp[j] <= 0x30ff))) j++;
    return j - i;
}

// [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// The engine backtracks, so the first alternative that can match wins, not the longest.
size_t match_word(const uint32_t * cp, const uint8_t * kind, size_t n, size_t i) {
    size_t j = i + 1;
    if (is_punct(cp[i]) && j < n && is_alpha(cp[j])) {
        while (j < n && is_alpha(cp[j])) j++;
        return j - i;
    }
    const bool lead = kind[i] != K_NEWLINE && kind[i] != K_L && !is_ps(kind[i]);
    if (is_lm(kind[i]) || (lead && j < n && is_lm(kind[j]))) {
        while (j < n && is_lm(kind[j])) j++;
        return j - i;
    }
    j = cp[i] == ' ' ? i + 1 : i;
    if (j < n && is_ps(kind[j])) {
        while (j < n && is_ps(kind[j])) j++;
        while (j < n && kind[j] == K_NEWLINE) j++;
        return j - i;
    }
    if (!is_ws(kind[i])) return 0;
    size_t end = i, newline = 0;   // end of the whitespace run, one past its last newline
    for (; end < n && is_ws(kind[end]); end++) {
        if (kind[end] == K_NEWLINE) newline = end + 1;
    }
    if (newline) return newline - i;                // \s*[\r\n]+
    if (end == n || end - i == 1) return end - i;   // \s+(?!\S) at the piece end, \s+ for a lone one
    return end - i - 1;                             // \s+(?!\S) gives back the one before a non-space
}

// HF Split with behavior Isolated, run on every piece: each match becomes a piece and so does the text between
// two matches. A regex sees only its piece, so the lookahead of match_word ends at the piece end.
void split(const std::vector<uint32_t> & cps, const std::vector<uint8_t> & kinds, std::vector<size_t> & ends, matcher match) {
    std::vector<size_t> out;
    size_t begin = 0;
    for (const size_t end : ends) {
        size_t rest = begin;   // start of the text no match has taken yet
        for (size_t i = begin; i < end; ) {
            const size_t len = match(cps.data() + begin, kinds.data() + begin, end - begin, i - begin);
            if (len == 0) { i++; continue; }
            if (i > rest) out.push_back(i);
            out.push_back(i + len);
            i += len;
            rest = i;
        }
        if (end > rest) out.push_back(end);
        begin = end;
    }
    ends.swap(out);
}

uint64_t pair_key(int32_t left, int32_t right) { return (uint64_t) left << 32 | (uint32_t) right; }

} // namespace

bool tokenizer::load(const gguf_file & f, std::string & err) {
    std::string_view s;
    if (!f.get_str("tokenizer.ggml.model", s) || s != "gpt2" || !f.get_str("tokenizer.ggml.pre", s) || s != "deepseek-v3") {
        err = "tokenizer: only the gpt2 model with the deepseek-v3 pre-tokenizer is supported";
        return false;
    }
    std::vector<std::string_view> tokens, merges;
    uint64_t n_types = 0;
    const uint8_t * types = f.get_arr("tokenizer.ggml.token_type", GGUF_I32, n_types);
    if (!f.get_strs("tokenizer.ggml.tokens", tokens) || !f.get_strs("tokenizer.ggml.merges", merges) || !types || n_types != tokens.size()) {
        err = "tokenizer: tokens, token types or merges are missing";
        return false;
    }
    const int64_t n = (int64_t) tokens.size();
    int64_t bos = -1, eos = -1, pad = -1;
    f.get_int("tokenizer.ggml.bos_token_id", bos);
    f.get_int("tokenizer.ggml.eos_token_id", eos);
    f.get_int("tokenizer.ggml.padding_token_id", pad);
    if (bos < 0 || bos >= n || eos < 0 || eos >= n || pad >= n) {
        err = "tokenizer: bos, eos or padding token id is missing or out of range";
        return false;
    }
    bos_ = (int32_t) bos; eos_ = (int32_t) eos; pad_ = (int32_t) pad;

    type_.resize(n);
    offs_.assign(1, 0);
    std::fill(std::begin(byte_id_), std::end(byte_id_), -1);
    for (int64_t i = 0; i < n; i++) {
        int32_t t;
        memcpy(&t, types + 4 * i, 4);
        if (t != TOKEN_NORMAL && t != TOKEN_CONTROL && t != TOKEN_USER && t != TOKEN_UNUSED) {
            err = "tokenizer: token type " + std::to_string(t) + " is not supported";
            return false;
        }
        type_[i] = (uint8_t) t;
        const size_t at = text_.size();
        const bool decoded = t == TOKEN_NORMAL && byte_level_decode(tokens[i], text_);
        if (!decoded) {
            text_.resize(at);
            text_ += tokens[i];
        }
        if (decoded && text_.size() - at == 1) byte_id_[(uint8_t) text_[at]] = (int32_t) i;
        offs_.push_back((uint32_t) text_.size());
    }
    if (std::find(std::begin(byte_id_), std::end(byte_id_), -1) != std::end(byte_id_)) {
        err = "tokenizer: the vocabulary has no token for some single byte";
        return false;
    }

    std::set<size_t, std::greater<size_t>> lens;
    for (int32_t i = 0; i < n; i++) {
        const std::string_view text = token_text(i);
        ids_.emplace(text, i);
        if ((type_[i] != TOKEN_CONTROL && type_[i] != TOKEN_USER) || text.empty()) continue;
        control_.emplace(text, i);
        control_lead_[(uint8_t) text[0]] = true;
        user_lead_[(uint8_t) text[0]] |= type_[i] == TOKEN_USER;
        lens.insert(text.size());
    }
    control_lens_.assign(lens.begin(), lens.end());

    // the merges are written in the GGUF spelling of the tokens
    std::unordered_map<std::string_view, int32_t> spelled;
    spelled.reserve(n);
    for (int32_t i = 0; i < n; i++) spelled.emplace(tokens[i], i);
    merges_.reserve(merges.size());
    std::string both;
    for (size_t rank = 0; rank < merges.size(); rank++) {
        const std::string_view m = merges[rank];
        const size_t sep = m.find(' ', 1);
        const auto left = spelled.find(m.substr(0, sep));
        const auto right = sep == m.npos ? spelled.end() : spelled.find(m.substr(sep + 1));
        if (left == spelled.end() || right == spelled.end()) {
            err = "tokenizer: merge " + std::to_string(rank) + " names a token that is not in the vocabulary";
            return false;
        }
        both.assign(left->first).append(right->first);
        const auto merged = spelled.find(both);
        if (merged == spelled.end()) {
            err = "tokenizer: merge " + std::to_string(rank) + " makes a token that is not in the vocabulary";
            return false;
        }
        merges_[pair_key(left->second, right->second)] = { (int32_t) rank, merged->second };
    }
    return true;
}

int32_t tokenizer::token_id(std::string_view text) const {
    const auto it = ids_.find(text);
    return it == ids_.end() ? -1 : it->second;
}

std::string_view tokenizer::token_text(int32_t id) const {
    if (id < 0 || id >= n_vocab()) return {};
    return std::string_view(text_).substr(offs_[id], offs_[id + 1] - offs_[id]);
}

// the longest control or user-defined token s starts with, -1 if none: HF finds added tokens leftmost-longest.
// users_only: what HF still finds with split_special_tokens, its added tokens that are not special
int32_t tokenizer::control_at(std::string_view s, bool users_only) const {
    for (const size_t len : control_lens_) {
        if (len > s.size()) continue;
        const auto it = control_.find(s.substr(0, len));
        if (it != control_.end() && (!users_only || type_[it->second] == TOKEN_USER)) return it->second;
    }
    return -1;
}

std::vector<int32_t> tokenizer::encode(std::string_view text, bool add_bos, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_);
    size_t begin = 0;   // start of the text not encoded yet
    const bool * lead = parse_special ? control_lead_ : user_lead_;
    for (size_t i = 0; i < text.size(); ) {
        const int32_t id = lead[(uint8_t) text[i]] ? control_at(text.substr(i), !parse_special) : -1;
        if (id < 0) { i++; continue; }
        encode_plain(text.substr(begin, i - begin), out);
        out.push_back(id);
        i += token_text(id).size();
        begin = i;
    }
    encode_plain(text.substr(begin), out);
    return out;
}

void tokenizer::encode_plain(std::string_view text, std::vector<int32_t> & out) const {
    if (text.empty()) return;
    std::vector<uint32_t> cps;
    std::vector<uint8_t>  kinds;
    for (size_t i = 0; i < text.size(); ) {
        uint32_t cp;
        i += utf8_next((const uint8_t *) text.data() + i, text.size() - i, cp);
        cps.push_back(cp);
        kinds.push_back(kind_of(cp));
    }
    // the three Split steps of the pre-tokenizer, each refining the pieces of the one before
    std::vector<size_t> ends{ cps.size() };
    split(cps, kinds, ends, match_number);
    split(cps, kinds, ends, match_cjk);
    split(cps, kinds, ends, match_word);

    std::string word;
    size_t begin = 0;
    for (const size_t end : ends) {
        word.clear();
        for (size_t i = begin; i < end; i++) append_utf8(word, cps[i]);
        bpe(word, out);
        begin = end;
    }
}

// The merge loop of HF tokenizers (Word::merge_all): always the pair of lowest rank, the leftmost one on a tie.
void tokenizer::bpe(std::string_view word, std::vector<int32_t> & out) const {
    struct symbol { int32_t id, prev, next; };   // id -1 once merged into its left neighbour
    struct bigram {
        int32_t rank, pos, id;
        bool operator<(const bigram & o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
    };
    const int32_t n = (int32_t) word.size();
    std::vector<symbol> syms(n);
    std::priority_queue<bigram> queue;
    const auto push = [&](int32_t pos) {
        const int32_t next = syms[pos].next;
        if (next < 0) return;
        const auto it = merges_.find(pair_key(syms[pos].id, syms[next].id));
        if (it != merges_.end()) queue.push({ it->second.rank, pos, it->second.id });
    };
    for (int32_t i = 0; i < n; i++) syms[i] = { byte_id_[(uint8_t) word[i]], i - 1, i + 1 < n ? i + 1 : -1 };
    for (int32_t i = 0; i < n; i++) push(i);

    while (!queue.empty()) {
        const bigram top = queue.top();
        queue.pop();
        symbol & left = syms[top.pos];
        if (left.id < 0 || left.next < 0) continue;
        symbol & right = syms[left.next];
        // entries queued for a pair that has changed since are stale
        const auto it = merges_.find(pair_key(left.id, right.id));
        if (it == merges_.end() || it->second.id != top.id) continue;
        left.id = top.id;
        right.id = -1;
        left.next = right.next;
        if (left.next >= 0) syms[left.next].prev = top.pos;
        if (left.prev >= 0) push(left.prev);
        push(top.pos);
    }
    for (const symbol & sym : syms) {
        if (sym.id >= 0) out.push_back(sym.id);
    }
}

std::string tokenizer::decode(const int32_t * ids, size_t n, bool render_special) const {
    std::string bytes;
    for (size_t i = 0; i < n; i++) {
        const int32_t id = ids[i];
        if (id < 0 || id >= n_vocab() || type_[id] == TOKEN_UNUSED || (type_[id] == TOKEN_CONTROL && !render_special)) continue;
        bytes += token_text(id);
    }
    std::string out;
    out.reserve(bytes.size());
    for (size_t i = 0; i < bytes.size(); ) {
        uint32_t cp;
        i += utf8_next((const uint8_t *) bytes.data() + i, bytes.size() - i, cp);
        append_utf8(out, cp);
    }
    return out;
}

} // namespace eng
