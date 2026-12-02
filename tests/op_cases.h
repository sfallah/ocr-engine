// The per-op reference cases of goldens/ops/index.txt, and the fixture GPU tests share.
#pragma once

#include "backend.h"
#include "npy.h"

#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct op_case {
    std::string op, name;
    std::map<std::string, std::string> in, out, par;   // role -> file, key -> value
    std::vector<std::string> w;                        // "mmproj:<tensor>" or "lm:<tensor>", in the order listed
};

static inline std::vector<op_case> op_cases_load(const std::string & dir) {
    std::vector<op_case> cases;
    std::ifstream f(dir + "/index.txt");
    std::string line;
    auto pairs = [](const std::string & s, std::map<std::string, std::string> & m) {
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, ',')) m[item.substr(0, item.find(':'))] = item.substr(item.find(':') + 1);
    };
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        op_case c;
        std::string field;
        ss >> c.op >> c.name;
        while (ss >> field) {
            const std::string key = field.substr(0, field.find('=')), val = field.substr(field.find('=') + 1);
            if (key == "in") pairs(val, c.in);
            else if (key == "out") pairs(val, c.out);
            else if (key == "w") { std::stringstream ws(val); std::string t; while (std::getline(ws, t, ',')) if (t != "-") c.w.push_back(t); }
            else c.par[key] = val;
        }
        cases.push_back(c);
    }
    return cases;
}

struct op_diff { double rel, max_abs; };

static inline op_diff op_compare(const float * a, const float * ref, size_t n) {
    double mx = 0, num = 0, den = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double) a[i] - ref[i];
        mx = std::max(mx, std::fabs(d));
        num += d * d;
        den += (double) ref[i] * ref[i];
    }
    return { den > 0 ? std::sqrt(num / den) : std::sqrt(num), mx };
}

// both model files opened and bound to the device
struct op_env {
    eng::gguf_file mm, lm;
    eng::gpu *     g = nullptr;
    eng::gbuf      mm_buf, lm_buf;
    std::string    ops;   // goldens/ops

    bool open(const std::string & model_dir, const std::string & goldens, std::string & err) {
        ops = goldens + "/ops";
        if (!mm.open(model_dir + "/deepseek-ai/mmproj-deepseek-ocr-bf16.gguf", err)) return false;
        if (!lm.open(model_dir + "/deepseek-ai/deepseek-ocr-bf16.gguf", err)) return false;
        g = eng::gpu_open(err);
        if (!g) return false;
        mm_buf = eng::gpu_map(g, mm, err);
        lm_buf = eng::gpu_map(g, lm, err);
        return mm_buf.id && lm_buf.id;
    }
    ~op_env() { eng::gpu_close(g); }

    // "mmproj:<tensor>" or "lm:<tensor>"
    const eng::gguf_tensor * tensor(const std::string & ref) const {
        const bool is_mm = ref.compare(0, 7, "mmproj:") == 0;
        return (is_mm ? mm : lm).tensor(ref.substr(ref.find(':') + 1));
    }
    eng::gweight weight(const std::string & ref) const {
        const bool is_mm = ref.compare(0, 7, "mmproj:") == 0;
        return eng::gpu_tensor(is_mm ? mm_buf : lm_buf, *tensor(ref));
    }
    bool load(const std::string & file, npy_array & a) const { return npy_load(ops + "/" + file, a); }

    // a token-major tensor on the device, padded to rows8
    eng::gbuf upload(const float * x, size_t n, size_t c) const {
        eng::gbuf b = eng::gpu_alloc(g, eng::rows8(n) * c * 4);
        eng::gpu_write(g, b, x, n * c * 4);
        return b;
    }
};
