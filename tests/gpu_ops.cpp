// The shared ops of the backend against the per-op reference cases.
#include "op_cases.h"
#include "test.h"

using namespace eng;

int main(int argc, char ** argv) {
    op_env env;
    std::string err;
    if (!env.open(test_arg(argc, argv, 1), test_arg(argc, argv, 2), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    gpu * g = env.g;
    const double tol = 1e-5;
    int ran = 0;
    double worst = 0;

    for (const op_case & c : op_cases_load(env.ops)) {
        const bool chw = c.op == "layernorm_chw";
        if (c.op != "linear" && c.op != "layernorm" && !chw && c.op != "rmsnorm" && c.op != "gelu_erf" && c.op != "quick_gelu" && c.op != "add") continue;
        npy_array x, want, r;
        CHECK(env.load(c.in.count("x") ? c.in.at("x") : c.in.at("a"), x) && env.load(c.out.at("y"), want));
        std::vector<float> xs(x.as<float>(), x.as<float>() + x.count()), ws(want.as<float>(), want.as<float>() + want.count());
        size_t cin = x.shape.back(), cout = want.shape.back();
        if (chw) {   // [C,H,W] -> [HW][C]
            const size_t C = x.shape[0], hw = x.count() / C;
            for (size_t ch = 0; ch < C; ch++) for (size_t i = 0; i < hw; i++) { xs[i * C + ch] = x.as<float>()[ch * hw + i]; ws[i * C + ch] = want.as<float>()[ch * hw + i]; }
            cin = cout = C;
        }
        const size_t n = x.count() / cin;
        gbuf bx = env.upload(xs.data(), n, cin), by = gpu_alloc(g, rows8(n) * cout * 4);

        if (c.op == "linear") {
            const gguf_tensor * w = env.tensor(c.w[0]);
            CHECK(w && w->dims[0] == cin && w->dims[1] == cout);
            op_gemm(g, bx, env.weight(c.w[0]), by, n, cin, cout);
            if (c.par.at("bias") == "1") op_bias_act(g, by, env.weight(c.w[1]), by, n, cout, ACT_NONE);
        } else if (c.op == "layernorm" || chw) {
            op_layernorm(g, bx, env.weight(c.w[0]), env.weight(c.w[1]), by, n, cin, std::stof(c.par.at("eps")));
        } else if (c.op == "rmsnorm") {
            op_rmsnorm(g, bx, env.weight(c.w[0]), by, n, cin, std::stof(c.par.at("eps")));
        } else if (c.op == "add") {
            CHECK(env.load(c.in.at("b"), r));
            gbuf br = env.upload(r.as<float>(), n, cin);
            op_bias_add(g, bx, {}, br, by, n, cin);
            gpu_sync(g);
            gpu_free(g, br);
        } else {
            op_bias_act(g, bx, {}, by, n, cin, c.op == "gelu_erf" ? ACT_GELU_ERF : ACT_QUICK_GELU);
        }
        std::vector<float> got(n * cout);
        gpu_read(g, by, got.data(), got.size() * 4);
        const op_diff d = op_compare(got.data(), ws.data(), got.size());
        printf("  %-14s %-28s n=%-5zu %5zu -> %-5zu rel %.2e  max abs %.2e%s\n", c.op.c_str(), c.name.c_str(), n, cin, cout, d.rel, d.max_abs, d.rel > tol ? "  FAIL" : "");
        CHECK(d.rel <= tol);
        worst = std::max(worst, d.rel);
        ran++;
        gpu_free(g, bx);
        gpu_free(g, by);
    }
    CHECK(ran >= 30);
    printf("worst relative L2 %.2e over %d cases (gate %.0e)\n", worst, ran, tol);
    return test_result("gpu_ops");
}
