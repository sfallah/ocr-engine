// ocr <image> --lm <model.gguf> --mmproj <mmproj.gguf> [--prompt text] [--mode gundam|base] [--guard n] [--guard-window n]
//     [--max-tokens n] [--plain] [--stats] [--kv-f32]
// ocr --serve --lm ... --mmproj ... [the same options]: loads the models once, then reads one image path a line from
// stdin and answers each with "@@page <bytes>\n" and the text, so a caller can time a warm page from outside.
// Prompt, guard and output limit default to the model's release settings; --guard 0 switches the guard off.
// --kv-f32 keeps the decoder's cache in f32, the reference regime, instead of f16.
#include "engine.h"
#include "post.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

using namespace eng;

int main(int argc, char ** argv) {
    std::string image, lm, mmproj, err;
    std::string prompt, mode;
    int guard = -1, guard_window = -1, max_tokens = -1;
    bool stats = false, plain = false, kv_f16 = true, serve = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--lm") lm = val();
        else if (a == "--mmproj") mmproj = val();
        else if (a == "--prompt") prompt = val();
        else if (a == "--guard") guard = atoi(val());
        else if (a == "--guard-window") guard_window = atoi(val());
        else if (a == "--max-tokens") max_tokens = atoi(val());
        else if (a == "--stats") stats = true;
        else if (a == "--plain") plain = true;
        else if (a == "--kv-f32") kv_f16 = false;
        else if (a == "--serve") serve = true;
        else if (a == "--mode") {
            mode = val();
            if (mode != "base" && mode != "gundam") { fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }
        }
        else if (a[0] != '-' && image.empty()) image = a;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if ((image.empty() && !serve) || lm.empty() || mmproj.empty()) {
        fprintf(stderr, "usage: %s <image> | --serve, --lm <model.gguf> --mmproj <mmproj.gguf> [--prompt text] [--mode gundam|base] [--guard n] [--guard-window n] [--max-tokens n] [--plain] [--stats] [--kv-f32]\n", argv[0]);
        return 2;
    }
    image_u8 img;
    if (!serve && !image_load(image, img, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine * e = engine_open(lm, mmproj, 0, err, kv_f16);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    ocr_params p = engine_defaults(e);
    if (!prompt.empty()) p.prompt = prompt;
    if (mode == "base") p.mode = { 1024, 1024, false };
    if (guard >= 0) p.guard.n = guard;
    if (guard_window >= 0) p.guard.window = guard_window;
    if (max_tokens >= 0) p.max_new_tokens = max_tokens;
    const auto page = [&](const image_u8 & im, std::string & text) {
        ocr_result r;
        if (!engine_ocr(e, im, p, r, err)) return false;
        text = (plain ? strip_grounding(r.text) : r.text) + "\n";
        if (stats) {
            const int n = (int) r.ids.size();
            fprintf(stderr, "prompt %d tokens, generated %d%s\n", r.n_prompt, n, r.hit_limit ? " (token limit reached)" : "");
            fprintf(stderr, "preprocess %.1f ms, encode %.1f ms, prefill %.1f ms, first token %.1f ms, decode %.1f ms (%.1f tok/s)\n",
                    r.preprocess_ms, r.encode_ms, r.prefill_ms, r.first_token_ms, r.decode_ms, n > 1 ? (n - 1) / (r.decode_ms - r.first_token_ms) * 1e3 : 0.0);
        }
        return true;
    };
    bool ok = true;
    std::string text;
    if (!serve) {
        ok = page(img, text);
        if (ok) fputs(text.c_str(), stdout);
        else fprintf(stderr, "%s\n", err.c_str());
    } else {
        // every page starts from its file, as a cold run does; a failed page answers with its error and the loop goes on
        for (std::string path; std::getline(std::cin, path);) {
            if (path.empty()) continue;
            if (!image_load(path, img, err) || !page(img, text)) text = "error: " + err + "\n";
            printf("@@page %zu\n", text.size());
            fwrite(text.data(), 1, text.size(), stdout);
            fflush(stdout);
            if (stats) fflush(stderr);
        }
    }
    engine_close(e);
    return ok ? 0 : 1;
}
