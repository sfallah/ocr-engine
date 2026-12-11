// ocr <image>... --lm <model.gguf> --mmproj <mmproj.gguf> [--prompt text] [--mode auto|tiny|small|base|large|gundam] [--guard n] [--guard-window n]
//     [--max-tokens n] [--ctx n] [--max-page-tokens n] [--no-page-guard] [--plain] [--stats] [--kv-f32 | --kv-f16]
// ocr --serve --lm ... --mmproj ... [the same options]: loads the models once, then reads one document a line from
// stdin (image paths separated by tabs) and answers each with "@@page <bytes>\n" and the text, so a caller can time
// a warm page from outside.
// Several images are the pages of one document; Unlimited-OCR and Unlimited-OCR-2 take them. --mode auto tiles a
// single page and gives several pages one view each; tiny, small and large are DeepSeek-OCR's only. --guard-window
// sets the window of one page and of several.
// Unlimited-OCR: several pages with --mode gundam are refused; the cache grows to the document unless --ctx sets
// it; --plain gives several pages as the release's result.md, without the pictures.
// Unlimited-OCR-2: --ctx sets the positions of the document (default 32768); --max-page-tokens and --no-page-guard
// set its page guard. --plain is refused for it: its raw output is layout blocks.
// Prompt, guard and output limit default to the model's release settings; --guard 0 switches the guard off.
// The decoder's cache is f16, for Unlimited-OCR-2 f32 (the reference regime); --kv-f32 and --kv-f16 choose.
#include "engine.h"
#include "post.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace eng;

int main(int argc, char ** argv) {
    std::string lm, mmproj, err;
    std::string prompt, mode;
    std::vector<std::string> images;
    int guard = -1, guard_window = -1, max_tokens = -1, ctx = 0, max_page_tokens = -1;
    bool stats = false, plain = false, serve = false, page_guard = true;
    int kv_f16 = -1;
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
        else if (a == "--ctx") ctx = atoi(val());
        else if (a == "--max-page-tokens") max_page_tokens = atoi(val());
        else if (a == "--no-page-guard") page_guard = false;
        else if (a == "--stats") stats = true;
        else if (a == "--plain") plain = true;
        else if (a == "--kv-f32") kv_f16 = 0;
        else if (a == "--kv-f16") kv_f16 = 1;
        else if (a == "--serve") serve = true;
        else if (a == "--mode") {
            mode = val();
            if (mode != "auto" && mode != "tiny" && mode != "small" && mode != "base" && mode != "large" && mode != "gundam") { fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }
        }
        else if (a[0] != '-') images.push_back(a);
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if ((images.empty() && !serve) || lm.empty() || mmproj.empty() || ctx < 0) {
        fprintf(stderr, "usage: %s <image>... | --serve, --lm <model.gguf> --mmproj <mmproj.gguf> [--prompt text] [--mode auto|tiny|small|base|large|gundam] [--guard n] [--guard-window n] [--max-tokens n] [--ctx n] [--max-page-tokens n] [--no-page-guard] [--plain] [--stats] [--kv-f32 | --kv-f16]\n", argv[0]);
        return 2;
    }
    engine * e = engine_open(lm, mmproj, (uint32_t) ctx, err, kv_f16);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const bool unl2 = !engine_orient(e);
    if (unl2 && plain) { fprintf(stderr, "--plain is not available for this model: its output is layout blocks\n"); engine_close(e); return 2; }
    ocr_params p = engine_defaults(e);
    if (!prompt.empty()) p.prompt = p.prompt_pages = prompt;
    if (!mode.empty() && !engine_mode(e, mode, p, err)) { fprintf(stderr, "%s\n", err.c_str()); engine_close(e); return 2; }
    if (guard >= 0) p.guard.n = guard;
    if (guard_window >= 0) p.guard.window = p.guard_window_pages = guard_window;
    if (max_tokens >= 0) p.max_new_tokens = max_tokens;
    if (max_page_tokens >= 0) p.max_page_tokens = max_page_tokens;
    p.page_guard = page_guard;
    const auto load = [&](const std::vector<std::string> & paths, std::vector<image_u8> & pages) {
        pages.assign(paths.size(), image_u8());
        for (size_t i = 0; i < paths.size(); i++) if (!image_load(paths[i], pages[i], err, engine_orient(e))) return false;
        return true;
    };
    const auto page = [&](const std::vector<image_u8> & ims, std::string & text) {
        ocr_result r;
        if (!engine_ocr_pages(e, ims, p, r, err)) return false;
        text = (!plain ? r.text : ims.size() > 1 ? plain_pages(r.text, ims.size()) : strip_grounding(r.text)) + "\n";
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
    std::vector<image_u8> pages;
    if (!serve) {
        ok = load(images, pages) && page(pages, text);
        if (ok) fputs(text.c_str(), stdout);
        else fprintf(stderr, "%s\n", err.c_str());
    } else {
        // every page starts from its file, as a cold run does; a failed page answers with its error and the loop goes on
        for (std::string line; std::getline(std::cin, line);) {
            if (line.empty()) continue;
            std::vector<std::string> paths;
            for (size_t at = 0; at <= line.size();) {
                const size_t tab = std::min(line.find('\t', at), line.size());
                if (tab > at) paths.push_back(line.substr(at, tab - at));
                at = tab + 1;
            }
            if (!load(paths, pages) || !page(pages, text)) text = "error: " + err + "\n";
            printf("@@page %zu\n", text.size());
            fwrite(text.data(), 1, text.size(), stdout);
            fflush(stdout);
            if (stats) fflush(stderr);
        }
    }
    engine_close(e);
    return ok ? 0 : 1;
}
