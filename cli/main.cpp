// ocr <image>... --lm <model.gguf> --mmproj <mmproj.gguf> [--prompt text] [--mode auto|tiny|small|base|large|gundam] [--guard n] [--guard-window n]
//     [--max-tokens n] [--ctx n] [--max-page-tokens n] [--no-page-guard] [--plain] [--stats] [--kv-f32 | --kv-f16]
// ocr <image or folder>... --out <folder> [--places n] --lm ... --mmproj ... [the same options]: every image on its own,
// n of them decoded together (default 8), the text of a/page.png in <folder>/page.png.md. A page that fails is
// reported and the others go on; the exit code is then 1.
// ocr serve [--host 127.0.0.1] [--port 8080] [--places n] [--queue n] --lm ... --mmproj ... [the same options]: the engine
// over HTTP (server.h), until Ctrl-C.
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
#include "server.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace eng;
namespace fs = std::filesystem;

// the images of the folders among paths, by name, in the place of the folder
static bool expand(const std::vector<std::string> & paths, std::vector<std::string> & images, std::string & err) {
    for (const std::string & p : paths) {
        std::error_code ec;
        if (!fs::is_directory(p, ec)) { images.push_back(p); continue; }
        std::vector<std::string> in;
        fs::directory_iterator it(p, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            std::string x = it->path().extension().string();
            for (char & c : x) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
            if ((x == ".png" || x == ".jpg" || x == ".jpeg") && it->path().filename().string()[0] != '.') in.push_back(it->path().string());
        }
        if (ec) { err = p + ": " + ec.message(); return false; }
        if (in.empty()) { err = "no PNG or JPEG files in " + p; return false; }
        std::sort(in.begin(), in.end());
        images.insert(images.end(), in.begin(), in.end());
    }
    return true;
}

static std::atomic<bool> stop{false};
static void on_signal(int sig) {
    stop = true;
    signal(sig, SIG_DFL);   // a second one ends the program at once
}

int main(int argc, char ** argv) {
    std::string lm, mmproj, err;
    std::string prompt, mode, out_dir;
    std::vector<std::string> images;
    int guard = -1, guard_window = -1, max_tokens = -1, ctx = 0, max_page_tokens = -1, places = 0;
    bool stats = false, plain = false, serve = false, page_guard = true;
    int kv_f16 = -1;
    const bool http = argc > 1 && !strcmp(argv[1], "serve");
    server_options so;
    for (int i = 1 + http; i < argc; i++) {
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
        else if (a == "--out") out_dir = val();
        else if (a == "--places") {
            places = atoi(val());
            if (places < 1 || places > (int) engine_places_max()) { fprintf(stderr, "--places is 1 to %u\n", engine_places_max()); return 2; }
        }
        else if (http && a == "--host") so.host = val();
        else if (http && (a == "--port" || a == "--queue")) {
            const int n = atoi(val());
            if (n < 1 || n > (a == "--port" ? 65535 : 1000)) { fprintf(stderr, "%s is 1 to %d\n", a.c_str(), a == "--port" ? 65535 : 1000); return 2; }
            if (a == "--port") so.port = n;
            else so.queue = (size_t) n;
        }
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
    if (http ? serve || !images.empty() || !out_dir.empty() : images.empty() && !serve) lm.clear();
    if (lm.empty() || mmproj.empty() || ctx < 0) {
        fprintf(stderr, "usage: %s <image>... | <image or folder>... --out <folder> [--places n] | serve [--host a] [--port n] [--places n] [--queue n] | --serve, --lm <model.gguf> --mmproj <mmproj.gguf> [--prompt text] [--mode auto|tiny|small|base|large|gundam] [--guard n] [--guard-window n] [--max-tokens n] [--ctx n] [--max-page-tokens n] [--no-page-guard] [--plain] [--stats] [--kv-f32 | --kv-f16]\n", argv[0]);
        return 2;
    }
    if (out_dir.empty()) {
        std::error_code ec;
        for (const std::string & p : images) if (fs::is_directory(p, ec)) { fprintf(stderr, "%s is a folder: say with --out where the texts go\n", p.c_str()); return 2; }
        if (places && !http) { fprintf(stderr, "--places needs --out\n"); return 2; }
    } else {
        std::vector<std::string> all;
        std::set<std::string> names;
        std::error_code ec;
        if (serve) { fprintf(stderr, "--serve and --out do not go together\n"); return 2; }
        if (!expand(images, all, err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
        images = all;
        for (const std::string & p : images) {
            const std::string name = fs::path(p).filename().string();
            std::string folded = name;   // the Mac's file system takes Page.png and page.png for one name
            for (char & c : folded) c = (char) std::tolower((unsigned char) c);
            if (!names.insert(folded).second) { fprintf(stderr, "two images are named %s, and their texts would be one file\n", name.c_str()); return 2; }
        }
        fs::create_directories(out_dir, ec);
        if (!fs::is_directory(out_dir, ec)) { fprintf(stderr, "cannot make the folder %s\n", out_dir.c_str()); return 1; }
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
    if (http) {
        if (places) so.places = (uint32_t) places;
        so.plain = plain;
        if (stats) so.stats = [](const std::string & line) { fprintf(stderr, "%s\n", line.c_str()); };
        so.model = fs::path(lm).stem().string();
        if (so.host != "127.0.0.1" && so.host != "localhost" && so.host != "::1")
            fprintf(stderr, "warning: %s can be reached from other machines, and there is no password\n", so.host.c_str());
        signal(SIGINT, on_signal);
        signal(SIGTERM, on_signal);
        const bool served = eng::serve(e, p, so, stop, [&](int port) { fprintf(stderr, "%s on http://%s:%d/v1\n", so.model.c_str(), so.host.c_str(), port); }, err);
        if (!served) fprintf(stderr, "%s\n", err.c_str());
        engine_close(e);
        return served ? 0 : 1;
    }
    const auto load = [&](const std::vector<std::string> & paths, std::vector<image_u8> & pages) {
        pages.assign(paths.size(), image_u8());
        for (size_t i = 0; i < paths.size(); i++) if (!image_load(paths[i], pages[i], err, engine_orient(e))) return false;
        return true;
    };
    const auto finish = [&](const ocr_result & r, size_t n_pages, std::string & text) {
        text = (!plain ? r.text : n_pages > 1 ? plain_pages(r.text, n_pages) : strip_grounding(r.text)) + "\n";
        if (stats && out_dir.empty()) {
            const int n = (int) r.ids.size();
            fprintf(stderr, "prompt %d tokens, generated %d%s\n", r.n_prompt, n, r.hit_limit ? " (token limit reached)" : "");
            fprintf(stderr, "preprocess %.1f ms, encode %.1f ms, prefill %.1f ms, first token %.1f ms, decode %.1f ms (%.1f tok/s)\n",
                    r.preprocess_ms, r.encode_ms, r.prefill_ms, r.first_token_ms, r.decode_ms, n > 1 ? (n - 1) / (r.decode_ms - r.first_token_ms) * 1e3 : 0.0);
        }
    };
    const auto page = [&](const std::vector<image_u8> & ims, std::string & text) {
        ocr_result r;
        if (!engine_ocr_pages(e, ims, p, r, err)) return false;
        finish(r, ims.size(), text);
        return true;
    };
    bool ok = true;
    std::string text;
    std::vector<image_u8> pages;
    if (!out_dir.empty()) {
        size_t at = 0, ended = 0, failed = 0, tokens = 0;
        const auto report = [&](size_t i, const std::string & why, const std::string & times = "") {
            const bool named = why.rfind(images[i], 0) == 0;
            const std::string & more = why.empty() ? times : why;
            fprintf(stderr, "[%zu/%zu] %s%s%s\n", ++ended, images.size(), named ? "" : images[i].c_str(), more.empty() || named ? "" : ": ", more.c_str());
            failed += !why.empty();
        };
        const auto t0 = std::chrono::steady_clock::now();
        engine_ocr_many(e, places ? (uint32_t) places : 8, [&](ocr_job & job, bool) {
            for (; at < images.size(); at++) {
                if (!load({ images[at] }, job.pages)) { report(at, err); continue; }
                job.p = p;
                job.id = at++;
                return true;
            }
            return false;
        }, [&](uint64_t i, bool read, ocr_result & r, const std::string & why) {
            if (!read) { report(i, why); return; }
            finish(r, 1, text);
            const fs::path to = fs::path(out_dir) / (fs::path(images[i]).filename().string() + ".md");
            std::ofstream f(to, std::ios::binary);
            f << text;
            f.close();
            if (f) tokens += r.ids.size();
            report(i, f ? "" : "cannot write " + to.string(), stats ? stats_line(r) : "");
        });
        if (stats) {
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const size_t n = images.size() - failed;
            fprintf(stderr, "%zu pages, generated %zu tokens in %.1f s without loading the models: %.1f pages/min, %.1f tok/s\n", n, tokens, s, n / s * 60, tokens / s);
        }
        ok = failed == 0;
        if (failed) fprintf(stderr, "%zu of %zu pages failed\n", failed, images.size());
    } else if (!serve) {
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
