// The server: many clients at once get the text a document has alone, whole or as a stream; errors have their status;
// a closed connection frees its place, a full queue refuses, and the end of the server ends every request.
#include "backend.h"
#include "image.h"
#include "server.h"
#include "test.h"

#include <httplib.h>
#include <json.hpp>

#include <chrono>
#include <fstream>
#include <thread>

using namespace eng;
using json = nlohmann::json;

namespace {

std::string base64(const std::string & s) {
    const char * abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (size_t i = 0; i < s.size(); i += 3) {
        uint32_t v = 0;
        for (size_t k = 0; k < 3; k++) v = v << 8 | (i + k < s.size() ? (uint8_t) s[i + k] : 0);
        for (size_t k = 0; k < 4; k++) o += i + k <= s.size() ? abc[v >> (18 - 6 * k) & 63] : '=';
    }
    return o;
}

struct doc { json content; std::string text; size_t n_ids = 0, bytes = 0; };

json body(const doc & d, bool stream) {
    return { { "messages", json::array({ { { "role", "user" }, { "content", d.content } } }) }, { "temperature", 0 }, { "top_p", 1 }, { "stream", stream } };
}

struct reply { int status = -1; std::string text, finish; bool end = false; };

reply ask(int port, const json & b, size_t hang_up_after = SIZE_MAX, int patience_ms = 600000, std::atomic<size_t> * seen = nullptr) {
    httplib::Client c("127.0.0.1", port);
    c.set_read_timeout(std::chrono::milliseconds(patience_ms));
    reply r;
    std::string all;
    httplib::Request q;
    q.method = "POST"; q.path = "/v1/chat/completions"; q.body = b.dump();
    q.set_header("Content-Type", "application/json");
    q.content_receiver = [&](const char * p, size_t n, size_t, size_t) { all.append(p, n); if (seen) *seen = all.size(); return all.size() < hang_up_after; };
    const auto res = c.send(q);
    if (!res) return r;
    r.status = res->status;
    if (r.status != 200) return r;
    if (!b["stream"]) {
        const json j = json::parse(all)["choices"][0];
        r.text = j["message"]["content"]; r.finish = j["finish_reason"]; r.end = true;
        return r;
    }
    for (size_t at = 0, to; (to = all.find("\n\n", at)) != std::string::npos; at = to + 2) {
        const std::string e = all.substr(at + 6, to - at - 6);
        if (e == "[DONE]") { r.end = true; break; }
        const json j = json::parse(e);
        if (!j.contains("choices")) { r.finish = "error"; continue; }
        r.text += j["choices"][0]["delta"].value("content", "");
        if (!j["choices"][0]["finish_reason"].is_null()) r.finish = j["choices"][0]["finish_reason"];
    }
    return r;
}

// f with the port while the engine serves on this thread; seconds from the end of f to the end of the server
double with_server(engine * e, server_options o, const std::function<void(int, std::atomic<bool> &)> & f, const ocr_params * defaults = nullptr) {
    using clock = std::chrono::steady_clock;
    std::atomic<bool> stop{false};
    std::thread t;
    std::string err;
    clock::time_point end;
    o.port = 0;
    const bool ok = serve(e, defaults ? *defaults : engine_defaults(e), o, stop, [&](int port) { t = std::thread([&, port] { f(port, stop); end = clock::now(); stop = true; }); }, err);
    CHECK(ok);
    if (t.joinable()) t.join();
    return std::chrono::duration<double>(clock::now() - end).count();
}

json image_part(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(f)), {});
    return { { "type", "image_url" }, { "image_url", { { "url", "data:image/x;base64," + base64(bytes) } } } };
}

// What the clients on the model cards send, against the engine called with the same settings
struct card { const char * text; bool text_first; std::vector<std::string> pages; json config; const char * mode; json params; };

void check_cards(int port, const std::string & eval, const std::vector<card> & cards, const std::vector<std::string> & want) {
    for (size_t i = 0; i < cards.size(); i++) {
        const card & c = cards[i];
        json content = json::array();
        for (const std::string & f : c.pages) content.push_back(image_part(eval + f));
        const json text = { { "type", "text" }, { "text", c.text } };
        content.insert(c.text_first ? content.begin() : content.end(), text);
        json b = body({ content, "", 0 }, true);
        b["images_config"] = c.config;
        b["skip_special_tokens"] = false;
        b["custom_logit_processor"] = "x";
        if (!c.params.is_null()) b["custom_params"] = c.params;
        const reply r = ask(port, b);
        CHECK(r.status == 200 && r.end && r.finish == "stop" && !r.text.empty() && r.text == want[i]);
        printf("  card %zu: %zu pages, %s, %zu characters\n", i, c.pages.size(), c.mode, r.text.size());
    }
}

// custom_params: each request gets the text of the engine called with these settings, next to requests without them, and
// every setting changes the text
void check_guards(engine * e, const std::string & eval, const std::vector<std::string> & page, const std::vector<std::string> & document) {
    struct setting { json params; bool pages; std::function<void(ocr_params &)> set; };
    const auto window = [](ocr_params & p, int n, int w) { p.guard.n = n; p.guard.window = p.guard_window_pages = w; };
    std::vector<setting> sets = {
        { nullptr, false, [](ocr_params &) {} },
        { { { "ngram_size", 4 }, { "window_size", 40 } }, false, [&](ocr_params & p) { window(p, 4, 40); } },
        { { { "ngram_size", 4 }, { "window_size", 400 } }, false, [&](ocr_params & p) { window(p, 4, 400); } },
    };
    // the token the guard bans first, allowed (filled in below)
    int32_t banned = -1;
    sets.push_back({ { { "ngram_size", 4 }, { "window_size", 400 } }, false, [&](ocr_params & p) { window(p, 4, 400); p.guard.whitelist = { banned }; } });
    if (engine_documents(e)) {
        sets.push_back({ nullptr, true, [](ocr_params &) {} });
        sets.push_back({ { { "ngram_size", 4 }, { "window_size", 40 } }, true, [&](ocr_params & p) { window(p, 4, 40); } });
    }
    if (engine_token_ids(e).page >= 0) sets.push_back({ { { "max_page_tokens", 60 } }, true, [](ocr_params & p) { p.max_page_tokens = 60; } });
    std::vector<std::string> want;
    std::vector<std::vector<int32_t>> ids;
    std::vector<json> asked;
    for (setting & s : sets) {
        if (ids.size() == 3) {
            const size_t n = std::min(ids[0].size(), ids[2].size());
            const size_t at = std::mismatch(ids[0].begin(), ids[0].begin() + n, ids[2].begin()).first - ids[0].begin();
            CHECK(at < n);
            banned = ids[0][at];
            s.params["whitelist_token_ids"] = { banned };
        }
        std::vector<image_u8> pages;
        std::string err;
        json content = json::array();
        for (const std::string & f : s.pages ? document : page) {
            pages.emplace_back();
            CHECK(image_load(eval + f, pages.back(), err, engine_orient(e)));
            content.push_back(image_part(eval + f));
        }
        ocr_params p = engine_defaults(e);
        s.set(p);
        ocr_result r;
        CHECK(engine_ocr_pages(e, pages, p, r, err) && !r.text.empty());
        printf("  %s: %zu tokens%s\n", s.params.dump().c_str(), r.ids.size(), r.hit_limit ? ", the limit" : "");
        for (const std::string & other : want) CHECK(other != r.text);
        want.push_back(r.text);
        ids.push_back(r.ids);
        asked.push_back(body({ content, "", 0 }, want.size() % 2));
        if (!s.params.is_null()) asked.back()["custom_params"] = s.params;
    }
    // off is the engine with n = 0: with a default guard that never acts on the page it could not be told from ignored
    std::vector<std::string> lines;
    server_options o;
    o.stats = [&](const std::string & line) { lines.push_back(line); };
    ocr_params narrow = engine_defaults(e), off = narrow;
    narrow.guard.n = 4; narrow.guard.window = narrow.guard_window_pages = 40;
    off.guard.n = 0;
    std::vector<image_u8> one(1);
    std::string err;
    ocr_result none;
    CHECK(image_load(eval + page[0], one[0], err, engine_orient(e)) && engine_ocr_pages(e, one, off, none, err) && none.text != want[1]);
    with_server(e, o, [&](int port, std::atomic<bool> &) {
        std::vector<reply> got(asked.size());
        std::vector<std::thread> ts;
        for (size_t i = 0; i < asked.size(); i++) ts.emplace_back([&, i] { got[i] = ask(port, asked[i]); });
        for (std::thread & t : ts) t.join();
        for (size_t i = 0; i < asked.size(); i++) CHECK(got[i].status == 200 && got[i].end && got[i].text == want[i]);
        const auto bad = [&](const json & params) { json b = asked[0]; b["custom_params"] = params; return ask(port, b).status; };
        const token_ids ids = engine_token_ids(e);
        for (const json & params : { json(3), json::array({ 1 }), json{ { "ngram_size", "35" } }, json{ { "ngram_size", 3.5 } }, json{ { "window_size", true } }, json{ { "ngram", 35 } },
                                     json{ { "whitelist_token_ids", 5 } }, json{ { "whitelist_token_ids", { "a" } } }, json{ { "whitelist_token_ids", { -1 } } },
                                     json{ { "whitelist_token_ids", { ids.n_vocab } } }, json{ { "whitelist_token_ids", std::vector<int>(1001, 5) } },
                                     json{ { "eos_token_id", ids.eos + 1 } }, json{ { "page_token_id", ids.eos } }, json{ { "max_page_tokens", ids.page < 0 ? json(5) : json("5") } } })
            CHECK_EQ(bad(params), 400);
    });
    CHECK_EQ(lines.size(), asked.size());
    for (const std::string & line : lines) CHECK(line.find(" tokens, generated ") != std::string::npos);
    // 0 in either is off, a huge value is not, and what is left out or null keeps the server's setting
    with_server(e, server_options(), [&](int port, std::atomic<bool> &) {
        const auto with = [&](const json & params) { json b = asked[0]; b["custom_params"] = params; const reply r = ask(port, b); CHECK_EQ(r.status, 200); return r.text; };
        CHECK(with({ { "window_size", 0 } }) == none.text);
        CHECK(with({ { "ngram_size", 0 } }) == none.text);
        CHECK(with({ { "ngram_size", -1 } }) == none.text);
        CHECK(with({ { "window_size", 0 }, { "ngram_size", 4 } }) == none.text);
        CHECK(with({ { "ngram_size", nullptr }, { "window_size", 40 } }) == want[1]);
        CHECK(with(json::object()) == want[1]);
        CHECK(with({ { "window_size", 400 } }) == want[2]);
        CHECK(with({ { "ngram_size", UINT64_MAX } }) == none.text);
    }, &narrow);
    if (engine_token_ids(e).page < 0) return;
    // a limit for a page turns the page guard on
    ocr_params free = engine_defaults(e);
    free.page_guard = false;
    with_server(e, server_options(), [&](int port, std::atomic<bool> &) { CHECK(ask(port, asked.back()).text == want.back()); }, &free);
}

int open_requests(int port) {
    httplib::Client c("127.0.0.1", port);
    const auto r = c.Get("/health");
    return r ? json::parse(r->body)["requests"].get<int>() : -1;
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string models = test_arg(argc, argv, 1) + "/", eval = test_arg(argc, argv, 2) + "/image/eval/";
    const struct { const char * name, * lm, * mm; std::vector<std::vector<std::string>> docs; } sets[] = {
        { "v1", "deepseek-ai/deepseek-ocr-bf16.gguf", "deepseek-ai/mmproj-deepseek-ocr-bf16.gguf",
          { { "webpage-tall.png" }, { "test-multi-grid.jpg" }, { "test-1-positive.png" }, { "paper-tables.png" }, { "test-1.jpeg" } } },
        { "unlimited", "baidu/unlimited-ocr-bf16.gguf", "baidu/mmproj-unlimited-ocr-bf16.gguf",
          { { "test-multi-grid.jpg" }, { "test-1-positive.png" }, { "test-1-positive.png", "test-multi-grid.jpg" } } },
        { "unlimited2", "baidu/unlimited-ocr-2-bf16.gguf", "baidu/mmproj-unlimited-ocr-2-bf16.gguf",
          { { "test-multi-grid.jpg" }, { "test-1-positive.png" }, { "test-1-positive.png", "test-multi-grid.jpg" } } },
    };
    const std::string p1 = "uocr2-paper-p1.png", p2 = "uocr2-paper-p2.png", one = "test-1-positive.png";
    const auto ngrams = [](int window, bool pages = false) {
        json p = { { "ngram_size", 35 }, { "window_size", window } };
        if (pages) p.update({ { "page_token_id", 128827 }, { "eos_token_id", 1 }, { "max_page_tokens", 20000 } });
        return p;
    };
    const std::vector<card> cards[] = {
        { { "<image>\nFree OCR.", false, { one }, nullptr, "gundam", nullptr }, { "Free OCR.", true, { one }, { { "image_mode", "small" } }, "small", nullptr } },
        { { "document parsing.", true, { one }, { { "image_mode", "gundam" } }, "gundam", ngrams(128) }, { "document parsing.", true, { one }, { { "image_mode", "base" } }, "base", ngrams(128) },
          { "Multi page parsing.", true, { p1, p2 }, { { "image_mode", "base" } }, "base", ngrams(1024) }, { "Multi page parsing.", true, { p1, p1 }, { { "image_mode", "base" } }, "base", ngrams(1024) } },
        { { "<PAGE><image>Multi page parsing.", false, { one }, { { "crop_mode", true } }, "gundam", ngrams(128, true) },
          { "<PAGE><image><PAGE><image>Multi page parsing.", false, { p1, p2 }, { { "crop_mode", true } }, "gundam", ngrams(1024, true) },
          { "<PAGE><image><PAGE><image>Multi page parsing.", false, { p1, p2 }, { { "crop_mode", false } }, "base", ngrams(1024, true) } },
    };
    const std::string only = argc > 3 ? argv[3] : "";
    for (const auto & s : sets) {
        if (!only.empty() && only != s.name) continue;
        std::string err;
        engine * e = engine_open(models + s.lm, models + s.mm, 0, err);
        CHECK(e != nullptr);
        if (!e) { fprintf(stderr, "%s\n", err.c_str()); continue; }
        std::vector<doc> docs;
        for (const auto & files : s.docs) {
            doc d;
            std::vector<image_u8> pages;
            d.content = json::array();
            for (const std::string & file : files) {
                d.content.push_back(image_part(eval + file));
                pages.emplace_back();
                CHECK(image_load(eval + file, pages.back(), err, engine_orient(e)));
                d.bytes += pages.back().px.size();
            }
            ocr_result r;
            CHECK(engine_ocr_pages(e, pages, engine_defaults(e), r, err));
            d.text = r.text; d.n_ids = r.ids.size();
            docs.push_back(d);
        }
        const bool first = std::string(s.name) == "v1";
        server_options o;

        for (size_t clients : { 8, 16 }) {
            o.places = (uint32_t) clients;
            const size_t per = first ? 2 : 1, n = clients;
            std::vector<reply> got(n * per);
            with_server(e, o, [&](int port, std::atomic<bool> &) {
                std::vector<std::thread> ts;
                for (size_t k = 0; k < n; k++) ts.emplace_back([&, k] {
                    for (size_t i = 0; i < per; i++) got[k * per + i] = ask(port, body(docs[(k + 3 * i) % docs.size()], (k + i) % 2));
                });
                for (std::thread & t : ts) t.join();
            });
            size_t right = 0;
            for (size_t k = 0; k < n; k++) for (size_t i = 0; i < per; i++) {
                const reply & r = got[k * per + i];
                right += r.status == 200 && r.end && r.finish == "stop" && r.text == docs[(k + 3 * i) % docs.size()].text;
            }
            CHECK_EQ(right, got.size());
        }
        const std::vector<card> & cs = cards[&s - sets];
        std::vector<std::string> want;
        for (const card & c : cs) {
            std::vector<image_u8> pages(c.pages.size());
            for (size_t i = 0; i < pages.size(); i++) CHECK(image_load(eval + c.pages[i], pages[i], err, engine_orient(e)));
            ocr_params p = engine_defaults(e);
            ocr_result r;
            CHECK(engine_mode(e, c.mode, p, err) && engine_ocr_pages(e, pages, p, r, err));
            want.push_back(r.text);
        }
        with_server(e, server_options(), [&](int port, std::atomic<bool> &) { check_cards(port, eval, cs, want); });
        check_guards(e, eval, s.docs[first ? 0 : 1], s.docs.back());   // pages on which a guard of 4 acts

        // The next k allocations fail when a page with tiles joins texts that are streamed: some of these lose their
        // memory and are read again from the first token, or all end with an error
        size_t right = 0, failed = 0;
        for (int k : { 1, 2, 4, 1000 }) {
            if (!first) break;
            engine_close(e);
            e = engine_open(models + s.lm, models + s.mm, 0, err);   // no buffers for tiles yet
            CHECK(e != nullptr);
            if (!e) return test_result("gpu_server");
            with_server(e, server_options(), [&](int port, std::atomic<bool> &) {
                reply got[4], brief;
                std::atomic<size_t> seen[3] = {};
                std::vector<std::thread> ts;
                json plain = body(docs[2], true);
                plain["images_config"] = { { "image_mode", "base" } };
                const std::string want = ask(port, plain).text;
                CHECK(!want.empty());
                for (size_t i = 0; i < 3; i++) ts.emplace_back([&, i] { got[i] = ask(port, plain, SIZE_MAX, 600000, &seen[i]); });
                json b = plain;   // leaves its cache to the page that joins
                b["max_tokens"] = 12;
                brief = ask(port, b);
                CHECK(brief.finish == "length");
                while (seen[0] < 4000 || seen[1] < 4000 || seen[2] < 4000) std::this_thread::sleep_for(std::chrono::milliseconds(2));
                gpu_fail_in = -k;
                got[3] = ask(port, body(docs[1], true));
                for (std::thread & t : ts) t.join();
                gpu_fail_in = 0;
                size_t ok = 0, no = 0;
                for (size_t i = 0; i < 4; i++) {
                    ok += got[i].finish == "stop" && got[i].text == (i < 3 ? want : docs[1].text);
                    no += got[i].status == 503 || got[i].finish == "error";
                }
                CHECK_EQ(ok + no, (size_t) 4);
                CHECK(k > 2 || no == 0);
                CHECK(ask(port, plain).text == want);
                right += ok;
                failed += no;
            });
        }
        if (first) {
            printf("without memory: %zu right, %zu with an error\n", right, failed);
            CHECK(right > 0 && failed > 0);
        }
        // a prompt in words is the default one if it says the same, and max_tokens ends a text
        o = server_options();
        with_server(e, o, [&](int port, std::atomic<bool> &) {
            json b = body(docs[0], false);
            std::string words = engine_defaults(e).prompt;
            const size_t at = words.find("<image>");
            if (at != std::string::npos) words = words.substr(at + 7);
            b["messages"][0]["content"].push_back({ { "type", "text" }, { "text", words } });
            CHECK(ask(port, b).text == docs[0].text);
            b["max_tokens"] = 5;
            const reply r = ask(port, b);
            CHECK(r.status == 200 && r.finish == "length" && docs[0].text.compare(0, r.text.size(), r.text) == 0);
            // a page more than the model takes, and too long a text
            json more = body(docs[0], false);
            json & c = more["messages"][0]["content"];
            while (c.size() <= (engine_documents(e) ? o.max_pages : 1)) c.push_back(c[0]);
            CHECK_EQ(ask(port, more).status, 400);
            b["messages"][0]["content"].push_back({ { "type", "text" }, { "text", std::string(o.max_text, 'a') } });
            CHECK_EQ(ask(port, b).status, 400);
        });
        if (first) {
            // the decoded pages a request holds, alone and with others
            o.max_images = docs[0].bytes - 1;
            with_server(e, o, [&](int port, std::atomic<bool> &) { CHECK_EQ(ask(port, body(docs[0], false)).status, 400); });
            o.max_images = docs[0].bytes;
            with_server(e, o, [&](int port, std::atomic<bool> &) {
                std::atomic<size_t> seen{0};
                reply a;
                std::thread t([&] { a = ask(port, body(docs[0], true), SIZE_MAX, 600000, &seen); });
                while (!seen) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                CHECK_EQ(ask(port, body(docs[0], false)).status, 503);
                t.join();
                while (open_requests(port) > 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
                CHECK(a.text == docs[0].text && ask(port, body(docs[0], false)).text == docs[0].text);
            });
            o = server_options();
            o.places = 1;
            o.queue = 1;
            with_server(e, o, [&](int port, std::atomic<bool> &) {
                const auto bad = [&](const std::function<void(json &)> & change) { json b = body(docs[2], false); change(b); return ask(port, b).status; };
                CHECK_EQ(bad([](json & b) { b["temperature"] = 0.5; }), 400);
                CHECK_EQ(bad([](json & b) { b["n"] = 2; }), 400);
                CHECK_EQ(bad([](json & b) { b["max_tokens"] = 0; }), 400);
                CHECK_EQ(bad([](json & b) { b["max_tokens"] = "x"; }), 400);
                CHECK_EQ(bad([](json & b) { b["messages"] = json::array(); }), 400);
                CHECK_EQ(bad([](json & b) { b["messages"][0]["role"] = 7; }), 400);
                CHECK_EQ(bad([](json & b) { b["messages"][0]["content"] = "words"; }), 400);
                CHECK_EQ(bad([](json & b) { b["messages"][0]["content"][0] = nullptr; }), 400);
                CHECK_EQ(bad([](json & b) { b["messages"][0]["content"][0]["image_url"] = 3; }), 400);
                for (const char * url : { "", "data:", "data:,", "data:image/png;base64,", "data:image/png;base64,A", "data:image/png;base64,iVBORw0KGgo=", "http://127.0.0.1/", "file:///etc/hosts" })
                    CHECK_EQ(bad([&](json & b) { b["messages"][0]["content"][0]["image_url"]["url"] = url; }), 400);
                CHECK_EQ(bad([](json & b) { b["images_config"] = { { "image_mode", "huge" } }; }), 400);
                httplib::Client c("127.0.0.1", port);
                const auto post = [&](const std::string & b, const char * type, const char * host) {
                    const auto r = c.Post("/v1/chat/completions", { { "Host", host } }, b, type);
                    return r ? r->status : -1;
                };
                CHECK_EQ(post(std::string(5000000, '['), "application/json", "localhost"), 400);
                CHECK_EQ(post("{}", "text/plain", "localhost"), 415);
                CHECK_EQ(post("{}", "application/json", "example.org"), 403);
                CHECK(c.Get("/nothing")->status == 404 && c.Get("/v1/models")->status == 200);

                // hanging up frees the place long before the page is read
                const auto seconds = [](const std::function<void()> & f) {
                    const auto t0 = std::chrono::steady_clock::now();
                    f();
                    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                };
                const double whole = seconds([&] { CHECK(ask(port, body(docs[0], true)).text == docs[0].text); });
                const double hung = seconds([&] {
                    CHECK(ask(port, body(docs[0], true), 400).status != 200);
                    while (open_requests(port) > 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
                });
                const double left = seconds([&] {
                    CHECK(ask(port, body(docs[0], false), SIZE_MAX, 300).status == -1);
                    while (open_requests(port) > 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
                });
                printf("a page %.2f s, hung up on %.2f s as a stream, %.2f s whole\n", whole, hung, left);
                CHECK(hung < whole * 0.7 && left < whole * 0.7);

                std::vector<reply> got(6);
                std::vector<std::thread> ts;
                for (reply & r : got) ts.emplace_back([&] { r = ask(port, body(docs[0], false)); });
                for (std::thread & t : ts) t.join();
                size_t right = 0, refused = 0;
                for (const reply & r : got) { right += r.status == 200 && r.text == docs[0].text; refused += r.status == 503; }
                CHECK(right == 2 && refused == 4);
            });
        }
        // the end in the middle of pages that are read and others that wait
        o.places = 2;
        o.queue = 4;
        std::vector<reply> got(5);
        std::vector<std::thread> ts;
        const double took = with_server(e, o, [&](int port, std::atomic<bool> &) {
            for (size_t k = 0; k < got.size(); k++) ts.emplace_back([&, k, port] { got[k] = ask(port, body(docs[0], k % 2)); });
            while (open_requests(port) < 5) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        });
        for (std::thread & t : ts) t.join();
        for (const reply & r : got) CHECK(r.status == 503 || r.finish == "error" || r.status == -1);
        printf("%s: the server ended in %.2f s\n", s.name, took);
        CHECK(took < 5);
        engine_close(e);
    }
    return test_result("gpu_server");
}
