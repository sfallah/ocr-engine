// GPU faults: after an error of one call the GPU goes on, and so does the server, whose request gets the text it
// gets alone or a 500; after an error the GPU cannot get over (CUDA's sticky errors) the program ends, and the server
// answers every request before. Those run in a process of their own: this program again with "child" and the case.
#include "backend.h"
#include "image.h"
#include "server.h"
#include "test.h"

#include <httplib.h>
#include <json.hpp>

#include <chrono>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>

extern char ** environ;

using namespace eng;
using json = nlohmann::json;

namespace {

const char * lm = "deepseek-ai/deepseek-ocr-bf16.gguf", * mm = "deepseek-ai/mmproj-deepseek-ocr-bf16.gguf", * page = "test-1-positive.png";

json body(const std::string & image, bool stream) {
    std::ifstream f(image, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(f)), {});
    const json part = { { "type", "image_url" }, { "image_url", { { "url", "data:image/x;base64," + httplib::detail::base64_encode(bytes) } } } };
    return { { "messages", json::array({ { { "role", "user" }, { "content", json::array({ part }) } } }) }, { "stream", stream } };
}

struct reply { int status = -1; std::string text, finish; };

reply ask(int port, const json & b) {
    httplib::Client c("127.0.0.1", port);
    c.set_read_timeout(std::chrono::minutes(10));
    const auto res = c.Post("/v1/chat/completions", b.dump(), "application/json");
    reply r;
    if (!res) return r;
    r.status = res->status;
    if (r.status != 200) return r;
    if (!b["stream"]) {
        const json j = json::parse(res->body)["choices"][0];
        r.text = j["message"]["content"]; r.finish = j["finish_reason"];
        return r;
    }
    for (size_t at = 0, to; (to = res->body.find("\n\n", at)) != std::string::npos; at = to + 2) {
        const std::string e = res->body.substr(at + 6, to - at - 6);
        if (e == "[DONE]") break;
        const json j = json::parse(e);
        if (!j.contains("choices")) { r.finish = "error"; continue; }
        r.text += j["choices"][0]["delta"].value("content", "");
        if (!j["choices"][0]["finish_reason"].is_null()) r.finish = j["choices"][0]["finish_reason"];
    }
    return r;
}

int open_requests(int port) {
    httplib::Client c("127.0.0.1", port);
    const auto r = c.Get("/health");
    return r ? json::parse(r->body)["requests"].get<int>() : -1;
}

void with_server(engine * e, const std::function<void(int)> & f) {
    std::atomic<bool> stop{false};
    std::thread t;
    std::string err;
    server_options o;
    o.port = 0;
    CHECK(serve(e, engine_defaults(e), o, stop, [&](int port) { t = std::thread([&, port] { f(port); stop = true; }); }, err));
    if (t.joinable()) t.join();
}

// The children. sticky: a kernel reads outside its memory. server: three requests, two being read, and then a fault
// the GPU cannot get over. Each writes what it saw to the file out.
int child(const std::string & what, const std::string & models, const std::string & out) {
    std::string err;
    if (what == "sticky") {
        gpu * g = gpu_open(err);
        gpu_on_fatal([&](const std::string & why) { std::ofstream(out) << why; });
        const gbuf x = gpu_alloc(g, 1024), y = gpu_alloc(g, 1024);
        op_bias_act(g, { x.id, x.offset + (1ull << 40) }, {}, y, 4, 64, ACT_NONE);
        gpu_sync(g);
        return 0;
    }
    engine * e = engine_open(models + lm, models + mm, 0, err);
    if (!e) return 3;
    server_options o;
    o.port = 0;
    o.places = 2;
    std::atomic<bool> stop{false};
    std::thread t;
    serve(e, engine_defaults(e), o, stop, [&](int port) {
        std::ofstream(out + ".port") << port;
        t = std::thread([port] {
            while (open_requests(port) < 3) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            gpu_fault_fatal = true;
            gpu_fault_in = 3;
        });
    }, err);
    return 0;
}

pid_t spawn(const char * self, std::vector<std::string> args) {
    std::vector<char *> v = { (char *) self };
    for (std::string & a : args) v.push_back(a.data());
    v.push_back(nullptr);
    pid_t pid = -1;
    return posix_spawn(&pid, self, nullptr, nullptr, v.data(), environ) ? -1 : pid;
}

// it ended by abort() within a minute; else it is ended
bool aborted(pid_t pid) {
    int status = 0;
    for (int i = 0; pid > 0 && i < 600; i++) {
        if (waitpid(pid, &status, WNOHANG) == pid) return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (pid > 0) { kill(pid, SIGKILL); waitpid(pid, &status, 0); }
    return false;
}

std::string slurp(const std::string & path) {
    std::ifstream f(path);
    return std::string((std::istreambuf_iterator<char>(f)), {});
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string models = test_arg(argc, argv, 1) + "/", eval = test_arg(argc, argv, 2) + "/image/eval/";
    if (argc > 5 && std::string(argv[3]) == "child") return child(argv[4], models, argv[5]);
    const std::string out = "gpu_faults_child";
    std::string err;
    gpu * g = gpu_open(err);
    CHECK(g != nullptr);
    if (!g) return test_result("gpu_faults");
    const bool cuda = gpu_arch(g).compare(0, 4, "cuda") == 0;

    // errors of one call: a launch with no blocks, alone and in a recording; then the GPU works as before
    if (cuda) {
        std::vector<float> ones(64, 1.0f), back(64);
        const gbuf x = gpu_alloc(g, 256), w = gpu_alloc(g, 256), y = gpu_alloc(g, 256);
        gpu_write(g, x, ones.data(), 256);
        gpu_write(g, w, ones.data(), 256);
        for (bool record : { false, true }) {
            bool threw = false;
            if (record) gpu_record_begin(g);
            try { op_rmsnorm(g, x, { w }, y, 0, 64, 1e-6f); } catch (const gpu_error & f) { threw = std::string(f.what()).compare(0, 5, "CUDA ") == 0; }
            CHECK(threw);
            gpu_record_begin(g);
            op_rmsnorm(g, x, { w }, y, 1, 64, 1e-6f);
            gpu_record_end(g);
            gpu_read(g, y, back.data(), 256);
            CHECK(back[0] > 0.99f && back[63] < 1.01f);
        }
        printf("an error of one call, alone and in a recording: the GPU goes on\n");

        // a sticky error ends the program, after the handler
        std::remove(out.c_str());
        CHECK(aborted(spawn(argv[0], { argv[1], argv[2], "child", "sticky", out })));
        const std::string why = slurp(out);
        printf("a sticky error: %s\n", why.c_str());
        CHECK(why.compare(0, 5, "CUDA ") == 0);
    }
    gpu_close(g);

    // the server and a fault the GPU cannot get over: every request gets an answer
    std::remove((out + ".port").c_str());
    const pid_t pid = spawn(argv[0], { argv[1], argv[2], "child", "server", out });
    int port = 0;
    for (int i = 0; i < 6000 && !port; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        port = atoi(slurp(out + ".port").c_str());
    }
    CHECK(port > 0);
    std::vector<reply> got(3);
    std::vector<std::thread> ts;
    for (size_t k = 0; port && k < got.size(); k++) ts.emplace_back([&, k] { got[k] = ask(port, body(eval + page, k == 0)); });
    for (std::thread & t : ts) t.join();
    for (const reply & r : got) {
        printf("  %d %s\n", r.status, r.finish.c_str());
        CHECK(r.status == 500 || (r.status == 200 && r.finish == "error"));
    }
    CHECK(aborted(pid));

    // faults it gets over: the request gets its text, or a 500 if it fails alone too; the server goes on
    engine * e = engine_open(models + lm, models + mm, 0, err);
    CHECK(e != nullptr);
    if (!e) return test_result("gpu_faults");
    std::vector<image_u8> pages(1);
    CHECK(image_load(eval + page, pages[0], err, engine_orient(e)));
    ocr_result alone;
    CHECK(engine_ocr_pages(e, pages, engine_defaults(e), alone, err));
    with_server(e, [&](int port) {
        for (int n : { 1, 2, 5, 40 }) {
            gpu_fault_in = n;
            CHECK(ask(port, body(eval + page, n % 2)).text == alone.text);
            CHECK_EQ(gpu_fault_in.load(), 0);
        }
        gpu_fault_in = INT_MIN;
        const reply r = ask(port, body(eval + page, false));
        gpu_fault_in = 0;
        CHECK_EQ(r.status, 500);
        CHECK(ask(port, body(eval + page, true)).text == alone.text);
    });
    printf("faults it gets over: the text a page gets alone, or a 500\n");
    engine_close(e);
    return test_result("gpu_faults");
}
