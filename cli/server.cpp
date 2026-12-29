#include "server.h"

#include "backend.h"
#include "image.h"
#include "plan.h"
#include "post.h"

#include <httplib.h>
#include <json.hpp>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

using json = nlohmann::json;

namespace eng {

namespace {

const auto tick = std::chrono::milliseconds(100);   // how often a wait looks for a closed connection or the end

// one document between its connection and the GPU
struct request {
    ocr_job                 job;
    size_t                  n_pages = 0;
    size_t                  bytes = 0;     // of its decoded pages
    bool                    stream = false, usage = false;
    std::mutex              m;
    std::condition_variable cv;
    std::string             text;          // so far, for a stream
    bool                    ended = false, ok = false;
    ocr_result              r;
    std::string             err;
    std::atomic<bool>       gone{false};   // nobody waits for it any more
    // of the GPU's thread
    size_t                  decoded = 0;   // ids whose text is in raw
    std::string             raw;
};
using request_ptr = std::shared_ptr<request>;

struct http_error { int status; std::string what; };

std::string dump(const json & j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

void answer(httplib::Response & res, int status, const std::string & what) {
    res.status = status;
    res.set_content(dump({ { "error", { { "message", what }, { "type", status < 500 ? "invalid_request_error" : "server_error" }, { "code", status } } } }), "application/json");
}

// json.hpp 3.12.0 copies and writes a value by recursion, so a deep one would end the stack (nlohmann/json#5387)
bool too_deep(const std::string & s) {
    int depth = 0;
    bool text = false;
    for (size_t i = 0; i < s.size(); i++) {
        if (text) {
            if (s[i] == '\\') i++;
            else if (s[i] == '"') text = false;
        } else if (s[i] == '"') text = true;
        else if (s[i] == '[' || s[i] == '{') { if (++depth > 32) return true; }
        else if (s[i] == ']' || s[i] == '}') depth--;
    }
    return false;
}

bool base64(const char * s, size_t n, std::vector<uint8_t> & out) {
    while (n && s[n - 1] == '=') n--;
    if (n == 0 || n % 4 == 1) return false;
    out.reserve(n / 4 * 3 + 2);
    uint32_t v = 0;
    int bits = 0;
    for (size_t i = 0; i < n; i++) {
        const char c = s[i];
        const int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
        if (d < 0) return false;
        v = v << 6 | (uint32_t) d;
        if ((bits += 6) >= 8) out.push_back((uint8_t) (v >> (bits -= 8)));
    }
    return true;
}

// The prompt with this text: the text as it is if it places the images itself, else with the <image> of the default
// prompt in front, which each model has in its own way
std::string prompt_of(const std::string & standard, const std::string & text) {
    if (text.find("<image>") != std::string::npos) return text;
    size_t at = standard.find("<image>");
    if (at == std::string::npos) return text;
    at += 7;
    while (at < standard.size() && standard[at] == '\n') at++;
    return standard.substr(0, at) + std::string(py_strip(text));
}

int whole(const json & v, const char * name) {
    if (!v.is_number_integer() || v < 1) throw http_error{ 400, std::string(name) + " is a whole number from 1 on" };
    return v > INT32_MAX ? INT32_MAX : v.get<int>();
}

// custom_params, the guards' settings of the release's SGLang servers; what is not given stays as it is
void read_guards(const json & c, const token_ids & ids, ocr_params & p) {
    if (!c.is_object()) throw http_error{ 400, "custom_params is an object" };
    bool off = false;
    for (auto it = c.begin(); it != c.end(); ++it) {
        const std::string & key = it.key();
        const json & v = it.value();
        if (v.is_null()) continue;
        const std::string name = "custom_params." + key.substr(0, 64);
        const auto number = [&](const json & x) {
            if (!x.is_number_integer()) throw http_error{ 400, name + (&x == &v ? " is a whole number" : " holds whole numbers") };
            if (x.is_number_unsigned()) return (int) std::min<uint64_t>(x.get<uint64_t>(), INT32_MAX);
            return (int) std::min<int64_t>(std::max<int64_t>(x.get<int64_t>(), 0), INT32_MAX);
        };
        if (key == "ngram_size") {
            p.guard.n = number(v);
        } else if (key == "window_size") {
            p.guard.window = p.guard_window_pages = number(v);
            off = p.guard.window == 0;   // for ngram_guard 0 is the whole sequence
        } else if (key == "whitelist_token_ids") {
            if (!v.is_array() || v.size() > 1000) throw http_error{ 400, name + " is a list of at most 1000 token ids" };
            p.guard.whitelist.clear();
            for (const json & id : v) {
                p.guard.whitelist.push_back(number(id));
                if (id < 0 || id >= ids.n_vocab) throw http_error{ 400, name + " has an id that is not a token's" };
            }
        } else if (key == "max_page_tokens" || key == "page_token_id") {
            if (ids.page < 0) throw http_error{ 400, name + ": the model has no page guard" };
            if (key == "max_page_tokens") p.max_page_tokens = number(v);
            else if (number(v) != ids.page) throw http_error{ 400, name + " is " + std::to_string(ids.page) + " for this model" };
            p.page_guard = true;
        } else if (key == "eos_token_id") {
            if (number(v) != ids.eos) throw http_error{ 400, name + " is " + std::to_string(ids.eos) + " for this model" };
        } else throw http_error{ 400, name + " is not supported" };
    }
    if (off) p.guard.n = 0;
}

struct server {
    engine *               e;
    const ocr_params &     defaults;
    const server_options & o;
    const std::atomic<bool> & stop;

    server(engine * e, const ocr_params & d, const server_options & o, const std::atomic<bool> & stop) : e(e), defaults(d), o(o), stop(stop) {}

    std::mutex              m;
    std::condition_variable cv;
    std::deque<request_ptr> waiting;
    size_t                  open = 0;        // requests with a document, waiting or read
    size_t                  held = 0;        // bytes of their decoded pages
    bool                    closed = false;
    uint64_t                count = 0;
    std::mutex              decoding;        // of images, one request at a time: each may take half a gigabyte
    std::map<uint64_t, request_ptr> reading; // of the GPU's thread

    void parse(const std::string & body, request & q) {
        if (too_deep(body)) throw http_error{ 400, "the JSON is nested too deeply" };
        const json j = json::parse(body, nullptr, false);
        if (!j.is_object()) throw http_error{ 400, "the body is not a JSON object" };
        const auto given = [&](const char * k) { return j.contains(k) && !j[k].is_null(); };
        if (given("temperature") && j["temperature"] != 0) throw http_error{ 400, "only temperature 0 is supported: the most likely token is always taken" };
        if (given("n") && j["n"] != 1) throw http_error{ 400, "only n = 1 is supported" };
        if (given("stream") && !j["stream"].is_boolean()) throw http_error{ 400, "stream is true or false" };
        q.stream = given("stream") && j["stream"].get<bool>();
        q.usage = given("stream_options") && j["stream_options"].is_object() && j["stream_options"].value("include_usage", json()) == true;
        ocr_params & p = q.job.p = defaults;
        for (const char * k : { "max_tokens", "max_completion_tokens" }) if (given(k)) p.max_new_tokens = std::min(defaults.max_new_tokens, whole(j[k], k));
        if (given("images_config") && j["images_config"].is_object()) {   // of the release's SGLang servers
            const json & c = j["images_config"];
            std::string mode, err;
            if (c.contains("crop_mode") && c["crop_mode"].is_boolean()) mode = c["crop_mode"].get<bool>() ? "gundam" : "base";
            if (c.contains("image_mode") && c["image_mode"].is_string()) mode = c["image_mode"];
            if (!mode.empty() && !engine_mode(e, mode, p, err)) throw http_error{ 400, err };
        }
        if (given("custom_params")) read_guards(j["custom_params"], engine_token_ids(e), p);

        if (!given("messages") || !j["messages"].is_array() || j["messages"].size() != 1 || !j["messages"][0].is_object() || j["messages"][0].value("role", json()) != "user")
            throw http_error{ 400, "messages holds one message, of the user" };
        const json content = j["messages"][0].value("content", json());
        if (!content.is_array()) throw http_error{ 400, "no image: content is a list with an image_url part per page, and text if it is not to be the default prompt" };
        std::string text;
        for (const json & part : content) {
            const json type = part.is_object() ? part.value("type", json()) : json();
            if (type == "text" && part.contains("text") && part["text"].is_string()) {
                if ((text += part["text"].get_ref<const std::string &>()).size() > o.max_text) throw http_error{ 400, "the text is longer than " + std::to_string(o.max_text) + " bytes" };
                continue;
            }
            if (type != "image_url" || !part.contains("image_url")) throw http_error{ 400, "a part of content is neither text nor image_url" };
            const size_t most = engine_documents(e) ? o.max_pages : 1;
            if (q.job.pages.size() == most) throw http_error{ 400, most == 1 ? "the model reads one page a request" : "a request has at most " + std::to_string(most) + " pages" };
            const json & u = part["image_url"].is_object() && part["image_url"].contains("url") ? part["image_url"]["url"] : part["image_url"];
            if (!u.is_string()) throw http_error{ 400, "image_url has no url" };
            const std::string & url = u.get_ref<const std::string &>();
            const std::string page = "image " + std::to_string(q.job.pages.size() + 1) + ": ";
            const size_t comma = url.find(',');
            if (url.compare(0, 5, "data:") || comma == std::string::npos || comma < 7 || url.compare(comma - 7, 7, ";base64"))
                throw http_error{ 400, page + "only data:image/...;base64,... is supported, no addresses or paths" };
            std::vector<uint8_t> file;
            if (!base64(url.data() + comma + 1, url.size() - comma - 1, file)) throw http_error{ 400, page + "not valid base64" };
            image_u8 im;
            std::string err;
            std::lock_guard<std::mutex> one(decoding);
            if (!image_read(file, im, err, engine_orient(e))) throw http_error{ 400, page + err };
            {
                std::lock_guard<std::mutex> l(m);
                if (q.bytes + im.px.size() > o.max_images) throw http_error{ 400, "the images are larger than " + std::to_string(o.max_images) + " bytes decoded" };
                if (held + im.px.size() > o.max_images) throw http_error{ 503, "the images of the requests now read take the memory" };
                held += im.px.size();
                q.bytes += im.px.size();
            }
            q.job.pages.push_back(std::move(im));
        }
        q.n_pages = q.job.pages.size();
        if (q.job.pages.empty()) throw http_error{ 400, "no image in the message" };
        if (!py_strip(text).empty()) {
            p.prompt_pages = prompt_of(defaults.prompt_pages, text);
            p.prompt = prompt_of(defaults.prompt, text);
        }
    }

    json body(const request & q, const char * object, const char * key, json value, json finish) const {
        return { { "id", "chatcmpl-" + std::to_string(q.job.id) }, { "object", object }, { "created", std::time(nullptr) }, { "model", o.model },
                 { "choices", json::array({ { { "index", 0 }, { key, std::move(value) }, { "finish_reason", std::move(finish) } } }) } };
    }

    static json usage(const request & q) {
        return { { "prompt_tokens", q.r.n_prompt }, { "completion_tokens", q.r.ids.size() }, { "total_tokens", q.r.n_prompt + q.r.ids.size() } };
    }

    // out of memory may pass, a failed GPU or model is the server's
    static int status_of(const std::string & err) {
        if (err == "stopped" || err.find("memory") != std::string::npos || err.find("Memory") != std::string::npos) return 503;
        return !err.compare(0, 6, "Metal ") || !err.compare(0, 5, "CUDA ") || err == "no token could be chosen" ? 500 : 400;
    }

    void complete(const httplib::Request & req, httplib::Response & res) {
        // a page in a browser cannot send this type to another site without asking first, and it gets no answer
        if (req.get_header_value("Content-Type").compare(0, 16, "application/json")) { answer(res, 415, "the Content-Type is application/json"); return; }
        // the place in the queue is taken before the images are decoded, and given back when the last holder is gone
        const auto q = std::make_shared<request>();
        {
            std::lock_guard<std::mutex> l(m);
            if (closed || open >= o.places + o.queue) {
                res.set_header("Retry-After", "5");
                answer(res, 503, closed ? "the server is shutting down" : "too many requests are waiting");
                return;
            }
            open++;
            q->job.id = ++count;
        }
        const std::shared_ptr<void> place(nullptr, [this, q](void *) {
            q->gone = true;
            std::lock_guard<std::mutex> l(m);
            open--;
            held -= q->bytes;
        });
        try {
            parse(req.body, *q);
        } catch (const http_error & x) {
            if (x.status == 503) res.set_header("Retry-After", "5");
            answer(res, x.status, x.what);
            return;
        }
        {
            std::lock_guard<std::mutex> l(m);
            if (closed) { answer(res, 503, "the server is shutting down"); return; }
            waiting.push_back(q);
        }
        cv.notify_one();

        // a stream answers once there is text, so that an error before it has its status
        std::unique_lock<std::mutex> l(q->m);
        while (!q->ended && !(q->stream && !q->text.empty())) {
            if (req.is_connection_closed()) return;
            q->cv.wait_for(l, tick);
        }
        if (q->ended && !q->ok) { answer(res, status_of(q->err), q->err); return; }
        if (!q->stream) {
            json j = body(*q, "chat.completion", "message", { { "role", "assistant" }, { "content", q->text } }, q->r.hit_limit ? "length" : "stop");
            j["usage"] = usage(*q);
            res.set_content(dump(j), "application/json");
            return;
        }
        l.unlock();
        const auto sent = std::make_shared<size_t>(0);
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [this, q, place, sent](size_t, httplib::DataSink & sink) {
            try { return send(*q, *sent, sink); } catch (...) { return false; }   // the library would let it end the program
        });
    }

    // the next part of a stream; false ends the connection
    bool send(request & q, size_t & sent, httplib::DataSink & sink) {
        const auto event = [&](const json & j) { const std::string s = "data: " + dump(j) + "\n\n"; return sink.write(s.data(), s.size()); };
        std::unique_lock<std::mutex> w(q.m);
        while (!q.ended && q.text.size() == sent) {
            if (!sink.is_writable()) return false;
            q.cv.wait_for(w, tick);
        }
        const std::string more = q.text.substr(std::min(sent, q.text.size()));
        const bool ended = q.ended;
        w.unlock();
        if (!more.empty()) {
            json delta = { { "content", more } };
            if (sent == 0) delta["role"] = "assistant";
            sent += more.size();
            if (!event(body(q, "chat.completion.chunk", "delta", std::move(delta), nullptr))) return false;
        }
        if (!ended) return true;
        if (q.ok) {
            if (!event(body(q, "chat.completion.chunk", "delta", json::object(), q.r.hit_limit ? "length" : "stop"))) return false;
            if (q.usage) {
                json j = body(q, "chat.completion.chunk", "delta", nullptr, nullptr);
                j["choices"] = json::array();
                j["usage"] = usage(q);
                if (!event(j)) return false;
            }
        } else if (!event({ { "error", { { "message", q.err }, { "type", "server_error" }, { "code", status_of(q.err) } } } })) return false;
        const std::string end = "data: [DONE]\n\n";
        if (!sink.write(end.data(), end.size())) return false;
        sink.done();
        return true;
    }

    // ---- the GPU's thread

    bool next(ocr_job & job, bool idle) {
        std::unique_lock<std::mutex> l(m);
        for (;;) {
            if (stop) return false;
            while (!waiting.empty() && waiting.front()->gone) waiting.pop_front();
            if (!waiting.empty()) break;
            if (!idle) return false;
            cv.wait_for(l, tick);
        }
        const request_ptr q = waiting.front();
        waiting.pop_front();
        job = std::move(q->job);
        reading[job.id] = q;
        return true;
    }

    bool token(uint64_t id, const std::vector<int32_t> & ids) {
        request & q = *reading.at(id);
        if (q.gone || stop) return false;
        // a document that lost its memory is read again from its first token, to the same text
        if (!q.stream || o.plain || ids.size() <= q.decoded) return true;
        // a character may end in a later token: what ends in U+FFFD waits, as does space that the end would strip
        const std::string piece = engine_text(e, ids.data() + q.decoded, ids.size() - q.decoded);
        if (piece.size() >= 3 && !piece.compare(piece.size() - 3, 3, "\xEF\xBF\xBD")) return true;
        q.raw += piece;
        q.decoded = ids.size();
        publish(q, engine_strips(e) ? std::string(py_strip(q.raw)) : q.raw);
        return true;
    }

    static void publish(request & q, std::string text) {
        std::lock_guard<std::mutex> l(q.m);
        if (text.size() == q.text.size()) return;
        q.text = std::move(text);
        q.cv.notify_all();
    }

    static void end(request & q, const std::string & err) {
        std::lock_guard<std::mutex> l(q.m);
        q.err = err;
        q.ended = true;
        q.cv.notify_all();
    }

    // no more requests; those that wait, and with read those being read, end with err
    void close(const std::string & err, bool read) {
        std::lock_guard<std::mutex> l(m);
        closed = true;
        for (const request_ptr & q : waiting) end(*q, err);
        waiting.clear();
        if (read) for (const auto & r : reading) end(*r.second, err);
    }

    void done(uint64_t id, bool ok, ocr_result & r, const std::string & err) {
        const auto it = reading.find(id);
        const request_ptr q = it->second;
        reading.erase(it);
        const size_t n = q->n_pages;
        if (o.stats) o.stats("request " + std::to_string(id) + ", " + std::to_string(n) + (n == 1 ? " page: " : " pages: ") + (ok ? stats_line(r) : err));
        std::lock_guard<std::mutex> l(q->m);
        if (ok) q->text = !o.plain ? r.text : n > 1 ? plain_pages(r.text, n) : strip_grounding(r.text);
        q->r = std::move(r);
        q->ok = ok;
        q->err = err;
        q->ended = true;
        q->cv.notify_all();
    }
};

} // namespace

std::string stats_line(const ocr_result & r) {
    char s[300];
    snprintf(s, sizeof s, "prompt %d tokens, generated %zu%s, preprocess %.1f ms, encode %.1f ms, prefill %.1f ms, first token %.1f ms, decode %.1f ms",
             r.n_prompt, r.ids.size(), r.hit_limit ? " (token limit reached)" : "", r.preprocess_ms, r.encode_ms, r.prefill_ms, r.first_token_ms, r.decode_ms);
    return s;
}

bool serve(engine * e, const ocr_params & defaults, const server_options & o, const std::atomic<bool> & stop, const std::function<void(int port)> & ready,
           std::string & err) {
    server s(e, defaults, o, stop);
    httplib::Server http;
    http.new_task_queue = [&] { return new httplib::ThreadPool(8, o.places + o.queue + 8); };
    http.set_payload_max_length(o.max_body);
    http.set_keep_alive_timeout(2);
    http.set_tcp_nodelay(true);
    // the library's default lets a second server take the same port without an error
    http.set_socket_options([](auto sock) {
        const int on = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, (const char *) &on, sizeof on);
    });
    const bool local = o.host == "127.0.0.1" || o.host == "localhost" || o.host == "::1";
    http.set_pre_routing_handler([local](const httplib::Request & req, httplib::Response & res) {
        if (!local) return httplib::Server::HandlerResponse::Unhandled;
        // a web page whose name was made to point here still sends its own name
        std::string h = req.get_header_value("Host");
        const size_t colon = h.rfind(':');
        if (colon != std::string::npos && h.find(']', colon) == std::string::npos) h.resize(colon);
        if (h == "127.0.0.1" || h == "localhost" || h == "[::1]") return httplib::Server::HandlerResponse::Unhandled;
        answer(res, 403, "this server answers to localhost only");
        return httplib::Server::HandlerResponse::Handled;
    });
    http.set_error_handler([](const httplib::Request &, httplib::Response & res) {
        if (res.body.empty()) answer(res, res.status, res.status == 404 ? "no such path" : res.status == 413 ? "the request is too large" : "the request failed");
    });
    http.set_exception_handler([](const httplib::Request &, httplib::Response & res, std::exception_ptr x) {
        std::string what = "the request failed";
        try { std::rethrow_exception(x); } catch (const std::exception & y) { what = y.what(); } catch (...) {}
        answer(res, 500, what);
    });
    http.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        std::lock_guard<std::mutex> l(s.m);
        res.set_content(dump({ { "status", "ok" }, { "requests", s.open } }), "application/json");
    });
    http.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(dump({ { "object", "list" }, { "data", json::array({ { { "id", o.model }, { "object", "model" }, { "created", 0 }, { "owned_by", "ocr-engine" } } }) } }), "application/json");
    });
    http.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) { s.complete(req, res); });

    const int port = o.port ? (http.bind_to_port(o.host, o.port) ? o.port : -1) : http.bind_to_any_port(o.host);
    if (port < 0) { err = "cannot listen on " + o.host + ":" + std::to_string(o.port) + "; is the port in use?"; return false; }
    std::thread listener([&] { http.listen_after_bind(); });
    http.wait_until_ready();
    ready(port);
    // the GPU cannot go on: every request is answered before the program ends
    gpu_on_fatal([&](const std::string & why) {
        s.close(why, true);
        http.stop();
        listener.join();
    });
    engine_ocr_many(e, o.places, [&](ocr_job & job, bool idle) { return s.next(job, idle); },
                    [&](uint64_t id, bool ok, ocr_result & r, const std::string & why) { s.done(id, ok, r, why); },
                    [&](uint64_t id, const std::vector<int32_t> & ids) { return s.token(id, ids); });
    gpu_on_fatal(nullptr);
    s.close("stopped", false);
    http.stop();
    listener.join();
    return true;
}

} // namespace eng
