// The engine over HTTP, in the form of OpenAI's chat completions:
//   POST /v1/chat/completions   one user message with images as data: URLs; text in it replaces the default prompt
//   GET  /v1/models, GET /health
// Connections have threads of their own, the GPU only the caller's.
#pragma once

#include "engine.h"

#include <atomic>
#include <cstddef>
#include <functional>
#include <string>

namespace eng {

struct server_options {
    std::string host = "127.0.0.1";
    int         port = 8080;        // 0: any that is free
    uint32_t    places = 8;         // documents read together
    size_t      queue = 32;         // documents that wait for a place; more are refused with 503
    size_t      max_body = 100u << 20;
    size_t      max_pages = 32;     // of a request, for a model that reads documents
    size_t      max_images = 8ull << 30;   // bytes of decoded pages that the requests hold at once
    size_t      max_text = 1u << 16;
    bool        plain = false;      // without the grounding markup
    std::string model = "ocr";      // its name in the answers
    std::function<void(const std::string & line)> stats;   // gets a line for every document that ends, on the GPU's thread
};

// the token counts and times of a document that was read together with others
std::string stats_line(const ocr_result & r);

// Serves until stop is true; ready gets the port. False with err if it cannot listen.
bool serve(engine * e, const ocr_params & defaults, const server_options & o, const std::atomic<bool> & stop, const std::function<void(int port)> & ready,
           std::string & err);

} // namespace eng
