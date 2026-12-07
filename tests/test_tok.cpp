// Goldens: tools/dump_tok_goldens.py, which also explains the flags.
#include "tok.h"
#include "bin_reader.h"
#include "test.h"

#include <algorithm>
#include <climits>

using namespace eng;

enum { INVALID = 1, DRIFT = 2, PLAIN = 4, PLAIN_GGUF = 8 };
enum { SKIP = 1, SKIP_GGUF = 2 };

static std::string str(bin_reader & r) {
    const std::vector<uint8_t> b = r.bytes(r.i32());
    return std::string(b.begin(), b.end());
}

// CHECK for one golden case: counted alike, but only the first failures are printed, each with its case
static void check_case(bool ok, const char * what, int index, const std::string & text) {
    test_checks++;
    if (ok || test_failures++ >= 20) return;
    fprintf(stderr, "%s failed, case %d: \"", what, index);
    for (size_t i = 0; i < text.size() && i < 48; i++) {
        const unsigned char ch = text[i];
        fprintf(stderr, ch >= 0x20 && ch < 0x7f && ch != '\\' ? "%c" : "\\x%02x", ch);
    }
    fprintf(stderr, "\"%s\n", text.size() > 48 ? "..." : "");
}

int main(int argc, char ** argv) {
    const std::string model = test_arg(argc, argv, 1) + "/deepseek-ai/deepseek-ocr-bf16.gguf";
    const std::string goldens = test_arg(argc, argv, 2) + "/tok/";
    std::string err;
    gguf_file f;
    tokenizer tok;
    CHECK(f.open(model, err) && tok.load(f, err));
    if (!err.empty()) { fprintf(stderr, "%s\n", err.c_str()); return 1; }

    CHECK_EQ(tok.n_vocab(), 129280);
    CHECK_EQ(tok.bos(), 0);
    CHECK_EQ(tok.eos(), 1);
    CHECK_EQ(tok.pad(), 2);
    CHECK_EQ(tok.token_id("<image>"), 128815);
    CHECK_EQ(tok.token_id("<|grounding|>"), 128820);
    CHECK_EQ(tok.token_id("\n"), 201);
    CHECK_EQ(tok.token_id(" OCR"), 126041);
    CHECK_EQ(tok.token_id("no such token"), -1);
    CHECK(tok.token_text(128815) == "<image>" && tok.token_text(21431) == "Free" && tok.token_text(tok.eos()) == "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>");
    CHECK(tok.token_text(-1).empty() && tok.token_text(tok.n_vocab()).empty());
    int found = 0;
    for (int32_t id = 0; id < tok.n_vocab(); id++) found += tok.token_id(tok.token_text(id)) == id;
    CHECK_EQ(found, tok.n_vocab());

    CHECK(tok.encode("<image>\nFree OCR.", true, true) == (std::vector<int32_t>{ 0, 128815, 201, 21431, 126041, 16 }));
    CHECK(tok.encode("", false, true).empty());
    // HF takes no negative ids; here they are skipped like any other id without a token
    const int32_t odd[] = { -1, 35, INT_MIN };
    CHECK(tok.decode(odd, 3) == "A");

    bin_reader enc(goldens + "encode.bin");
    CHECK(enc.ok());
    if (!enc.ok()) return test_result("tok");
    std::vector<std::string> groups(enc.i32());
    for (std::string & g : groups) g = str(enc);
    std::vector<int> per_group(groups.size());
    const int n_encode = enc.i32();
    CHECK(n_encode > 100000);
    int n_invalid = 0, n_drift = 0, n_plain_gguf = 0;
    for (int c = 0; c < n_encode; c++) {
        const int group = enc.i32(), flags = enc.i32();
        const std::string text = str(enc);
        const std::vector<int32_t> want = enc.i32s();
        const std::vector<int32_t> plain = flags & PLAIN ? enc.i32s() : want;

        const std::vector<int32_t> got = tok.encode(text, false, true);
        check_case(got == want, "encode", c, text);
        check_case(tok.encode(text, false, false) == plain, "encode without special tokens", c, text);
        const std::vector<int32_t> bos = tok.encode(text, true, true);
        check_case(bos.size() == want.size() + 1 && bos[0] == tok.bos() && std::equal(want.begin(), want.end(), bos.begin() + 1), "encode with bos", c, text);

        // HF decodes the ids back to the text it was given, the generator asserts that
        const std::string back = tok.decode(got.data(), got.size());
        if (!(flags & INVALID)) check_case(back == text, "decode of encode", c, text);
        check_case(tok.encode(back, false, true) == got, "encode of decode", c, text);

        per_group[group]++;
        n_invalid += (flags & INVALID) != 0;
        n_drift += (flags & DRIFT) != 0;
        n_plain_gguf += (flags & PLAIN_GGUF) != 0;
    }

    bin_reader dec(goldens + "decode.bin");
    CHECK(dec.ok());
    if (!dec.ok()) return test_result("tok");
    const int n_decode = dec.i32();
    CHECK(n_decode > 100000);
    int n_skip_gguf = 0;
    for (int c = 0; c < n_decode; c++) {
        const int flags = dec.i32();
        const std::vector<int32_t> ids = dec.i32s();
        const std::string text = str(dec);
        const std::string skip = flags & SKIP ? str(dec) : text;
        check_case(tok.decode(ids.data(), ids.size()) == text, "decode", c, text);
        check_case(tok.decode(ids.data(), ids.size(), false) == skip, "decode without special tokens", c, text);
        n_skip_gguf += (flags & SKIP_GGUF) != 0;
    }

    // Unlimited-OCR-2: the same checks on goldens around its four user-defined tokens (dump_uocr2_host_goldens.py)
    gguf_file f2;
    tokenizer tok2;
    CHECK(f2.open(test_arg(argc, argv, 1) + "/baidu/unlimited-ocr-2-bf16.gguf", err) && tok2.load(f2, err));
    if (!err.empty()) fprintf(stderr, "%s\n", err.c_str());
    CHECK_EQ(tok2.token_id("<PAGE>"), 128827);
    CHECK(tok2.encode("a<PAGE>b<image>c", false, true) == (std::vector<int32_t>{ 67, 128827, 68, 128815, 69 }));
    CHECK(tok2.encode("a<PAGE>b<image>c", false, false) == (std::vector<int32_t>{ 67, 128827, 68, 30, 10253, 32, 69 }));
    const int32_t page_eos[] = { 128827, 1 };
    CHECK(tok2.decode(page_eos, 2, false) == "<PAGE>");
    bin_reader enc2(test_arg(argc, argv, 2) + "/uocr2-host/tok/encode.bin"), dec2(test_arg(argc, argv, 2) + "/uocr2-host/tok/decode.bin");
    CHECK(enc2.ok() && dec2.ok());
    int n_encode2 = 0, n_decode2 = 0, n_plain2 = 0;
    if (enc2.ok() && dec2.ok()) {
        for (int g = enc2.i32(); g > 0; g--) str(enc2);
        n_encode2 = enc2.i32();
        for (int c = 0; c < n_encode2; c++) {
            enc2.i32();
            const int flags = enc2.i32();
            const std::string text = str(enc2);
            const std::vector<int32_t> want = enc2.i32s();
            const std::vector<int32_t> plain = flags & PLAIN ? enc2.i32s() : want;
            n_plain2 += (flags & PLAIN) != 0;
            const std::vector<int32_t> got = tok2.encode(text, false, true);
            check_case(got == want, "uocr2 encode", c, text);
            check_case(tok2.encode(text, false, false) == plain, "uocr2 encode without special tokens", c, text);
            check_case(tok2.decode(got.data(), got.size()) == text, "uocr2 decode of encode", c, text);
        }
        n_decode2 = dec2.i32();
        for (int c = 0; c < n_decode2; c++) {
            const int flags = dec2.i32();
            const std::vector<int32_t> ids = dec2.i32s();
            const std::string text = str(dec2);
            const std::string skip = flags & SKIP ? str(dec2) : text;
            check_case(tok2.decode(ids.data(), ids.size()) == text, "uocr2 decode", c, text);
            check_case(tok2.decode(ids.data(), ids.size(), false) == skip, "uocr2 decode without special tokens", c, text);
        }
    }
    CHECK(n_encode2 > 200 && n_decode2 > 200 && n_plain2 > 20);

    printf("tok: %d encode cases:", n_encode);
    for (size_t g = 0; g < groups.size(); g++) printf(" %s %d%s", groups[g].c_str(), per_group[g], g + 1 < groups.size() ? "," : "\n");
    printf("tok: %d decode cases\n", n_decode);
    // not exceptions to equality with the release tokenizer, but to how literally HF could be asked
    printf("tok: %d texts are not UTF-8, HF was given them with U+FFFD in place of the bad bytes\n", n_invalid);
    printf("tok: %d texts hold code points newer than Unicode 14.0, where the tokenizers version that wrote the goldens gives other ids than the release's\n", n_drift);
    printf("tok: %d texts and %d id sequences hold one of the 14 added tokens HF does not mark special but the GGUF types control: without special tokens they follow the GGUF\n",
           n_plain_gguf, n_skip_gguf);
    printf("tok: unlimited-ocr-2: %d encode cases (%d differ without special tokens), %d decode cases\n", n_encode2, n_plain2, n_decode2);
    return test_result("tok");
}
