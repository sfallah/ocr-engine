#include "post.h"
#include "bin_reader.h"
#include "test.h"

using namespace eng;

static std::string str(bin_reader & r) {
    const std::vector<uint8_t> b = r.bytes(r.i32());
    return std::string(b.begin(), b.end());
}

int main(int argc, char ** argv) {
    const std::string goldens = test_arg(argc, argv, 2);
    bin_reader r(goldens + "/post/cases.bin");
    CHECK(r.ok());
    if (!r.ok()) return test_result("post");
    const int n_cases = r.i32();
    CHECK(n_cases > 1000);
    int n_items = 0, n_boxes = 0;
    for (int c = 0; c < n_cases; c++) {
        const std::string text = str(r), stripped = str(r);
        CHECK(strip_grounding(text) == stripped);
        const std::vector<ground_item> items = parse_grounding(text);
        const int n = r.i32();
        CHECK_EQ((int) items.size(), n);
        for (int i = 0; i < n; i++) {
            const std::string label = str(r), box_text = str(r);
            const std::vector<int32_t> box = r.i32s();
            const int begin = r.i32(), end = r.i32();
            if (i >= (int) items.size()) continue;
            const ground_item & it = items[i];
            CHECK(it.label == label && it.box_text == box_text && (int) it.begin == begin && (int) it.end == end);
            CHECK(std::vector<int32_t>(it.box.begin(), it.box.end()) == box);
            n_boxes += !box.empty();
        }
        n_items += n;
    }
    CHECK(n_items > 1000 && n_boxes > 500);
    printf("post: %d texts, %d items, %d with boxes\n", n_cases, n_items, n_boxes);

    // several pages as Unlimited-OCR's infer_multi() returns them with save_results, without the pictures' lines
    bin_reader d(goldens + "/post/pages.bin");
    CHECK(d.ok());
    const int n_docs = d.ok() ? d.i32() : 0;
    CHECK(n_docs > 1000);
    for (int c = 0; c < n_docs; c++) {
        const std::string text = str(d), plain = str(d);
        CHECK(plain_pages(text, (size_t) d.i32()) == plain);
    }
    printf("post: %d documents\n", n_docs);
    return test_result("post");
}
