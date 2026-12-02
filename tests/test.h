// Minimal test helpers: CHECK counts failures, the test's main returns test_result().
#pragma once

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>

static int test_failures = 0;
static int test_checks = 0;

#define CHECK(cond) do { test_checks++; if (!(cond)) { test_failures++; fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); } } while (0)
#define CHECK_EQ(a, b) do { test_checks++; if (!((a) == (b))) { test_failures++; fprintf(stderr, "%s:%d: CHECK_EQ failed: %s == %s\n", __FILE__, __LINE__, #a, #b); } } while (0)

static inline int test_result(const char * name) {
    printf("%s: %d checks, %d failed\n", name, test_checks, test_failures);
    return test_failures ? 1 : 0;
}

// A fingerprint is FNV-1a over the bytes of a result: equal only if every bit is. A build gives the same bits run
// after run on one GPU architecture (gpu_arch), not across architectures, so they are recorded per architecture; on
// one without a record the fingerprint is printed and not checked.
struct fingerprint { const char * arch; uint64_t hash; };

static inline uint64_t fnv1a(const void * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *) p)[i]) * 1099511628211ull;
    return h;
}

static inline void check_fingerprint(const char * what, uint64_t hash, const std::string & arch, std::initializer_list<fingerprint> recorded) {
    for (const fingerprint & f : recorded)
        if (arch == f.arch) {
            printf("%s fingerprint %016llx on %s (recorded %016llx)\n", what, (unsigned long long) hash, f.arch, (unsigned long long) f.hash);
            CHECK(hash == f.hash);
            return;
        }
    printf("%s fingerprint %016llx on %s (none recorded)\n", what, (unsigned long long) hash, arch.c_str());
}

// tests get <model dir> <goldens dir> from ctest
static inline std::string test_arg(int argc, char ** argv, int i) {
    if (argc <= i) { fprintf(stderr, "usage: %s <model dir> <goldens dir>\n", argv[0]); exit(2); }
    return argv[i];
}
