// Training SGEMM/GEMM_EX interposer; rocBLAS still performs each GEMM.
// Baseline mode rounds both operands into scratch buffers. Producer-fused
// mode checks pre-rounded operands during verification, then reuses them with
// the skip policy. No weight identity/pointer cache is used during training.
#include "rne_kernel.h"
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <mutex>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <cstdint>

extern "C" int rocblas_sgemm(void *, int, int, int, int, int, const float *, const float *, int,
                             const float *, int, const float *, float *, int);
extern "C" int rocblas_gemm_ex(void *, int, int, int, int, int, const void *, const void *, int,
                               int, const void *, int, int, const void *, const void *, int, int,
                               void *, int, int, int, int, int32_t, uint32_t);
extern "C" int graphcast_verify_prerounded(const float *, int, int, int, void *);
namespace {
// rocBLAS ABI values used by the interposed C entry points.
constexpr int kOperationNone = 111;
constexpr int kDatatypeF32 = 151;
constexpr int kMathDefault = 0;
constexpr int kMathXf32 = 1;
using Lookup = void *(*)(void *, const char *);
Lookup lookup() {
    static auto f = (Lookup)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    if (!f)
        abort();
    return f;
}
void *native_gemm = nullptr;
void *native_ex = nullptr;
struct Ex {
    const void *c;
    int ldc;
    void *d;
    int ldd;
    int algo;
    int32_t solution;
    uint32_t flags;
};
std::mutex gate;
int mode = kMathDefault;
uint64_t calls = 0, rounded = 0;
std::string label = "init";
FILE *log_file = nullptr;
[[noreturn]] void fail(const char *why) {
    fprintf(stderr, "training precision fatal: %s\n", why);
    fflush(stderr);
    abort();
}
template <class T> T symbol(const char *name) {
    void *p = lookup()(RTLD_NEXT, name);
    if (!p) {
        void *h = dlopen("/public/software/compiler/dtk-26.04/lib/librocblas.so",
                         RTLD_LAZY | RTLD_NOLOAD);
        if (h)
            p = lookup()(h, name);
    }
    if (!p)
        fail(name);
    return (T)p;
}
} // namespace
extern "C" void *dlsym(void *handle, const char *name) {
    void *p = lookup()(handle, name);
    if (!strcmp(name, "rocblas_sgemm") && p && p != (void *)&rocblas_sgemm) {
        native_gemm = p;
        return (void *)&rocblas_sgemm;
    }
    if (!strcmp(name, "rocblas_gemm_ex") && p && p != (void *)&rocblas_gemm_ex) {
        native_ex = p;
        return (void *)&rocblas_gemm_ex;
    }
    return p;
}
extern "C" void training_select(int selected, const char *value) {
    std::lock_guard<std::mutex> hold(gate);
    if (selected < kMathDefault || selected > kMathXf32)
        fail("invalid mode");
    mode = selected;
    label = value;
    if (!log_file) {
        const char *path = getenv("TRAINING_GEMM_LOG");
        log_file = fopen(path ? path : "/dev/null", "a");
        if (!log_file)
            fail("log");
    }
}
extern "C" uint64_t training_calls() {
    std::lock_guard<std::mutex> hold(gate);
    return calls;
}
extern "C" uint64_t training_rounded() {
    std::lock_guard<std::mutex> hold(gate);
    return rounded;
}
static int route(void *h, int ta, int tb, int m, int n, int k, const float *alpha, const float *a,
                 int lda, const float *b, int ldb, const float *beta, float *c, int ldc,
                 const Ex *ex) {
    std::lock_guard<std::mutex> hold(gate);
    using Gemm = int (*)(void *, int, int, int, int, int, const float *, const float *, int,
                         const float *, int, const float *, float *, int);
    using GemmEx = int (*)(void *, int, int, int, int, int, const void *, const void *, int, int,
                           const void *, int, int, const void *, const void *, int, int, void *,
                           int, int, int, int, int32_t, uint32_t);
    auto gemm = [&](void *h, int ta, int tb, int m, int n, int k, const float *alpha,
                    const float *a, int lda, const float *b, int ldb, const float *beta, float *c,
                    int ldc) {
        if (ex) {
            auto fn = native_ex ? (GemmEx)native_ex : symbol<GemmEx>("rocblas_gemm_ex");
            return fn(h, ta, tb, m, n, k, alpha, a, kDatatypeF32, lda, b, kDatatypeF32, ldb, beta,
                      ex->c, kDatatypeF32, ex->ldc, ex->d, kDatatypeF32, ex->ldd, kDatatypeF32,
                      ex->algo, ex->solution, ex->flags);
        }
        return (native_gemm ? (Gemm)native_gemm : symbol<Gemm>("rocblas_sgemm"))(
            h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    };
    auto get = symbol<int (*)(void *, int *)>("rocblas_get_math_mode");
    auto set = symbol<int (*)(void *, int)>("rocblas_set_math_mode");
    auto stream_get = symbol<int (*)(void *, void **)>("rocblas_get_stream");
    int old = -1, actual = -1;
    void *stream = nullptr;
    if (get(h, &old) || set(h, mode) || get(h, &actual) || actual != mode || stream_get(h, &stream))
        fail("math mode or stream");
    const float *aa = a;
    const float *bb = b;
    if (mode) {
        // rocBLAS autotuning during compilation uses synthetic inputs, not lowered
        // model operands. Preserve the original RNE there; audit actual execution.
        const char *policy = label == "initialization" ? "baseline" : getenv("RNE_PRE_ROUNDED");
        if (policy && (!strcmp(policy, "verify") || !strcmp(policy, "skip"))) {
            if (!strcmp(policy, "verify")) {
                int av = graphcast_verify_prerounded(a, ta == kOperationNone ? m : k,
                                                     ta == kOperationNone ? k : m, lda, stream);
                int bv = graphcast_verify_prerounded(b, tb == kOperationNone ? k : n,
                                                     tb == kOperationNone ? n : k, ldb, stream);
                if (av || bv) {
                    fprintf(stderr, "PREROUNDED_FAIL m=%d n=%d k=%d a=%d b=%d\n", m, n, k, av, bv);
                    fail("unrounded GEMM operand or verifier error");
                }
            }
        } else {
            if (policy && strcmp(policy, "baseline"))
                fail("unknown RNE_PRE_ROUNDED policy");
            aa = graphcast_round_scratch(a, ta == kOperationNone ? m : k,
                                         ta == kOperationNone ? k : m, lda, stream, 0);
            bb = graphcast_round_scratch(b, tb == kOperationNone ? k : n,
                                         tb == kOperationNone ? n : k, ldb, stream, 1);
            if (!aa || !bb)
                fail("operand rounding");
        }
        // Counts GEMMs on the RNE path, including verified/skipped operands.
        // This is not the number of standalone rounding kernel launches.
        ++rounded;
    }
    int status = gemm(h, ta, tb, m, n, k, alpha, aa, lda, bb, ldb, beta, c, ldc);
    if (set(h, old) || status)
        fail("GEMM or restoration");
    ++calls;
    if (log_file) {
        fprintf(
            log_file,
            "{\"label\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"ta\":%d,\"tb\":%d,\"mode\":%d,\"rounded\":%s,\"api\":\"%s\",\"algo\":%d,\"solution\":%d,\"stream\":\"%p\"}\n",
            label.c_str(), m, n, k, ta, tb, actual, mode ? "true" : "false",
            ex ? "gemm_ex" : "sgemm", ex ? ex->algo : 0, ex ? ex->solution : 0, stream);
        fflush(log_file);
    }
    return status;
}

extern "C" int rocblas_sgemm(void *h, int ta, int tb, int m, int n, int k, const float *alpha,
                             const float *a, int lda, const float *b, int ldb, const float *beta,
                             float *c, int ldc) {
    return route(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, nullptr);
}
extern "C" int rocblas_gemm_ex(void *h, int ta, int tb, int m, int n, int k, const void *alpha,
                               const void *a, int at, int lda, const void *b, int bt, int ldb,
                               const void *beta, const void *c, int ct, int ldc, void *d, int dt,
                               int ldd, int compute, int algo, int32_t solution, uint32_t flags) {
    if (at != kDatatypeF32 || bt != kDatatypeF32 || ct != kDatatypeF32 || dt != kDatatypeF32 ||
        compute != kDatatypeF32)
        fail("training GEMM_EX requires FP32 storage and compute");
    Ex ex{c, ldc, d, ldd, algo, solution, flags};
    return route(h, ta, tb, m, n, k, (const float *)alpha, (const float *)a, lda, (const float *)b,
                 ldb, (const float *)beta, (float *)d, ldd, &ex);
}
