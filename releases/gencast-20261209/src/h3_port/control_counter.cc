// Same frozen rocBLAS FFI handler as AV, with a distinct QK target and call counter.
#include <atomic>
#include <cstdint>
struct XLA_FFI_CallFrame;
struct XLA_FFI_Error;
extern "C" XLA_FFI_Error* GencastSelectiveXf32Matmul(XLA_FFI_CallFrame*);
static std::atomic<std::uint64_t> launches{0};
extern "C" XLA_FFI_Error* GencastRocblasQk(XLA_FFI_CallFrame* frame) {
    auto* error = GencastSelectiveXf32Matmul(frame);
    if (error == nullptr) launches.fetch_add(1, std::memory_order_relaxed);
    return error;
}
extern "C" std::uint64_t GencastRocblasQkCount() {
    return launches.load(std::memory_order_relaxed);
}
