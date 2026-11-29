// XLA FFI launcher for the separately compiled FlagGems MM code object.
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>

#include <hip/hip_runtime.h>
#include "xla/ffi/api/ffi.h"

#ifndef GC_PHYSICAL_K
#define GC_PHYSICAL_K GC_DEPTH
#endif
#ifndef GC_PHYSICAL_N
#define GC_PHYSICAL_N GC_COLS
#endif

namespace ffi = xla::ffi;
namespace {

constexpr unsigned kBatch = 1;
constexpr unsigned kRows = GC_ROWS;
constexpr unsigned kCols = GC_COLS;
constexpr unsigned kDepth = GC_DEPTH;
constexpr unsigned kTileRows = GC_TILE_M;
constexpr unsigned kTileCols = GC_TILE_N;
constexpr unsigned kThreads = GC_WARPS * 64;
constexpr unsigned kGridX = ((kRows + kTileRows - 1) / kTileRows) *
                            ((kCols + kTileCols - 1) / kTileCols);

struct Kernel {
  hipModule_t module = nullptr;
  hipFunction_t function = nullptr;
  unsigned shared_bytes = 0;
  unsigned scratch_arg_count = 0;
};

// Keep each module loaded for the lifetime of its launching process. Queued
// kernels can still be using it after the typed FFI handler returns.
std::mutex kernel_mutex;
std::map<int, Kernel> kernels;
std::atomic<std::uint64_t> launches{0};

ffi::Error HipError(const char* operation, hipError_t status) {
  return ffi::Error::Internal(std::string(operation) + ": " +
                              hipGetErrorString(status));
}

bool ReadUnsigned(const char* name, unsigned* value) {
  const char* env = std::getenv(name);
  if (env == nullptr || *env == '\0') return false;
  std::string_view text(env);
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), *value);
  return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}

ffi::Error GetKernel(Kernel* result) {
  int device = -1;
  const auto device_status = hipGetDevice(&device);
  if (device_status != hipSuccess) return HipError("hipGetDevice", device_status);

  std::lock_guard<std::mutex> lock(kernel_mutex);
  const auto existing = kernels.find(device);
  if (existing != kernels.end()) {
    *result = existing->second;
    return ffi::Error::Success();
  }

  const char* path = std::getenv(GC_ENV_PREFIX "HSACO");
  const char* symbol = std::getenv(GC_ENV_PREFIX "KERNEL");
  Kernel kernel;
  if (path == nullptr || path[0] != '/' || symbol == nullptr || *symbol == '\0' ||
      !ReadUnsigned(GC_ENV_PREFIX "SHARED_BYTES", &kernel.shared_bytes) ||
      !ReadUnsigned(GC_ENV_PREFIX "SCRATCH_ARG_COUNT", &kernel.scratch_arg_count) ||
      kernel.scratch_arg_count > 2) {
    return ffi::Error::InvalidArgument("FlagGems MM artifact or launch metadata is missing or invalid");
  }

  const auto load_status = hipModuleLoad(&kernel.module, path);
  if (load_status != hipSuccess) return HipError("hipModuleLoad FlagGems MM", load_status);
  const auto lookup_status = hipModuleGetFunction(&kernel.function, kernel.module, symbol);
  if (lookup_status != hipSuccess) {
    (void)hipModuleUnload(kernel.module);
    return HipError("hipModuleGetFunction FlagGems MM", lookup_status);
  }
  kernels.emplace(device, kernel);
  *result = kernel;
  return ffi::Error::Success();
}

#if GC_BAND
#include "band_launch.inc"
#endif

ffi::Error LaunchFlagGemsMm(
    hipStream_t stream, ffi::BufferR3<ffi::DataType::F32> lhs,
    ffi::BufferR3<ffi::DataType::F32> rhs,
#if GC_FUSED_BIAS
    ffi::BufferR1<ffi::DataType::F32> bias,
#endif
    ffi::ResultBufferR3<ffi::DataType::F32> output
#if GC_BAND
    , ffi::ResultBufferR2<ffi::DataType::F32> workspace
#endif
    ) {
  if (std::getenv("ROCBLAS_MATH_MODE") != nullptr) {
    return ffi::Error::InvalidArgument("FlagGems MM requires global ROCBLAS_MATH_MODE unset");
  }
  const auto a = lhs.dimensions();
  const auto b = rhs.dimensions();
  const auto c = output->dimensions();
  if (a[0] != kBatch || a[1] != kRows || a[2] != GC_PHYSICAL_K ||
      b[0] != kBatch || b[1] != (GC_NT ? kCols : GC_PHYSICAL_K) || b[2] != (GC_NT ? kDepth : GC_PHYSICAL_N) ||
      c[0] != kBatch || c[1] != kRows || c[2] != kCols) {
    return ffi::Error::InvalidArgument("FlagGems MM requires the qualified full native shape");
  }

  Kernel kernel;
  auto error = GetKernel(&kernel);
  if (error.failure()) return error;
  auto* a_ptr = lhs.typed_data();
  auto* b_ptr = rhs.typed_data();
  auto* c_ptr = output->typed_data();
#if GC_FUSED_BIAS
  auto* bias_ptr = bias.typed_data();
  if (bias.dimensions()[0] != kCols || reinterpret_cast<uintptr_t>(bias_ptr) % GC_ALIGNMENT != 0)
    return ffi::Error::InvalidArgument("Bias shape or alignment mismatch");
#endif
  const auto addresses = reinterpret_cast<uintptr_t>(a_ptr) |
                         reinterpret_cast<uintptr_t>(b_ptr) | reinterpret_cast<uintptr_t>(c_ptr);
  if (addresses % GC_ALIGNMENT != 0)
    return ffi::Error::InvalidArgument("FFI buffers do not meet compiled alignment");
#if GC_BAND
  const auto dims=workspace->dimensions();
  if (dims[0]!=2*GC_BAND || dims[1]!=kDepth || reinterpret_cast<uintptr_t>(workspace->typed_data())%16)
    return ffi::Error::InvalidArgument("Invalid scratch for banded GEMM");
  return RunBands(stream,kernel,a_ptr,b_ptr,bias_ptr,c_ptr,workspace->typed_data());
#endif
  void* global_scratch = nullptr;
  void* profile_scratch = nullptr;
  // Artifact qualification must prove that any ABI scratch arguments have
  // zero size. Their ABI still requires passing null pointer values.
  void* arguments[] = {&a_ptr, &b_ptr, &c_ptr,
#if GC_FUSED_BIAS
                       &bias_ptr,
#endif
                       &global_scratch, &profile_scratch};
  // HIP consumes exactly the arguments declared in the loaded code object.
  const auto status = hipModuleLaunchKernel(kernel.function, kGridX, kBatch, 1,
                                            kThreads, 1, 1, kernel.shared_bytes,
                                            stream, arguments, nullptr);
  if (status != hipSuccess) return HipError("hipModuleLaunchKernel FlagGems MM", status);
  launches.fetch_add(1, std::memory_order_relaxed);
  return ffi::Error::Success();
}

}  // namespace

extern "C" std::uint64_t GcFlagGemsMmLaunchCount() {
  return launches.load(std::memory_order_relaxed);
}

#if GC_FUSED_BIAS
#define GC_BIAS_ARG .Arg<ffi::BufferR1<ffi::DataType::F32>>()
#else
#define GC_BIAS_ARG
#endif
#if GC_BAND
#define GC_WORKSPACE_RET .Ret<ffi::BufferR2<ffi::DataType::F32>>()
#else
#define GC_WORKSPACE_RET
#endif
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GcFlagGemsMmMatmul, LaunchFlagGemsMm,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<hipStream_t>>()
        .Arg<ffi::BufferR3<ffi::DataType::F32>>()
        .Arg<ffi::BufferR3<ffi::DataType::F32>>()
        GC_BIAS_ARG
        .Ret<ffi::BufferR3<ffi::DataType::F32>>() GC_WORKSPACE_RET);

#if GC_ROUND_BLOCK
#include "round_ffi.inc"
#endif
