// Typed JAX FFI for the four qualified GenCast rectangular QK buckets.
// XLA FFI launcher for the separately compiled FlagTree QK code object.
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <hip/hip_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace {

constexpr unsigned kRows = 512;
constexpr unsigned kDepth = 128;
constexpr unsigned kTileRows = 128;
constexpr unsigned kTileCols = 128;
constexpr unsigned kThreads = 4 * 64;
unsigned BatchForColumns(std::int64_t cols) {
  switch (cols) {
    case 4096: return 4;
    case 7168: return 120;
    case 7680: return 192;
    case 8192: return 8;
    default: return 0;
  }
}

struct Kernel {
  hipModule_t module = nullptr;
  hipFunction_t function = nullptr;
  unsigned shared_bytes = 0;
  unsigned scratch_arg_count = 0;
};

// Keep each module loaded for the lifetime of its launching process. Queued
// kernels can still be using it after the typed FFI handler returns.
std::mutex kernel_mutex;
std::map<std::pair<int, unsigned>, Kernel> kernels;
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

ffi::Error GetKernel(unsigned cols, Kernel* result) {
  int device = -1;
  const auto device_status = hipGetDevice(&device);
  if (device_status != hipSuccess) return HipError("hipGetDevice", device_status);

  std::lock_guard<std::mutex> lock(kernel_mutex);
  const auto key = std::make_pair(device, cols);
  const auto existing = kernels.find(key);
  if (existing != kernels.end()) {
    *result = existing->second;
    return ffi::Error::Success();
  }

  const auto prefix = "NP104_SOFTMAX_RNE_" + std::to_string(cols) + "_";
  const char* path = std::getenv((prefix + "HSACO").c_str());
  const char* symbol = std::getenv((prefix + "KERNEL").c_str());
  Kernel kernel;
  if (path == nullptr || path[0] != '/' || symbol == nullptr || *symbol == '\0' ||
      !ReadUnsigned((prefix + "SHARED_BYTES").c_str(), &kernel.shared_bytes) ||
      !ReadUnsigned((prefix + "SCRATCH_ARG_COUNT").c_str(), &kernel.scratch_arg_count) ||
      kernel.scratch_arg_count > 2) {
    return ffi::Error::InvalidArgument("FlagTree QK artifact or launch metadata is missing or invalid");
  }

  const auto load_status = hipModuleLoad(&kernel.module, path);
  if (load_status != hipSuccess) return HipError("hipModuleLoad FlagTree QK", load_status);
  const auto lookup_status = hipModuleGetFunction(&kernel.function, kernel.module, symbol);
  if (lookup_status != hipSuccess) {
    (void)hipModuleUnload(kernel.module);
    return HipError("hipModuleGetFunction FlagTree QK", lookup_status);
  }
  kernels.emplace(key, kernel);
  *result = kernel;
  return ffi::Error::Success();
}

ffi::Error Softmax(hipStream_t stream, ffi::BufferR4<ffi::DataType::F32> input,
                   ffi::BufferR3<ffi::DataType::PRED> mask, ffi::ResultBufferR4<ffi::DataType::F32> output) {
  const auto d = input.dimensions();
  const auto m = mask.dimensions();
  const auto o = output->dimensions();
  if (d[1] != 4 || d[2] != 512 || BatchForColumns(d[3]) == 0 ||
      d[0]*d[1] != BatchForColumns(d[3]) || m[0] != d[0] || m[1] != d[2] || m[2] != d[3] ||
      o[0] != d[0] || o[1] != d[1] || o[2] != d[2] || o[3] != d[3])
    return ffi::Error::InvalidArgument("Unexpected rectangular softmax shape");
  Kernel kernel;
  auto error = GetKernel(d[3], &kernel);
  if (error.failure()) return error;
  auto* in = input.typed_data();
  auto* keep = mask.typed_data();
  auto* out = output->typed_data();
  void* global_scratch = nullptr;
  void* profile_scratch = nullptr;
  void* args[] = {&in, &keep, &out, &global_scratch, &profile_scratch};
  const auto status = hipModuleLaunchKernel(kernel.function, d[0]*d[1]*d[2], 1, 1,
                                           kThreads, 1, 1, kernel.shared_bytes, stream, args, nullptr);
  if (status != hipSuccess) return HipError("FlagTree masked softmax", status);
  return ffi::Error::Success();
}
}  // namespace
XLA_FFI_DEFINE_HANDLER_SYMBOL(GencastMaskedSoftmaxRne, Softmax, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<hipStream_t>>().Arg<ffi::BufferR4<ffi::DataType::F32>>()
    .Arg<ffi::BufferR3<ffi::DataType::PRED>>().Ret<ffi::BufferR4<ffi::DataType::F32>>());
