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
#include "r8_grid.h"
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

  const auto prefix = "GENCAST_RECT_QK_" + std::to_string(cols) + "_";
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

ffi::Error FlagtreeQkMatmul(
    hipStream_t stream, ffi::BufferR3<ffi::DataType::F32> lhs,
    ffi::BufferR3<ffi::DataType::F32> rhs,
    ffi::ResultBufferR3<ffi::DataType::F32> output) {
  if (std::getenv("ROCBLAS_MATH_MODE") != nullptr) {
    return ffi::Error::InvalidArgument("FlagTree QK requires global ROCBLAS_MATH_MODE unset");
  }
  const auto a = lhs.dimensions();
  const auto b = rhs.dimensions();
  const auto c = output->dimensions();
  const auto cols = b[2];
  const auto batch = BatchForColumns(cols);
  if (batch == 0 || a[0] != batch || a[1] != kRows || a[2] != kDepth ||
      b[0] != batch || b[1] != kDepth ||
      c[0] != batch || c[1] != kRows || c[2] != cols) {
    return ffi::Error::InvalidArgument("Unqualified rectangular FlagTree QK shape");
  }
  const auto ncol = static_cast<unsigned>(cols);
  const auto grid = R8GridX(ncol);
  Kernel kernel;
  auto error = GetKernel(ncol, &kernel);
  if (error.failure()) return error;
  auto* a_ptr = lhs.typed_data();
  auto* b_ptr = rhs.typed_data();
  auto* c_ptr = output->typed_data();
  if ((reinterpret_cast<std::uintptr_t>(a_ptr) | reinterpret_cast<std::uintptr_t>(b_ptr) |
       reinterpret_cast<std::uintptr_t>(c_ptr)) & 15) {
    return ffi::Error::InvalidArgument("R8 pointer alignment must be 16 bytes");
  }
  void* global_scratch = nullptr;
  void* profile_scratch = nullptr;
  // Artifact qualification must prove that any ABI scratch arguments have
  // zero size. Their ABI still requires passing null pointer values.
  void* arguments[] = {&a_ptr, &b_ptr, &c_ptr, &global_scratch, &profile_scratch};
  // HIP consumes exactly the arguments declared in the loaded code object.
  const auto status = hipModuleLaunchKernel(kernel.function, grid, batch, 1,
                                            kThreads, 1, 1, kernel.shared_bytes,
                                            stream, arguments, nullptr);
  if (status != hipSuccess) return HipError("hipModuleLaunchKernel FlagTree QK", status);
  launches.fetch_add(1, std::memory_order_relaxed);
  return ffi::Error::Success();
}

}  // namespace

extern "C" std::uint64_t GencastRectangularQkLaunchCount() {
  return launches.load(std::memory_order_relaxed);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GencastRectangularQkMatmul, FlagtreeQkMatmul,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<hipStream_t>>()
        .Arg<ffi::BufferR3<ffi::DataType::F32>>()
        .Arg<ffi::BufferR3<ffi::DataType::F32>>()
        .Ret<ffi::BufferR3<ffi::DataType::F32>>());
