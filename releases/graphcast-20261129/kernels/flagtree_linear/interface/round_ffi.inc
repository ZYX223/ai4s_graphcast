// The XLA result is the full rounded activation consumed by the following GEMM.
// This experiment exposes one card to JAX and calls setup once per loaded library.
namespace {
hipFunction_t round_function = nullptr;
hipModule_t round_module = nullptr;
std::atomic<uint64_t> round_launches{0};
ffi::Error RoundInput(hipStream_t stream, ffi::BufferR3<ffi::DataType::F32> src,
                      ffi::ResultBufferR3<ffi::DataType::F32> dest) {
  const auto dims = src.dimensions();
  const auto out = dest->dimensions();
  if (!round_function || dims[0] != 1 || dims[1] != kRows || dims[2] != kDepth ||
      out[0] != 1 || out[1] != kRows || out[2] != kDepth)
    return ffi::Error::InvalidArgument("Unexpected activation shape for RNE");
  auto* x = src.typed_data();
  auto* y = dest->typed_data();
  void* scratch = nullptr;
  void* profile = nullptr;
  void* args[] = {&x, &y, &scratch, &profile};
  constexpr uint64_t elements = uint64_t(kRows) * kDepth;
  constexpr unsigned grid = (elements + GC_ROUND_BLOCK - 1) / GC_ROUND_BLOCK;
  auto status = hipModuleLaunchKernel(round_function, grid, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
  if (status != hipSuccess) return HipError("round_input_kernel", status);
  ++round_launches;
  return ffi::Error::Success();
}
}
extern "C" int GcLoadRound(const char* path) {
  if (round_module) return -1;
  auto status = hipModuleLoad(&round_module, path);
  if (status == hipSuccess) status = hipModuleGetFunction(&round_function, round_module, "round_input_kernel");
  return static_cast<int>(status);
}
extern "C" uint64_t GcRoundCount() { return round_launches.load(); }
XLA_FFI_DEFINE_HANDLER_SYMBOL(GcRound, RoundInput, ffi::Ffi::Bind()
  .Ctx<ffi::PlatformStream<hipStream_t>>().Arg<ffi::BufferR3<ffi::DataType::F32>>()
  .Ret<ffi::BufferR3<ffi::DataType::F32>>());
