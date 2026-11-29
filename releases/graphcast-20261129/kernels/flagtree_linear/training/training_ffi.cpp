#include <hip/hip_runtime.h>
#include "xla/ffi/api/ffi.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace ffi=xla::ffi;
struct Plan {
  std::array<int64_t,6> dims;
  std::string path, symbol;
  unsigned gx, gy, threads, shared;
  bool reduction;
  hipModule_t module=nullptr;
  hipFunction_t function=nullptr;
  std::atomic<uint64_t> calls{0};
};
static std::mutex mutex;
static std::map<int64_t,std::unique_ptr<Plan>> plans;

extern "C" int AddPlan(int64_t id,const char* path,const char* name,const int64_t* dims,
                       unsigned gx,unsigned gy,unsigned threads,unsigned shared,bool reduction) {
  std::lock_guard<std::mutex> lock(mutex);
  if(plans.count(id)) return 1;
  auto p=std::make_unique<Plan>();
  std::copy_n(dims,6,p->dims.begin());
  p->path=path; p->symbol=name; p->gx=gx; p->gy=gy; p->threads=threads;
  p->shared=shared; p->reduction=reduction;
  plans.emplace(id,std::move(p)); return 0;
}
extern "C" uint64_t LaunchCount(int64_t id) {
  std::lock_guard<std::mutex> lock(mutex);
  return plans.at(id)->calls.load();
}
using F32=ffi::BufferR2<ffi::DataType::F32>;
using Output=ffi::ResultBufferR2<ffi::DataType::F32>;
static ffi::Error launch(hipStream_t stream,F32 a,F32 b,Output c,int64_t id) {
  Plan* p;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it=plans.find(id);
    if(it==plans.end()) return ffi::Error::InvalidArgument("Unknown training GEMM plan");
    p=it->second.get();
    if(!p->function) {
      auto ret=hipModuleLoad(&p->module,p->path.c_str());
      if(ret!=hipSuccess) return ffi::Error::Internal(hipGetErrorString(ret));
      ret=hipModuleGetFunction(&p->function,p->module,p->symbol.c_str());
      if(ret!=hipSuccess) return ffi::Error::Internal(hipGetErrorString(ret));
    }
  }
  std::array<int64_t,6> dims={a.dimensions()[0],a.dimensions()[1],b.dimensions()[0],b.dimensions()[1],c->dimensions()[0],c->dimensions()[1]};
  if(dims!=p->dims) return ffi::Error::InvalidArgument("Training kernel shape mismatch");
  auto x=a.typed_data(),w=b.typed_data(),y=c->typed_data();
  if((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(w)|reinterpret_cast<uintptr_t>(y))%16)
    return ffi::Error::InvalidArgument("Training kernel buffer alignment");
  void* scratch=nullptr;
  void* mm_args[]={&x,&w,&y,&scratch,&scratch};
  void* sum_args[]={&x,&y,&scratch,&scratch};
  auto ret=hipModuleLaunchKernel(p->function,p->gx,p->gy,1,p->threads,1,1,p->shared,stream,p->reduction?sum_args:mm_args,nullptr);
  if(ret!=hipSuccess) return ffi::Error::Internal(hipGetErrorString(ret));
  ++p->calls;return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(TrainProduct,launch,
 ffi::Ffi::Bind().Ctx<ffi::PlatformStream<hipStream_t>>().Arg<F32>().Arg<F32>().Ret<F32>().Attr<int64_t>("plan_id"));
