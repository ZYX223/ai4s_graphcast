"""Real same-card precision and QK-gradient tests, without model compilation."""
import argparse,json,os,sys
from pathlib import Path
sys.path[:0]=['/aligned/gencast/infer','/aligned/gencast/train']
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 if 'ROCBLAS_MATH_MODE' in os.environ or os.environ.get('XLA_FLAGS'):raise RuntimeError('Wrong global precision')
 import jax,jax.numpy as jnp,jaxlib,numpy as np
 from runtime.aligned_backend import BWBackend
 from qk_training_runtime import TrainingQKBackend
 if (jax.__version__,jaxlib.__version__)!=('0.6.0','0.6.0') or len(jax.devices())!=1:raise RuntimeError('Version/device mismatch')
 fast=BWBackend(jax,jnp,'/aligned/native/libgencast_selective_xf32_ffi.so');train=TrainingQKBackend(jax,jnp,fast)
 checks={};witness=[]
 # Original-input low bits must survive ordinary highest FP32.
 native=jax.jit(lambda a,b:jax.lax.dot_general(a,b,(((1,),(0,)),((),())),precision=jax.lax.Precision.HIGHEST))
 # Construct numeric witnesses on CPU, exactly as the successful frozen QK
 # qualification does. JAX .at scatter is unrelated to GEMM qualification and
 # triggers a vendor tile/launch-bounds compiler defect for the full QK shape.
 ah=np.zeros((512,512),np.float32);bh=np.zeros((512,512),np.float32)
 ah[:,0]=np.float32(1+3*2**-12);bh[0,:]=np.float32(1.)
 a=jax.device_put(ah);b=jax.device_put(bh)
 v=native(a,b);v.block_until_ready();checks['unselected_raw_FP32_lowbits']=bool(jnp.all(v==np.float32(1+3*2**-12)))
 # Exact native inference QK batch/M/N/K, both inputs and first/last K slots.
 for side in ['lhs','rhs']:
  for k in [0,127]:
   ah=np.zeros((16,10273,128),np.float32);bh=np.zeros((16,128,10273),np.float32)
   ah[:,:,k]=np.float32(1+3*2**-12 if side=='lhs' else 1.)
   bh[:,k,:]=np.float32(1+3*2**-12 if side=='rhs' else 1.)
   a=jax.device_put(ah);b=jax.device_put(bh)
   x=jax.jit(lambda x,y:fast.backend._call(x,y,x.shape[0],round_inputs=False))(a,b);x.block_until_ready()
   raw=(float(jnp.min(x)),float(jnp.max(x)));del x
   x=jax.jit(lambda x,y:train.batched_matmul(x,y))(a,b);x.block_until_ready();rne=(float(jnp.min(x)),float(jnp.max(x)));del x
   item=dict(side=side,k=k,raw_minmax=raw,rne_minmax=rne,passed=raw==(1.,1.) and rne==(1+2**-10,1+2**-10));witness.append(item)
   print(json.dumps(item),flush=True)
 checks['full_native_QK_bilateral_head_tail']=all(x['passed'] for x in witness)
 rng=np.random.default_rng(42);aa=rng.normal(size=(2,7,128)).astype('float32');bb=rng.normal(size=(2,128,9)).astype('float32');gg=rng.normal(size=(2,7,9)).astype('float32')
 fun=jax.jit(jax.value_and_grad(lambda a,b:jnp.sum(train.batched_matmul(a,b)*gg),argnums=(0,1)))
 value,(da,db)=fun(aa,bb);value.block_until_ready();ar=np.asarray(jax.lax.reduce_precision(jnp.asarray(aa),8,10)).astype('float64');br=np.asarray(jax.lax.reduce_precision(jnp.asarray(bb),8,10)).astype('float64')
 ea=np.matmul(gg.astype('float64'),br.swapaxes(-1,-2));eb=np.matmul(ar.swapaxes(-1,-2),gg.astype('float64'))
 erra=np.linalg.norm(np.asarray(da)-ea)/np.linalg.norm(ea);errb=np.linalg.norm(np.asarray(db)-eb)/np.linalg.norm(eb)
 checks['finite_nonzero_QK_gradients']=bool(np.isfinite(np.asarray(da)).all() and np.isfinite(np.asarray(db)).all() and np.linalg.norm(np.asarray(da))>0 and np.linalg.norm(np.asarray(db))>0)
 checks['analytic_STE_FP32_backward']=bool(erra<2e-6 and errb<2e-6)
 report=dict(passed=all(checks.values()),GPU_executed=True,device_count=1,jax=jax.__version__,jaxlib=jaxlib.__version__,ROCBLAS_MATH_MODE=os.environ.get('ROCBLAS_MATH_MODE'),XLA_FLAGS=os.environ.get('XLA_FLAGS'),checks=checks,witnesses=witness,gradient_relative_l2=[float(erra),float(errb)],policy=train.metadata(),witness_construction='host numpy float32 indexed fill -> jax.device_put; no JAX scatter fixture')
 args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
 if not report['passed']:raise RuntimeError('Same-card precision/gradient gate failed')
if __name__=='__main__':main()
