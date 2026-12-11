"""Small CPU contracts; simulated backend, no FFI/GPU/full-model compilation.

Default tests do not claim a real JAX AD execution. --real-jax adds the same
analytic-gradient check using an installed CPU JAX0.6.0 + mock forward backend.
That auxiliary test maps rank3 batch-dot to 2D dots, only inside a JAX proxy:
the vendor CPU batch-dot failure remains a separate failed diagnostic and the
production qk_training_runtime.py is unchanged. No GPU/FFI validation is claimed.
"""
from __future__ import annotations
from collections import Counter
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p / 'source-manifest.json').is_file())
sys.path[:0]=[str(ROOT/'gencast/train'),str(ROOT/'gencast/infer')]
from qk_training_runtime import TrainingQKBackend, bind_training_qk, verify_training_trace

HERE=Path(__file__).resolve().parent
RUNTIME=ROOT/'gencast/infer/runtime'
USE_REAL=False
REAL_AD_EXECUTED=False
CPU_WORKAROUND_USED=False
CPU_MAPPED_DOT_TRACE_CALLS=0


def rne(x):
    bits=np.asarray(x,dtype=np.float32).view(np.uint32)
    rounded=bits+np.uint32(0xfff)+((bits>>np.uint32(13))&np.uint32(1))
    return (rounded&np.uint32(0xffffe000)).view(np.float32)


class CustomVJP:
    def __init__(self, fn):self.fn=fn
    def __call__(self,*a):return self.fn(*a)
    def defvjp(self,fwd,bwd):self.fwd,self.bwd=fwd,bwd


class Lax:
    Precision=SimpleNamespace(HIGHEST='HIGHEST')
    calls=[]
    @staticmethod
    def reduce_precision(x,*,exponent_bits,mantissa_bits):
        assert (exponent_bits,mantissa_bits)==(8,10)
        return rne(x)
    @staticmethod
    def dot_general(a,b,dims,*,precision,preferred_element_type):
        Lax.calls.append((dims,precision,preferred_element_type))
        assert precision=='HIGHEST' and preferred_element_type==np.float32
        if dims==(((2,),(2,)),((0,),(0,))):return np.matmul(a,b.swapaxes(1,2))
        if dims==(((1,),(1,)),((0,),(0,))):return np.matmul(a.swapaxes(1,2),b)
        raise AssertionError(dims)


FAKE=SimpleNamespace(__version__='0.6.0',config=SimpleNamespace(jax_default_matmul_precision='highest'),custom_vjp=CustomVJP,lax=Lax)
JNP=SimpleNamespace(float32=np.float32)


class CpuBatchDotProxy:
    """Test-only JAX facade; never monkeypatch JAX or production code.

    All operations are real JAX except a rank3 batch0 dot is expanded to
    lax.map of rank2 dots. This avoids the independently reproduced vendor
    CPU BMM defect while testing the actual customVJP/STE formulas under AD.
    """
    def __init__(self,jax):
        self._jax=jax;self.mapped_call_count=0
        self.lax=SimpleNamespace(Precision=jax.lax.Precision,
            reduce_precision=jax.lax.reduce_precision,dot_general=self.dot_general)
    def __getattr__(self,name):return getattr(self._jax,name)
    def dot_general(self,lhs,rhs,dimension_numbers,**kwargs):
        (lc,rc),(lb,rb)=dimension_numbers
        if lhs.ndim==rhs.ndim==3 and tuple(lb)==tuple(rb)==(0,):
            if not lc or not rc or any(i==0 for i in (*lc,*rc)):
                raise ValueError('Test proxy only supports nonbatch contracting axes')
            self.mapped_call_count+=1
            per_batch_dims=((tuple(i-1 for i in lc),tuple(i-1 for i in rc)),((),()))
            return self._jax.lax.map(
                lambda pair:self._jax.lax.dot_general(pair[0],pair[1],per_batch_dims,**kwargs),
                (lhs,rhs))
        return self._jax.lax.dot_general(lhs,rhs,dimension_numbers,**kwargs)


class MockInference:
    platform='bw';round_inputs=True
    def __init__(self,jax=None,jnp=None):self.calls=[];self.jax,self.jnp=jax,jnp
    def batched_matmul(self,a,b,*,round_inputs):
        assert round_inputs is True
        self.calls.append((a,b))
        if self.jax is not None:
            ar=self.jax.lax.reduce_precision(a,exponent_bits=8,mantissa_bits=10)
            br=self.jax.lax.reduce_precision(b,exponent_bits=8,mantissa_bits=10)
            return self.jax.lax.dot_general(ar,br,(((2,),(1,)),((0,),(0,))),
                precision=self.jax.lax.Precision.HIGHEST,preferred_element_type=self.jnp.float32)
        return np.matmul(rne(a),rne(b))
    def metadata(self):return dict(platform='bw',software_RNE=True,global_ROCBLAS_MATH_MODE=None)


class Contracts(unittest.TestCase):
    def setUp(self):
        self.mode=os.environ.pop('ROCBLAS_MATH_MODE',None)
        self.flags=os.environ.pop('XLA_FLAGS',None)
        self.inference=MockInference();self.backend=TrainingQKBackend(FAKE,JNP,self.inference)
        self.a=np.arange(24,dtype=np.float32).reshape(2,3,4)/np.float32(31)+np.float32(1.0004)
        self.b=np.arange(40,dtype=np.float32).reshape(2,4,5)/np.float32(29)+np.float32(.0053)
        self.g=np.arange(30,dtype=np.float32).reshape(2,3,5)/np.float32(17)+np.float32(.00013)
    def tearDown(self):
        os.environ.pop('ROCBLAS_MATH_MODE',None);os.environ.pop('XLA_FLAGS',None)
        if self.mode is not None:os.environ['ROCBLAS_MATH_MODE']=self.mode
        if self.flags is not None:os.environ['XLA_FLAGS']=self.flags

    def test_forward_reuses_identical_operands_and_values(self):
        out=self.backend.batched_matmul(self.a,self.b)
        self.assertIs(self.inference.calls[0][0],self.a);self.assertIs(self.inference.calls[0][1],self.b)
        np.testing.assert_array_equal(out,np.matmul(rne(self.a),rne(self.b)))

    def test_reverse_uses_rounded_residuals_and_unrounded_cotangent(self):
        out,res=self.backend._product.fwd(self.a,self.b)
        da,db=self.backend._product.bwd(res,self.g)
        np.testing.assert_array_equal(res[0],rne(self.a));np.testing.assert_array_equal(res[1],rne(self.b))
        np.testing.assert_array_equal(da,np.matmul(self.g,rne(self.b).swapaxes(1,2)))
        np.testing.assert_array_equal(db,np.matmul(rne(self.a).swapaxes(1,2),self.g))
        self.assertGreater(float(np.linalg.norm(da)),0)
        self.assertFalse(np.array_equal(da,np.matmul(rne(self.g),rne(self.b).swapaxes(1,2))))
        self.assertEqual(da.dtype,np.float32);self.assertEqual(db.dtype,np.float32)

    def test_global_mode_even_zero_rejected(self):
        for value in ['0','1']:
            os.environ['ROCBLAS_MATH_MODE']=value
            with self.assertRaisesRegex(RuntimeError,'genuinely unset'):self.backend.batched_matmul(self.a,self.b)
        os.environ.pop('ROCBLAS_MATH_MODE')

    def test_determinism_flag_rejected(self):
        os.environ['XLA_FLAGS']='--xla_gpu_exclude_nondeterministic_ops=false'
        with self.assertRaisesRegex(RuntimeError,'deterministic'):self.backend.batched_matmul(self.a,self.b)

    def test_linear_fast_and_unrounded_forward_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'No Linear'):self.backend.matmul(self.a,self.b)
        with self.assertRaisesRegex(RuntimeError,'bilateral'):self.backend.batched_matmul(self.a,self.b,round_inputs=False)

    def test_dtype_rejected_before_backend(self):
        with self.assertRaises(TypeError):self.backend.batched_matmul(self.a.astype(np.float16),self.b)
        self.assertEqual(self.inference.calls,[])

    def test_uses_frozen_selector_preserves_linear_av_originals(self):
        sys.path.insert(0,str(RUNTIME))
        import aligned_selector as selector
        spec=importlib.util.spec_from_file_location('_inference_runtime_audit',ROOT/'audits/runtime_contract.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        sparse_factory=module.sparse_factory
        seen=[];av=[]
        def dot(a,b,**kw):seen.append((a,b,kw));return np.dot(a,b,**kw)
        def einsum(eq,*ops,**kw):av.append((eq,ops,kw));return np.einsum(eq,*ops,**kw)
        jnp=SimpleNamespace(float32=np.float32,transpose=np.transpose,pad=np.pad,dot=dot,einsum=einsum)
        sparse=sparse_factory(jnp);q=np.full((1,2,3,2,4),np.float32(1.0004));k=q.copy();v=q.copy()
        a=self.a[0];b=self.b[0];name=selector.load_group('QK')['qk_blocks'][0]
        originals=(sparse.hk.Linear.__call__,sparse.Block.__call__,jnp.einsum,jnp.dot)
        with bind_training_qk(sparse,selector,self.backend,validate_pinned_shapes=False,require_all_blocks=False) as report:
            sparse.hk.Linear('some/non_qk_linear',b)(a)
            sparse.Block(name)(q,k,v)
        self.assertTrue(report.coverage_passed)
        self.assertIs(seen[0][0],a);self.assertIs(seen[0][1],b)
        self.assertEqual(len(av),3)
        for equation,operands,kwargs in av:
            self.assertEqual(equation,'bnhqk,bnkhd->bnqhd');self.assertIs(operands[1],v);self.assertEqual(kwargs,{})
        self.assertEqual(report.fast_linear_calls,Counter())
        self.assertEqual(originals,(sparse.hk.Linear.__call__,sparse.Block.__call__,jnp.einsum,jnp.dot))

    def test_training_coverage_does_not_require_inference96(self):
        names=[f'b{i}' for i in range(16)]
        report=SimpleNamespace(group='QK',qk_calls=Counter({n:3 for n in names}),raw_av_calls=Counter({n:3 for n in names}),linear_calls=Counter(),fast_linear_calls=Counter(),k4_raw_calls=Counter(),coverage_passed=False)
        config=dict(qk_blocks=names,selected_linears={},k4_modules={})
        self.assertEqual(verify_training_trace(report,config)['covered_blocks'],16)
        report.raw_av_calls[names[0]]=2
        with self.assertRaisesRegex(RuntimeError,'tri-band'):verify_training_trace(report,config)

    def test_real_jax_reverse_mode_with_mock_backend(self):
        global REAL_AD_EXECUTED,CPU_WORKAROUND_USED,CPU_MAPPED_DOT_TRACE_CALLS
        if not USE_REAL:
            self.skipTest('Pass --real-jax on a CPU JAX0.6.0 environment')
        import jax
        import jax.numpy as jnp
        jax.config.update('jax_default_matmul_precision','highest')
        self.assertEqual(jax.__version__,'0.6.0')
        self.assertTrue(all(d.platform=='cpu' for d in jax.devices()))
        proxy=CpuBatchDotProxy(jax)
        backend=TrainingQKBackend(proxy,jnp,MockInference(proxy,jnp))
        a,b,g=map(jnp.asarray,(self.a,self.b,self.g))
        forward=np.asarray(jax.jit(backend.batched_matmul)(a,b))
        np.testing.assert_allclose(forward,np.matmul(rne(self.a),rne(self.b)),rtol=1e-6,atol=1e-6)
        loss=lambda aa,bb:jnp.sum(backend.batched_matmul(aa,bb)*g)
        da,db=jax.jit(jax.grad(loss,argnums=(0,1)))(a,b)
        # Host conversion synchronizes the actual CPU AD execution before
        # recording it. A requested flag or a skipped test is not evidence.
        da,db=np.asarray(da),np.asarray(db)
        REAL_AD_EXECUTED=True
        CPU_WORKAROUND_USED=True
        CPU_MAPPED_DOT_TRACE_CALLS=proxy.mapped_call_count
        self.assertGreaterEqual(CPU_MAPPED_DOT_TRACE_CALLS,3)
        np.testing.assert_allclose(da,np.matmul(self.g,rne(self.b).swapaxes(1,2)),rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(db,np.matmul(rne(self.a).swapaxes(1,2),self.g),rtol=1e-6,atol=1e-6)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runtime-root',type=Path,default=RUNTIME);p.add_argument('--real-jax',action='store_true');args=p.parse_args()
    RUNTIME=args.runtime_root;USE_REAL=args.real_jax
    if USE_REAL:
        os.environ['JAX_PLATFORMS']='cpu'
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,skipped=len(result.skipped),failures=len(result.failures),errors=len(result.errors),real_JAX_AD_requested=USE_REAL,real_JAX_AD_executed=REAL_AD_EXECUTED,
        cpu_workaround_test_only=CPU_WORKAROUND_USED,cpu_workaround='lax.map of native rank2 dot; production runtime unchanged' if CPU_WORKAROUND_USED else None,
        cpu_mapped_dot_source_trace_calls=CPU_MAPPED_DOT_TRACE_CALLS,
        native_cpu_AD_passed=False,native_cpu_diagnostic_status='VENDOR_CPU_BATCH_DOT_BUG',
        native_cpu_failure_evidence='runs/qk-train-060-a3/cpu-runtime-tests.log; diagnose_cpu_dot_layout.py',
        validation_scope='selector/STE formulas using mocked forward; native CPU BMM and real GPU FFI not validated',
        GPU_executed=False,real_private_FFI_executed=False,whole_model_JIT=False)
    (ROOT/'outputs/audits/train-runtime-cpu.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report));raise SystemExit(0 if result.wasSuccessful() else 1)
