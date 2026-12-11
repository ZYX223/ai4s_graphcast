"""Meaningful selector/layout tests without JAX imports, GPU or model JIT."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

import aligned_selector as selected
import aligned_backend as backends

HERE = Path(__file__).resolve().parent


class Shape:
    def __init__(self, shape, dtype=np.float32): self.shape,self.dtype=tuple(shape),dtype
    @property
    def ndim(self): return len(self.shape)
    def reshape(self, shape):
        assert math.prod(self.shape)==math.prod(shape)
        return Shape(shape,self.dtype)


class ShapeJnp:
    float32=np.float32
    @staticmethod
    def dot(a,b,**kwargs): return Shape(a.shape[:-1]+(b.shape[-1],))
    @staticmethod
    def transpose(a,axes): return Shape(tuple(a.shape[i] for i in axes))
    @staticmethod
    def pad(a,pads): return Shape(tuple(n+x+y for n,(x,y) in zip(a.shape,pads)))
    @staticmethod
    def einsum(eq,a,b,**kwargs):
        l,r=eq.split('->')[0].split(',');out=eq.split('->')[1]
        dims=dict(zip(l,a.shape));dims.update(zip(r,b.shape))
        return Shape(tuple(dims[c] for c in out))


class Backend:
    def __init__(self,jnp=ShapeJnp,platform='bw'):
        self.jnp,self.platform,self.calls=jnp,platform,[]
        self.round_inputs=platform=='bw'
    def metadata(self): return dict(platform=self.platform,software_RNE=self.round_inputs)
    def batched_matmul(self,a,b,*,round_inputs):
        assert round_inputs==self.round_inputs
        self.calls.append((a.shape,b.shape,round_inputs))
        if isinstance(a,Shape): return Shape((a.shape[0],a.shape[1],b.shape[-1]))
        return np.matmul(a,b)


def sparse_factory(jnp):
    class Linear:
        def __init__(self,name,w):self.module_name,self.w=name,w
        def __call__(self,inputs):return jnp.dot(inputs,self.w)
    class Block:
        def __init__(self,name):self.module_name=name
        def __call__(self,q,k,v=None):
            qk=[jnp.einsum('bnqhd,bnkhd->bnhqk',q,k) for _ in range(3)]
            if v is not None:
                for a in qk:jnp.einsum('bnhqk,bnkhd->bnqhd',a,v)
            return qk
    return SimpleNamespace(jnp=jnp,hk=SimpleNamespace(Linear=Linear),Block=Block,
                           jax=SimpleNamespace(lax=SimpleNamespace(dot_general=lambda:None)))


class RuntimeContracts(unittest.TestCase):
    def setUp(self): self.mode=os.environ.pop('ROCBLAS_MATH_MODE',None)
    def tearDown(self):
        if self.mode is not None:os.environ['ROCBLAS_MATH_MODE']=self.mode

    def test_groups_are_exact_subsets_without_av_or_final(self):
        a,b=selected.load_group('G1'),selected.load_group('G2')
        self.assertEqual(set(a['category_ids']),{'QK','M2G','G2M','FFN'})
        self.assertEqual(set(b['category_ids']),{'QK','M2G','G2M','FFN','QKV','DEC_HIDDEN','ATTN_OUT'})
        self.assertEqual(len(a['selected_linears']),50);self.assertEqual(len(b['selected_linears']),115)
        self.assertLess(set(a['selected_linears']),set(b['selected_linears']))
        self.assertEqual(len(selected.call_specs('G1',k4_policy='pad32')),16)
        self.assertEqual(len(selected.call_specs('G2',k4_policy='pad32')),19)
        self.assertEqual(Counter(x['category_id'] for x in b['selected_linears'].values()),
                         Counter(G2M=12,M2G=6,FFN=32,QKV=48,DEC_HIDDEN=1,ATTN_OUT=16))
        self.assertNotIn('AV',[x['category_id'] for x in b['cases']])
        self.assertFalse(any(n.endswith('/decoder_nodes_grid_nodes_mlp/~/linear_1') for n in b['selected_linears']))

    def test_all_real_shapes_no_allocation_full_coverage_both_groups(self):
        for group in ['G1','G2']:
            for policy in selected.K4_POLICIES:
                sparse=sparse_factory(ShapeJnp);backend=Backend()
                old=(sparse.hk.Linear.__call__,sparse.Block.__call__,ShapeJnp.einsum,ShapeJnp.dot)
                config=selected.load_group(group)
                with selected.bind_aligned(sparse,group=group,backend=backend,k4_policy=policy) as report:
                    for name,t in config['selected_linears'].items():
                        out=sparse.hk.Linear(name,Shape(t['weight_shape']))(Shape(t['input_shape']))
                        self.assertEqual(out.shape,tuple(t['output_shape']))
                    for name in config['qk_blocks']:
                        a=Shape(config['qk_operand_shape']);sparse.Block(name)(a,a,a)
                self.assertTrue(report.coverage_passed)
                self.assertEqual(len(report.fast_linear_calls),len(config['selected_linears'])-(2 if policy=='raw-shared' else 0))
                self.assertEqual(sum(report.qk_calls.values()),48)
                self.assertEqual(sum(report.raw_av_calls.values()),48)
                self.assertEqual(old,(sparse.hk.Linear.__call__,sparse.Block.__call__,ShapeJnp.einsum,ShapeJnp.dot))
                if policy!='raw-shared':
                    pad=int(policy[3:]);self.assertEqual(sum(1 for a,b,r in backend.calls if a[2]==pad and b[1]==pad and b[2]==512),2)

    def test_numpy_qk_layout_matches_original_equation(self):
        rng=np.random.default_rng(30)
        q=rng.normal(size=(1,2,3,4,8)).astype(np.float32);k=rng.normal(size=(1,2,5,4,8)).astype(np.float32)
        jnp=SimpleNamespace(float32=np.float32,transpose=np.transpose,pad=np.pad,dot=np.dot,einsum=np.einsum)
        sparse=sparse_factory(jnp);backend=Backend(jnp)
        with selected.bind_aligned(sparse,group='G1',backend=backend,k4_policy='pad32',
                require_all_targets_seen=False,validate_pinned_shapes=False):
            values=sparse.Block('mesh_transformer/~/transformer/block_00')(q,k)
        expected=np.einsum('bnqhd,bnkhd->bnhqk',q,k)
        for value in values:np.testing.assert_allclose(value,expected,rtol=2e-6,atol=2e-6)

    def test_padding_is_same_mathematics_and_identical_between_platforms(self):
        a=np.arange(12,dtype=np.float32).reshape(3,1,4);b=np.arange(20,dtype=np.float32).reshape(4,5)
        for policy in ('pad32','pad128'):
            case=dict(kind='linear',lhs_shape=list(a.shape),rhs_shape=list(b.shape),output_shape=[3,1,5],
                      B=1,M=3,N=5,K=4,requested_fast=True,effective_K=int(policy[3:]),padding_only_K=int(policy[3:])-4)
            results=[]
            for platform in ('h100','bw'):
                backend=Backend(np,platform)
                results.append(selected.execute_call(case,a,b,backend=backend,jnp=np))
                self.assertEqual(backend.calls[0][:2],((1,3,int(policy[3:])),(1,int(policy[3:]),5)))
            np.testing.assert_array_equal(results[0],np.dot(a,b));np.testing.assert_array_equal(results[0],results[1])

    def test_unselected_original_objects_and_values_are_preserved(self):
        seen=[]
        def rawdot(a,b):seen.append((a,b));return np.dot(a,b)
        jnp=SimpleNamespace(float32=np.float32,transpose=np.transpose,pad=np.pad,dot=rawdot,einsum=np.einsum)
        sparse=sparse_factory(jnp);backend=Backend(jnp)
        a=np.array([[1.0000001,2]],np.float32);b=np.ones((2,3),np.float32)
        with selected.bind_aligned(sparse,group='G1',backend=backend,k4_policy='raw-shared',
                require_all_targets_seen=False,validate_pinned_shapes=False):
            out=sparse.hk.Linear('unselected/noise_or_norm',b)(a)
        self.assertIs(seen[0][0],a);self.assertIs(seen[0][1],b)
        np.testing.assert_array_equal(out,np.dot(a,b));self.assertEqual(backend.calls,[])

    def test_restore_after_error_and_no_nested_binding(self):
        sparse=sparse_factory(ShapeJnp);old=sparse.hk.Linear.__call__
        with self.assertRaises(ValueError):
            with selected.bind_aligned(sparse,group='G1',backend=Backend(),k4_policy='pad32',require_all_targets_seen=False):
                with self.assertRaises(RuntimeError):
                    with selected.bind_aligned(sparse,group='G1',backend=Backend(),k4_policy='pad32'):pass
                raise ValueError('intentional')
        self.assertIs(sparse.hk.Linear.__call__,old)

    def test_h100_explicit_one_product_algorithm_and_no_software_rounding(self):
        calls=[];high_precision=object()
        def dot(a,b,dims,**kwargs):calls.append((dims,kwargs));return np.matmul(a,b)
        jax=SimpleNamespace(config=SimpleNamespace(jax_default_matmul_precision='highest'),
            lax=SimpleNamespace(Precision=SimpleNamespace(HIGH=high_precision),dot_general=dot))
        old=os.environ.pop('NVIDIA_TF32_OVERRIDE',None)
        try:
            backend=backends.H100Backend(jax,np);a=np.ones((2,3,4),np.float32);b=np.ones((2,4,5),np.float32)
            backend.batched_matmul(a,b)
            self.assertEqual(calls,[((((2,),(1,)),((0,),(0,))),{'precision':high_precision})])
            self.assertEqual(jax.config.jax_default_matmul_precision,'highest')
            with self.assertRaises(RuntimeError):backend.batched_matmul(a,b,round_inputs=True)
        finally:
            if old is not None:os.environ['NVIDIA_TF32_OVERRIDE']=old

    def test_bw_unchanged_wrapper_and_reject_unpadded_k4(self):
        path=HERE/'vendor/selective_xf32_ffi.py'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),backends.BW_WRAPPER_SHA256)
        backend=backends.BWBackend.__new__(backends.BWBackend);backend.jnp=np
        backend.backend=SimpleNamespace(_call=lambda a,b,B,**kw:np.matmul(a,b))
        a=np.ones((1,2,4),np.float32);b=np.ones((1,4,5),np.float32)
        with self.assertRaises(RuntimeError):backend.batched_matmul(a,b)
        with self.assertRaises(RuntimeError):backend.batched_matmul(np.ones((1,2,32),np.float32),np.ones((1,32,5),np.float32),round_inputs=False)

    def test_no_default_or_unknown_k4_policy(self):
        with self.assertRaises(TypeError):selected.call_specs('G1')
        with self.assertRaises(ValueError):selected.call_specs('G1',k4_policy='silent-fallback')


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(RuntimeContracts)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(schema='gencast.selective_aligned.runtime_cpu_tests.v1',passed=result.wasSuccessful(),
                tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                GPU_executed=False,JAX_imported=False,whole_model_JIT=False)
    (HERE/'cpu-contract-results.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
