"""Static FLOPs audit of the *actual training traces*, without a JAX dependency.

The primary numerator is independently traced forward + reverse mode with
activation checkpoint wrappers disabled *for accounting only*. The executed
trace retains v6 remat. We never scale inference-rollout FLOPs or multiply a
forward estimate by three. Strict custom calls are counted from real operands.

Conventions are conventional dense arithmetic FLOPs (FMA=2), not instruction
counts. A float transcendental costs one declared operation and is additionally
reported separately; data movement, comparisons, RNG bit operations, and RNE
conversion are excluded. All unsupported primitives/targets/control flow are
reported, and prevent a complete-coverage claim. These are not hardware counters.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any


FORWARD_LINEAR_TARGETS = {
    'gencast_grid_decoder_strict_kernel_f32_v1',
    'gencast_noise_linear0_strict_f32_v1',
    'gencast_noise_linear1_strict_f32_v1',
    'gencast_conditioning_16x1024_strict_f32_v1',
}
LEGENDRE = 'gencast_spectral_inverse_legendre_strict_f32_v1'
FOURIER = 'gencast_spectral_inverse_fourier_strict_f32_v1'
GRAD_PREFIX = 'gencast_p5b_grad_'
SELECTIVE_XF32_TARGET = 'gencast_selective_xf32_matmul_v1'
TRANSCENDENTALS = {
    'exp','exp2','expm1','log','log1p','sin','cos','tan','sinh','cosh',
    'tanh','asin','acos','atan','atan2','asinh','acosh','atanh','sqrt',
    'rsqrt','erf','erfc','erf_inv','lgamma','digamma','logistic','cbrt',
}
ELEMENTWISE = {'add','add_any','sub','mul','div','neg','abs','pow','rem'}
ZERO_FLOPS = {
    'reshape','transpose','squeeze','broadcast_in_dim','broadcast',
    'concatenate','slice','dynamic_slice','dynamic_update_slice','gather',
    'pad','rev','copy','device_put','stop_gradient','reduce_precision',
    'convert_element_type','bitcast_convert_type','iota','select','select_n',
    'eq','ne','lt','le','gt','ge','max','min','clamp','sign','floor','ceil',
    'round','is_finite','not','and','or','xor','shift_left','shift_right_logical',
    'shift_right_arithmetic','population_count','clz','reduce_and','reduce_or',
    'reduce_max','reduce_min','argmax','argmin','sort','top_k','scatter',
    'random_seed','random_split','random_fold_in','random_bits','random_wrap',
    'random_unwrap','rng_bit_generator','optimization_barrier','tie',
    'sharding_constraint','threefry2x32','random_clone','debug_callback',
}


def _graph(value: Any) -> Any | None:
    if hasattr(value, 'jaxpr'):
        return _graph(value.jaxpr)
    if hasattr(value, 'eqns'):
        return value
    return None


def _children(params: dict[str, Any]) -> list[tuple[str, Any]]:
    """Each invocation is visited; only duplicate aliases *within it* deduped."""
    result, seen = [], set()
    for name, value in params.items():
        values = value if isinstance(value, (list, tuple)) else (value,)
        for index, child in enumerate(values):
            g = _graph(child)
            if g is not None and id(g) not in seen:
                seen.add(id(g))
                result.append((name if len(values)==1 else f'{name}[{index}]',g))
    return result


def _shape(var: Any) -> tuple[int, ...]:
    aval = getattr(var, 'aval', None)
    shape = getattr(aval, 'shape', ())
    return tuple(int(v) for v in shape)


def _size(shape: tuple[int, ...]) -> int:
    return math.prod(shape)


def _dtype(var: Any) -> str:
    return str(getattr(getattr(var,'aval',None),'dtype','unknown'))


def _is_float(var: Any) -> bool:
    s = _dtype(var)
    return s.startswith(('float','bfloat'))


def _name(eq: Any) -> str:
    return str(getattr(getattr(eq,'primitive',None),'name','unknown'))


def _scope(eq: Any) -> str:
    return str(getattr(getattr(eq,'source_info',None),'name_stack',''))


def _fingerprint(eq: Any, target: str='') -> tuple[Any, ...]:
    p = getattr(eq,'params',{})
    # Scalar/shape arithmetic semantics only; graph bodies are visited separately.
    semantics = tuple((k,repr(p[k])) for k in
                      ('dimension_numbers','axes','y','window_dimensions',
                       'window_strides','padding','lhs_dilation','rhs_dilation') if k in p)
    return (_name(eq), target, tuple(_shape(v) for v in eq.invars),
            tuple(_shape(v) for v in eq.outvars),
            tuple(_dtype(v) for v in eq.outvars), semantics)


def _ffi_count(eq: Any, target: str) -> tuple[int,int,str]:
    """(FLOPs, implementation-only FLOPs, forward/backward kind)."""
    shapes = [_shape(v) for v in eq.invars]
    out = [_shape(v) for v in eq.outvars]
    if target == SELECTIVE_XF32_TARGET:
        # The actual QK route flattens [B,N,H] into a matching strided batch.
        # Bilateral RNE conversions precede the FFI and contribute zero FLOPs.
        if len(shapes) != 2 or len(out) != 1:
            raise ValueError(f'bad selective-XF32 arity {shapes} -> {out}')
        a,b=shapes
        if len(a)!=3 or len(b)!=3:
            raise ValueError(f'bad selective-XF32 ranks {shapes} -> {out}')
        batch,m,k=a; batchb,kb,n=b
        if batch!=batchb or k!=kb or out[0]!=(batch,m,n):
            raise ValueError(f'bad selective-XF32 BMM shapes {shapes} -> {out}')
        if any(_dtype(v) != 'float32' for v in (*eq.invars,*eq.outvars)):
            raise ValueError('selective-XF32 operands and result must be float32')
        return 2*batch*m*k*n,0,'forward_qk_selective_xf32'
    if target in FORWARD_LINEAR_TARGETS:
        a,b = shapes
        if len(a)!=2 or len(b)!=2 or a[1]!=b[0] or out[0]!=(a[0],b[1]):
            raise ValueError(f'bad forward projection shapes {shapes} -> {out}')
        return 2*a[0]*a[1]*b[1],0,'forward'
    if target==LEGENDRE:
        basis,values=shapes
        m,j,l=basis
        if values[-2:]!=(m,l) or out[0]!=values[:-2]+(m,j):
            raise ValueError(f'bad inverse Legendre shapes {shapes} -> {out}')
        return 2*_size(values[:-2])*m*j*l,0,'forward'
    if target==FOURIER:
        basis,values=shapes
        i,m=basis
        j=values[-1]
        if values[-2]!=m or out[0]!=values[:-2]+(i,j):
            raise ValueError(f'bad inverse Fourier shapes {shapes} -> {out}')
        return 2*_size(values[:-2])*i*m*j,0,'forward'
    if target in (GRAD_PREFIX+'nn_f32_v1',GRAD_PREFIX+'nt_f32_v1'):
        a,b=shapes
        if target==GRAD_PREFIX+'nn_f32_v1':
            m,k=a; kb,n=b
        else:
            m,k=a; n,kb=b
        if k!=kb or out[0]!=(m,n):
            raise ValueError(f'bad backward matrix shapes {shapes} -> {out}')
        return 2*m*k*n,0,'backward'
    if target==GRAD_PREFIX+'tn_partials_f32_v1':
        a,b=shapes
        rows,k=a; rowsb,n=b
        chunks=(rows+4095)//4096
        if rows!=rowsb or out[0]!=(chunks,k,n):
            raise ValueError(f'bad backward TN shapes {shapes} -> {out}')
        # Kernel bounds skip tail padding; each real row participates exactly once.
        return 2*rows*k*n,0,'backward'
    if target==GRAD_PREFIX+'reduce_f32_v1':
        partials=shapes[0]
        if len(partials)!=3 or out[0]!=partials[1:]:
            raise ValueError(f'bad backward split reduction {shapes} -> {out}')
        count=max(0,partials[0]-1)*_size(partials[1:])
        return count,count,'backward_split_reduction'
    if target==GRAD_PREFIX+'bmm_f32_v1':
        a,b=shapes
        batch,m,k=a; batchb,kb,n=b
        if batch!=batchb or k!=kb or out[0]!=(batch,m,n):
            raise ValueError(f'bad backward batched shapes {shapes} -> {out}')
        return 2*batch*m*k*n,0,'backward'
    raise KeyError(target)


class _Counter:
    def __init__(self):
        self.flops=0
        self.implementation_extra=0
        self.transcendentals=0
        self.by_primitive=Counter()
        self.equations=Counter()
        self.fingerprints=Counter()
        self.tagged_fingerprints=Counter()
        self.ffi=defaultdict(lambda: {'invocations':0,'flops':0,'kind':'','operand_shapes':[],'output_shapes':[]})
        self.unknown_primitives=Counter()
        self.unknown_targets=Counter()
        self.unresolved=[]
        self.errors=[]
        self._live_cache={}
        self.dead_equations=Counter()

    def _live(self,g: Any,mask: tuple[bool,...] | None) -> tuple[list[tuple[int,Any,tuple[bool,...]]],set[int]]:
        """Backward output liveness, including unused nested-call results.

        Raw custom-VJP traces can contain computed-but-discarded cotangents.
        Such pure equations are removed by backend DCE and must not contribute
        FLOPs. Side-effecting equations remain live. If a synthetic test graph
        omits an output interface, conservatively visit its whole equation list.
        """
        key=(id(g),mask)
        if key in self._live_cache:return self._live_cache[key]
        if not hasattr(g,'outvars'):
            result=([(i,e,tuple(True for _ in e.outvars)) for i,e in enumerate(g.eqns)],
                    set(range(len(getattr(g,'invars',())))))
            self._live_cache[key]=result;return result
        outs=list(g.outvars)
        if mask is None:mask=tuple(True for _ in outs)
        live={id(v) for v,needed in zip(outs,mask) if needed}
        retained=[]
        for index in range(len(g.eqns)-1,-1,-1):
            e=g.eqns[index];outmask=tuple(id(v) in live for v in e.outvars)
            effects=bool(getattr(e,'effects',())) or bool(getattr(e,'params',{}).get('has_side_effect',False))
            if not any(outmask) and not effects:continue
            retained.append((index,e,outmask))
            name=_name(e);children=_children(getattr(e,'params',{}))
            needed_inputs=set(range(len(e.invars)))
            # Call/remat/scan body has the same formal/result tuple ordering as
            # its invocation. Scatter update_jaxpr is a scalar kernel, not a call.
            if len(children)==1 and name not in ('scatter','scatter-add','scatter_add','while','cond','switch'):
                child=children[0][1]
                if len(getattr(child,'outvars',()))==len(e.outvars) and len(getattr(child,'invars',()))==len(e.invars):
                    _,needed_inputs=self._live(child,outmask)
            live.update(id(v) for i,v in enumerate(e.invars) if i in needed_inputs)
        retained.reverse()
        required={i for i,v in enumerate(getattr(g,'invars',())) if id(v) in live}
        result=(retained,required);self._live_cache[key]=result;return result

    def walk(self, value: Any, multiplier: int=1, path: str='root', output_mask: tuple[bool,...] | None=None) -> None:
        g=_graph(value)
        if g is None:
            self.errors.append(f'{path}: not a Jaxpr/ClosedJaxpr')
            return
        live_eqns,_=self._live(g,output_mask)
        alive={index for index,_,_ in live_eqns}
        for index,e in enumerate(g.eqns):
            if index not in alive:self.dead_equations[_name(e)]+=multiplier
        for index,e,outmask in live_eqns:
            name=_name(e); p=getattr(e,'params',{}); children=_children(p)
            here=f'{path}/{name}[{index}]'
            self.equations[name]+=multiplier
            if name=='scan':
                length=p.get('length')
                if not isinstance(length,int) or length<0 or len(children)!=1:
                    self.unresolved.append({'path':here,'primitive':name,'reason':'nonstatic scan length or unknown body'})
                else:
                    child=children[0][1]
                    childmask=outmask if len(getattr(child,'outvars',()))==len(e.outvars) else None
                    self.walk(child,multiplier*length,here,childmask)
                continue
            if name=='while':
                self.unresolved.append({'path':here,'primitive':name,'reason':'data-dependent iteration count; body not guessed'})
                continue
            if name in ('cond','switch'):
                self.unresolved.append({'path':here,'primitive':name,'reason':'runtime branch unknown; not summing mutually exclusive branches'})
                continue
            if children and name not in ('scatter-add','scatter_add','scatter'):
                for label,child in children:
                    childmask=outmask if len(children)==1 and len(getattr(child,'outvars',()))==len(e.outvars) else None
                    self.walk(child,multiplier,here+'/'+label,childmask)
                continue
            flops=extra=0
            target=''
            try:
                outn=sum(_size(_shape(v)) for v in e.outvars if _is_float(v))
                if name in ('ffi_call','custom_call'):
                    target=p.get('target_name',p.get('call_target_name',p.get('custom_call_target','')))
                    if isinstance(target,bytes): target=target.decode('utf-8')
                    try:
                        flops,extra,kind=_ffi_count(e,str(target))
                    except KeyError:
                        self.unknown_targets[str(target)]+=multiplier
                    else:
                        rec=self.ffi[str(target)]
                        rec['invocations']+=multiplier
                        rec['flops']+=flops*multiplier
                        rec['kind']=kind
                        shapes=[list(_shape(v)) for v in e.invars]
                        outputs=[list(_shape(v)) for v in e.outvars]
                        if shapes not in rec['operand_shapes']: rec['operand_shapes'].append(shapes)
                        if outputs not in rec['output_shapes']: rec['output_shapes'].append(outputs)
                elif name=='dot_general':
                    if any('complex' in _dtype(v) for v in e.invars):
                        raise ValueError('complex dot requires an explicit real-arithmetic convention')
                    (lc,rc),(lb,rb)=p['dimension_numbers']
                    lhs,rhs=(_shape(v) for v in e.invars[:2])
                    if any(lhs[a]!=rhs[b] for a,b in zip(lc,rc)) or len(lc)!=len(rc):
                        raise ValueError('dot contracting dimensions disagree')
                    if any(lhs[a]!=rhs[b] for a,b in zip(lb,rb)) or len(lb)!=len(rb):
                        raise ValueError('dot batch dimensions disagree')
                    k=_size(tuple(lhs[a] for a in lc))
                    flops=2*outn*k
                elif name=='split':
                    # JAX0.6 lax._split_lower emits slices, not arithmetic.
                    # Validate the complete partition interface even when only
                    # some outputs are live. Source: installed lax.py
                    # _split_shape_rule/_split_dtype_rule/_split_lower.
                    if len(e.invars)!=1:
                        raise ValueError('split must have exactly one operand')
                    source=_shape(e.invars[0]);rank=len(source)
                    axis=int(p['axis']);sizes=tuple(int(s) for s in p['sizes'])
                    if not -rank<=axis<rank:
                        raise ValueError('split axis out of range')
                    axis%=rank
                    outputs=[_shape(v) for v in e.outvars]
                    if (len(outputs)!=len(sizes) or any(s<0 for s in sizes)
                            or sum(sizes)!=source[axis]):
                        raise ValueError('split sizes do not partition input axis')
                    for size,shape,var in zip(sizes,outputs,e.outvars):
                        expected=source[:axis]+(size,)+source[axis+1:]
                        if shape!=expected or _dtype(var)!=_dtype(e.invars[0]):
                            raise ValueError('split output shape/dtype differs from input partition')
                    if sum(_size(s) for s in outputs)!=_size(source):
                        raise ValueError('split outputs do not conserve input element count')
                    flops=0
                elif name=='square':
                    # One real multiply per scalar floating output. Integer
                    # arithmetic is excluded from this floating-FLOP ledger.
                    if (len(e.invars)!=1 or len(e.outvars)!=1
                            or _shape(e.invars[0])!=_shape(e.outvars[0])
                            or _dtype(e.invars[0])!=_dtype(e.outvars[0])):
                        raise ValueError('square must preserve operand shape and dtype')
                    if 'complex' in _dtype(e.invars[0]):
                        raise ValueError('complex square needs an explicit real-arithmetic convention')
                    flops=outn
                elif name in ELEMENTWISE or name in TRANSCENDENTALS:
                    flops=outn
                    if name in TRANSCENDENTALS: self.transcendentals+=outn*multiplier
                elif name=='integer_pow':
                    y=int(p['y']); exponent=abs(y)
                    multiplications=0 if exponent<2 else exponent.bit_length()+exponent.bit_count()-2
                    flops=outn*(multiplications+(1 if y<0 else 0))
                elif name in ('reduce_sum','reduce_prod'):
                    flops=max(0,sum(_size(_shape(v)) for v in e.invars if _is_float(v))-outn)
                elif name in ('scatter-add','scatter_add'):
                    # Each supplied floating update is added once. Index validity is
                    # the model's graph invariant; out-of-bounds updates would lower it.
                    flops=_size(_shape(e.invars[-1])) if _is_float(e.invars[-1]) else 0
                elif name=='cumsum':
                    s=_shape(e.invars[0]); axis=int(p['axis'])
                    flops=max(0,_size(s)-_size(s[:axis]+s[axis+1:])) if outn else 0
                elif name=='fma':
                    flops=2*outn
                elif name not in ZERO_FLOPS:
                    self.unknown_primitives[name]+=multiplier
                if outn==0 and name not in ('ffi_call','custom_call'):
                    flops=0
            except (ValueError,TypeError,IndexError,KeyError) as exc:
                self.errors.append(f'{here}: {type(exc).__name__}: {exc}')
                continue
            weighted=flops*multiplier
            self.flops+=weighted
            self.implementation_extra+=extra*multiplier
            self.by_primitive[name]+=weighted
            fp=_fingerprint(e,str(target))
            self.fingerprints[fp]+=weighted-extra*multiplier
            if 'rematted_computation' in _scope(e):
                self.tagged_fingerprints[fp]+=weighted-extra*multiplier

    def coverage(self) -> dict[str,Any]:
        return {
            'complete_under_declared_rules':not(self.unknown_primitives or self.unknown_targets or self.unresolved or self.errors),
            'unknown_primitives':dict(sorted(self.unknown_primitives.items())),
            'unknown_ffi_targets':dict(sorted(self.unknown_targets.items())),
            'unresolved_control_flow':list(self.unresolved),
            'shape_or_counting_errors':list(self.errors),
        }

    def summary(self) -> dict[str,Any]:
        return {'known_flops':self.flops,'implementation_extra_flops':self.implementation_extra,
                'declared_unit_transcendental_operations':self.transcendentals,
                'flops_by_primitive':dict(sorted(self.by_primitive.items())),
                'equation_invocations_by_primitive':dict(sorted(self.equations.items())),
                'discarded_dead_equations_by_primitive':dict(sorted(self.dead_equations.items())),
                'strict_ffi_by_target':dict(sorted(self.ffi.items())),
                'coverage':self.coverage()}


def _count(value: Any) -> _Counter:
    counter=_Counter(); counter.walk(value); return counter


def audit_logical_model_flops(model_forward_backward_jaxpr: Any, *,
                              output_dir: str | Path | None=None,
                              reference_peak_tflops: float=170.3936,
                              expected_qk_forward_calls: int | None=None) -> dict[str,Any]:
    """Count a trace-only, no-remat value_and_grad(official_loss) Jaxpr.

    This function neither imports JAX nor lowers/compiles/executes a model.
    Pass only model loss + parameter gradients, without AdamW or diagnostic
    gradient norms. The caller must disable activation checkpointing for this
    accounting trace, while retaining it for the actual measured executable.
    An unsupported op/FFI/control flow, remat primitive or wrong QK count makes
    the numerator unavailable; the report preserves partial known FLOPs.
    """
    if not math.isfinite(reference_peak_tflops) or reference_peak_tflops<=0:
        raise ValueError('reference_peak_tflops must be positive and finite')
    counter=_count(model_forward_backward_jaxpr)
    summary=counter.summary(); coverage=summary['coverage']
    remat_count=sum(n for p,n in counter.equations.items() if p in ('remat','remat2'))
    if remat_count:
        coverage['shape_or_counting_errors'].append(
            f'logical accounting trace contains {remat_count} remat invocations')
        coverage['complete_under_declared_rules']=False
    qk_calls=counter.ffi.get(SELECTIVE_XF32_TARGET,{}).get('invocations',0)
    if expected_qk_forward_calls is not None and qk_calls!=expected_qk_forward_calls:
        coverage['shape_or_counting_errors'].append(
            f'QK forward FFI call count {qk_calls} != {expected_qk_forward_calls}')
        coverage['complete_under_declared_rules']=False
    complete=coverage['complete_under_declared_rules']
    logical=counter.flops-counter.implementation_extra
    report={
        'schema':'gencast.qk_only.single_card.training.logical_flops.v1',
        'status':'COMPLETE_STATIC_FLOPS_AUDIT' if complete else 'INCOMPLETE_FLOPS_AUDIT',
        'verified':complete,
        'scope':'model_forward_backward',
        'complete_custom_call_coverage':not bool(coverage['unknown_ffi_targets']),
        'excludes_optimizer_and_diagnostics':True,
        'excludes_activation_recomputation':not bool(remat_count),
        'logical_count_method':'independent_unrematted_value_and_grad_jaxpr',
        'model_flops_per_update':logical if complete else None,
        'training_forward_backward_flops_per_update':logical if complete else None,
        'partial_known_model_flops':logical,
        'forward_qk_ffi_calls':qk_calls,
        'expected_qk_forward_calls':expected_qk_forward_calls,
        'hardware_counter_measurement':False,
        'device_count':1,
        'reference_peak_tflops':reference_peak_tflops,
        'physical_peak_independently_verified':False,
        'peak_source':'historical project dense XF32 normalization; not a newly verified physical device peak',
        'mfu_formula':'100 * model_flops_per_update / (mean_post_warmup_synchronized_full_update_seconds * reference_peak_tflops * 1e12)',
        'mixed_precision_note':'FP32-default model with selective XF32 QK, normalized to nominal dense XF32 peak; not direct hardware utilization',
        'counting_rules':{
            'contractions':'FMA=2; dot_general=2*output_elements*contracting_size; selective QK FFI=2*batch*M*K*N',
            'floating_arithmetic':'one FLOP per scalar operation; transcendental functions each count one declared operation and are reported separately',
            'reductions':'reduce_sum/prod=input_elements-output_elements; scatter_add=one add per valid supplied floating update',
            'JAX_0_6_split_square':'split validates full shape/dtype partition then contributes zero arithmetic; square is one real multiplication per floating output, integer arithmetic excluded',
            'scan':'static body length multiplier; no inferred denoising/inference iteration factors',
            'excluded':'integer/boolean/layout/gather/conversion/RNE operations; optimizer, diagnostic norms and activation recomputation absent from caller supplied trace',
            'unsupported':'reported explicitly, never silently guessed; unavailable MFU if coverage incomplete',
        },
        'logical_model':summary,
        'coverage':coverage,
    }
    if output_dir is not None:
        out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
        (out/'model_flops_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return report


def reference_normalized_mfu(mean_seconds: float, flops_report: dict[str,Any], *,
                             reference_peak_tflops: float=170.3936) -> dict[str,Any]:
    """Return an honestly labelled nominal-peak-normalized training MFU."""
    if not math.isfinite(mean_seconds) or mean_seconds<=0:
        raise ValueError('mean_seconds must be positive and finite')
    if not math.isfinite(reference_peak_tflops) or reference_peak_tflops<=0:
        raise ValueError('reference_peak_tflops must be positive and finite')
    required={'verified':True,'scope':'model_forward_backward',
              'complete_custom_call_coverage':True,'excludes_optimizer_and_diagnostics':True,
              'excludes_activation_recomputation':True}
    complete=all(flops_report.get(k)==v for k,v in required.items())
    flops=flops_report.get('model_flops_per_update')
    if flops is None or not math.isfinite(flops) or flops<=0:complete=False
    return {
        'name':'nominal-XF32-peak-normalized logical training MFU',
        'percent':100*flops/(mean_seconds*reference_peak_tflops*1e12) if complete else None,
        'reason':None if complete else 'logical model FLOP coverage is incomplete',
        'model_flops_per_update':flops if complete else None,
        'mean_synchronized_full_update_seconds':mean_seconds,
        'reference_peak_tflops':reference_peak_tflops,
        'device_count':1,
        'physical_peak_independently_verified':False,
        'hardware_counter_measurement':False,
    }


def _cost_analysis(value: Any) -> dict[str,Any]:
    if value is None: return {'available':False}
    try:
        raw=value.cost_analysis()
        rows=raw if isinstance(raw,(list,tuple)) else [raw]
        retained=[]
        for row in rows:
            retained.append({str(k):float(v) for k,v in row.items()
                             if k in ('flops','transcendentals','bytes accessed')})
        return {'available':True,'rows':retained,
                'used_as_primary_numerator':False,
                'reason':'backend diagnostics may omit custom calls and do not isolate model FLOPs'}
    except Exception as exc:
        return {'available':False,'error':f'{type(exc).__name__}: {exc}'}


def audit_training_flops(jaxpr: Any, model_jaxpr: Any, lowered: Any,
                         compiled: Any, output_dir: str | Path,
                         peak_tflops: float, *, forward_jaxpr: Any=None,
                         unrematted_model_jaxpr: Any=None) -> dict[str,Any]:
    """Return and persist the primary mathematical model F+B denominator basis.

    `unrematted_model_jaxpr` is a trace-only reference with checkpoint wrappers
    disabled. It is never compiled/executed. `model_jaxpr` and `jaxpr` remain the
    actual v6-remat model-gradient and optimizer-update traces respectively.
    """
    if not math.isfinite(peak_tflops) or peak_tflops<=0:
        raise ValueError('single-card peak_tflops must be positive and finite')
    actual=_count(model_jaxpr)
    full=_count(jaxpr)
    forward=_count(forward_jaxpr) if forward_jaxpr is not None else None
    logical=_count(unrematted_model_jaxpr) if unrematted_model_jaxpr is not None else None
    actual_math=actual.flops-actual.implementation_extra
    if logical is not None:
        logical_math=logical.flops-logical.implementation_extra
        extra=actual_math-logical_math
        exact=True
        method='independent_unrematted_value_and_grad_jaxpr'
    else:
        # Fallback is explicitly an estimate. Only tagged operations also present
        # in primal forward are subtracted. E.g. a once-only derivative cos must
        # remain in backward even if JAX marks it rematted_computation.
        extra=sum(min(count,forward.fingerprints[fp]) for fp,count in
                  actual.tagged_fingerprints.items()) if forward else 0
        logical_math=actual_math-extra
        exact=False
        method='forward_fingerprint_recomputation_estimate' if forward else 'executed_graph_upper_bound_without_logical_reference'
    coverage=actual.coverage()
    if logical is not None:
        logical_coverage=logical.coverage()
        for key in ('unknown_primitives','unknown_ffi_targets'):
            coverage[key]=dict(Counter(coverage[key])+Counter(logical_coverage[key]))
        coverage['unresolved_control_flow']+=logical_coverage['unresolved_control_flow']
        coverage['shape_or_counting_errors']+=logical_coverage['shape_or_counting_errors']
        coverage['complete_under_declared_rules'] &= logical_coverage['complete_under_declared_rules']
    if extra<0:
        coverage['shape_or_counting_errors'].append('logical reference exceeds actual model graph; remat difference cannot be negative')
        coverage['complete_under_declared_rules']=False
    ffi_by_target=actual.summary()['strict_ffi_by_target']
    ffi_forward=sum(v['flops'] for v in ffi_by_target.values() if v['kind']=='forward')
    ffi_backward=sum(v['flops'] for v in ffi_by_target.values() if v['kind']=='backward')
    report={
        'status':'COMPLETE_STATIC_FLOPS_AUDIT' if coverage['complete_under_declared_rules'] and exact else 'INCOMPLETE_FLOPS_AUDIT',
        'training_forward_backward_flops_per_update':logical_math,
        'executed_model_flops_including_rematerialization':actual.flops,
        'executed_model_mathematical_flops_including_rematerialization':actual_math,
        'rematerialization_extra_flops':extra,
        'implementation_split_reduction_extra_flops':actual.implementation_extra,
        'forward_known_flops':forward.flops if forward else None,
        'full_update_known_flops':full.flops,
        'optimizer_and_metric_additional_known_flops':full.flops-actual.flops,
        'primary_numerator_includes_optimizer_or_metrics':False,
        'primary_numerator_includes_activation_recomputation':False,
        'primary_numerator_includes_strict_split_reduction_overhead':False,
        'logical_count_method':method,
        'logical_count_exact':exact,
        'hardware_counter_measurement':False,
        'single_card_peak_tflops':peak_tflops,
        'single_card_peak_source':'historical project XF32 reference 170.3936 TFLOP/s at 1300 MHz; HCU9 hy-smi currently fclk=1300/sclk=1350 MHz; reference denominator, not a newly verified physical peak',
        'mfu_formula':'100 * training_forward_backward_flops_per_update / (mean_synchronized_update_seconds * single_card_peak_tflops * 1e12)',
        'executed_model_hfu_formula':'100 * executed_model_flops_including_rematerialization / (mean_synchronized_update_seconds * single_card_peak_tflops * 1e12)',
        'timing_scope':'synchronized compiled device-resident full optimizer update: model forward/backward, v6 recomputation, AdamW and norm reductions',
        'timing_exclusions':['JIT','data_loading','H2D','validation','checkpoint_save','timing_warmup'],
        'strict_ffi':{
            'forward_contraction_flops':ffi_forward,
            'backward_contraction_flops':ffi_backward,
            'implementation_split_reduction_flops':actual.implementation_extra,
            'by_target':ffi_by_target,
            'counting':'FMA=2; exact actual shapes; TN partial tail skips padding; split reduce=(chunks-1)*K*N; no presumed spectral backward when absent from AD trace',
        },
        'coverage':coverage,
        'counting_rules':{
            'dot_general':'2 * product(output_shape) * product(lhs_contracting_dimensions); batch counted once',
            'floating_arithmetic':'one per real output element, FMA=2; integer arithmetic excluded',
            'transcendentals':'one declared operation each, reported separately; not an instruction-equivalent claim',
            'integer_pow':'binary exponentiation multiplication count; reciprocal adds one operation',
            'reductions':'reduce_sum/prod=input_elements-output_elements; scatter-add=one add per supplied valid update',
            'calls':'walk child once per invocation; only parameter aliases within one invocation deduplicated',
            'dead_code':'reverse liveness from actual graph outputs, propagated through nested-call results; unused pure custom-VJP cotangents excluded, effects retained',
            'scan':'body multiplied by static length; no assumed DPM or autoregressive loops',
            'while_cond':'unknown dynamic while/branch counts are unresolved, never silently guessed',
            'excluded_zero_flop_operations':'comparisons, layout/data movement, gather, conversion/RNE, random bit operations, float max/min, sorting comparisons',
        },
        'actual_model':actual.summary(),
        'logical_model':logical.summary() if logical else None,
        'forward_model':forward.summary() if forward else None,
        'full_update':full.summary(),
        'backend_cost_analysis_diagnostic':{'lowered':_cost_analysis(lowered),'compiled':_cost_analysis(compiled)},
        'limitations':['Static arithmetic estimate under declared rules; not measured hardware instructions or energy.',
                       'Primary model MFU uses a full-update timing denominator, so AdamW/metric overhead reduces the measured utilization.',
                       'Any unsupported primitive, FFI target, or dynamic control flow makes the audit incomplete.'],
    }
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/'training_flops_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return report
