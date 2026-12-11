"""Read-only, pre-optimization HLO precision-contract audit (no JAX import).

This proves requested graph precision and routing, never hardware FP32 fidelity.
The independent raw-lowbits/actual-QK GPU micro gate remains mandatory.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

QK_TARGET='gencast_selective_xf32_matmul_v1'
QK_SHAPES=((16,10273,128),(16,128,10273),(16,10273,10273))
_INSTRUCTION=re.compile(
 r'^\s*(?:ROOT\s+)?(?P<name>%?[A-Za-z0-9_./-]+)\s*=\s*'
 r'(?P<dtype>[a-z][a-z0-9]*)\[(?P<dims>[^\]]*)\](?:\{[^}]*\})?\s+'
 r'(?P<opcode>[a-z][a-z0-9-]*)\((?P<args>.*?)\)(?P<attrs>.*)$')
_CANDIDATE=re.compile(r'^\s*(?:ROOT\s+)?[^=]+\s*=.*?\b(dot|custom-call)\(')
_HALF=re.compile(r'(?<![A-Za-z0-9_])(?:f16|bf16|f8[A-Za-z0-9_]*)\s*\[')

def _shape(text):
    if not text.strip():return ()
    dims=tuple(int(d.strip()) for d in text.split(','))
    if any(d<0 for d in dims):raise ValueError('negative dimension')
    return dims

def _reference(text):
    # as_hlo_text normally uses bare names; typed operand notation is accepted.
    match=re.search(r'(%?[A-Za-z0-9_./-]+)\s*$',text)
    return match.group(1).lstrip('%') if match else None

def verify_hlo_text(text: str, *, expected_qk_shapes=QK_SHAPES,
                    require_bilateral_rne: bool=True) -> dict:
    errors=[];unsupported=[];instructions=[];by_name={};computation='__module__'
    half_lines=[];candidates=[];dtype_counts=Counter()
    for number,line in enumerate(text.splitlines(),1):
        if _HALF.search(line):half_lines.append({'line':number,'text':line[:300]})
        if line.rstrip().endswith('{') and '=' not in line and not line.lstrip().startswith('HloModule'):
            computation=line.strip().removeprefix('ENTRY ').split('(',1)[0].strip().lstrip('%')
        match=_INSTRUCTION.match(line)
        candidate=_CANDIDATE.match(line)
        if candidate:candidates.append(number)
        if not match:
            if candidate:unsupported.append({'line':number,'reason':'unrecognized dot/custom-call HLO syntax','text':line[:400]})
            continue
        item=match.groupdict();item['line']=number;item['computation']=computation
        item['name']=item['name'].lstrip('%')
        try:item['shape']=_shape(item.pop('dims'))
        except ValueError as exc:
            if candidate:unsupported.append({'line':number,'reason':f'nonstatic/unrecognized shape: {exc}'})
            continue
        item['operands']=[_reference(a) for a in item['args'].split(',')] if item['args'].strip() else []
        instructions.append(item);by_name[(computation,item['name'])]=item;dtype_counts[item['dtype']]+=1
    if not text.strip().startswith('HloModule'):
        unsupported.append({'reason':'not a pre-optimization XLA HloModule text dump'})
    if half_lines:errors.append({'rule':'no_half_or_float8_tensor_dtype','examples':half_lines[:20],'count':len(half_lines)})
    native=[];custom=[]
    for item in instructions:
        op=item['opcode'];attrs=item['attrs']
        if op not in ('dot','custom-call'):continue
        if op=='dot':
            if item['dtype']!='f32':
                errors.append({'rule':'all_native_dots_f32','line':item['line'],'dtype':item['dtype'],'name':item['name']})
                continue
            precision=re.search(r'\boperand_precision\s*=\s*\{([^}]*)\}',attrs)
            values=[x.strip().lower() for x in precision.group(1).split(',')] if precision else []
            record={'line':item['line'],'name':item['name'],'computation':item['computation'],
                    'shape':list(item['shape']),'requested_operand_precision':values}
            native.append(record)
            if values!=['highest','highest']:
                errors.append({'rule':'native_f32_dot_requests_highest_for_both_inputs',**record})
            if len(item['operands'])!=2:
                unsupported.append({'rule':'native_dot_requires_two_operands','line':item['line'],'operands':item['operands']})
            for ref in item['operands']:
                producer=by_name.get((item['computation'],ref))
                if producer is None:
                    unsupported.append({'rule':'native_dot_operand_definition','line':item['line'],'operand':ref})
                elif producer['dtype']!='f32':
                    errors.append({'rule':'native_dot_operands_f32','line':item['line'],'operand':ref,'dtype':producer['dtype']})
            continue
        target_match=re.search(r'\bcustom_call_target\s*=\s*"([^"\\]+)"',attrs)
        target=target_match.group(1) if target_match else None
        record={'line':item['line'],'name':item['name'],'target':target,'shape':list(item['shape'])}
        custom.append(record)
        if target is None:
            unsupported.append({'rule':'custom_call_target_missing_or_unrecognized',**record});continue
        if target!=QK_TARGET:
            unsupported.append({'rule':'unqualified_custom_call_target',**record});continue
        producers=[by_name.get((item['computation'],ref)) for ref in item['operands']]
        if len(producers)!=2 or any(p is None for p in producers):
            unsupported.append({'rule':'QK_operand_definitions_unresolved',**record});continue
        shapes=tuple(p['shape'] for p in producers)+(item['shape'],)
        record['operand_shapes']=[list(p['shape']) for p in producers]
        if shapes!=tuple(tuple(s) for s in expected_qk_shapes):
            errors.append({'rule':'only_pinned_QK_shape_may_use_fast_FFI',**record,'expected_shapes':[list(s) for s in expected_qk_shapes]})
        if item['dtype']!='f32' or any(p['dtype']!='f32' for p in producers):
            errors.append({'rule':'QK_FFI_original_dtype_f32',**record})
        if require_bilateral_rne:
            rne=[]
            for producer in producers:
                p=producer;seen=set()
                while p['opcode'] in ('reshape','bitcast','transpose','copy','optimization-barrier') and len(p['operands'])==1:
                    key=(p['computation'],p['name'])
                    if key in seen:break
                    seen.add(key);nextp=by_name.get((p['computation'],p['operands'][0]))
                    if nextp is None:break
                    p=nextp
                exponent=re.search(r'\bexponent_bits\s*=\s*(\d+)',p['attrs'])
                mantissa=re.search(r'\bmantissa_bits\s*=\s*(\d+)',p['attrs'])
                ok=(p['opcode']=='reduce-precision' and exponent and mantissa and
                    int(exponent.group(1))==8 and int(mantissa.group(1))==10)
                rne.append(bool(ok))
            record['bilateral_RNE_e8_m10_requested']=rne
            if rne!=[True,True]:errors.append({'rule':'QK_FFI_requires_bilateral_RNE_e8_m10',**record})
    if not native:unsupported.append({'reason':'no native f32 dot instructions found; cannot verify FP32-default model'})
    if not custom:unsupported.append({'reason':'no selective QK custom-call found; cannot verify QK fast route'})
    native_precisions=Counter(','.join(x['requested_operand_precision']) or '<omitted>' for x in native)
    passed=not(errors or unsupported)
    return {
        'schema':'gencast.training.preoptimization_hlo.precision_contract.v1',
        'status':'PASS_STATIC_HLO_CONTRACT' if passed else ('FAIL' if errors else 'UNSUPPORTED'),
        'passed':passed,
        'scope':'pre-optimization HLO requested precision/routing/dtype only',
        'native_f32_dot_count':len(native),
        'native_dot_requested_precision_counts':dict(native_precisions),
        'native_dot_examples':native[:5],
        'custom_call_count':len(custom),
        'custom_call_targets':dict(Counter(c['target'] or '<unparsed>' for c in custom)),
        'custom_call_examples':custom[:5],
        'parsed_result_dtype_counts':dict(dtype_counts),
        'half_or_float8_tensor_occurrences':len(half_lines),
        'errors':errors,'unsupported':unsupported,
        'hardware_FP32_fidelity_proven':False,
        'GPU_executed_by_verifier':False,
        'whole_model_compiled_by_verifier':False,
        'limitations':[
            'HIGHEST is a graph request; it does not prove backend FP32 input-lowbits preservation or actual arithmetic.',
            'The frozen QK FFI target/shape and RNE graph requests do not replace GPU forward/backward numerical and layout qualification.',
            'Static instruction counts are graph definitions, not runtime kernel launches; use the Jaxpr ledger for logical model FLOPs.',
        ],
    }

def verify_hlo_file(hlo_path: str | Path, *, output_path: str | Path | None=None) -> dict:
    path=Path(hlo_path)
    try:
        raw=path.read_bytes();report=verify_hlo_text(raw.decode('utf-8'))
        report.update(hlo_path=str(path),hlo_bytes=len(raw),hlo_sha256=hashlib.sha256(raw).hexdigest())
    except (OSError,UnicodeError) as exc:
        report={'schema':'gencast.training.preoptimization_hlo.precision_contract.v1',
                'status':'UNSUPPORTED','passed':False,'hlo_path':str(path),
                'unsupported':[{'reason':f'{type(exc).__name__}: {exc}'}],
                'hardware_FP32_fidelity_proven':False,'GPU_executed_by_verifier':False}
    if output_path is not None:
        output=Path(output_path);output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--hlo',required=True);p.add_argument('--output');a=p.parse_args()
    report=verify_hlo_file(a.hlo,output_path=a.output)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['passed'] else (1 if report['status']=='FAIL' else 2)

if __name__=='__main__':raise SystemExit(main())
