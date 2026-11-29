"""Compile all selected plans with the frozen gfx938 FlagTree precision adapter."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from jax_plugins.xla_rocm60.native_matrix_precision import native_tf32_lowering, prepare_native_tf32
import linear_kernels
from linear_kernels import gemm_specialization, round_input_kernel, tiny_kernel
from linear_plan import MESH_TILES, plan_for

TARGET = GPUTarget("hip", "gfx938", 64)
FLAGS = dict(num_warps=4, num_stages=1, num_ldmatrixes=0)
ATTRS = {(i,): [("tt.divisibility",16)] for i in range(4)}


def flags_for(plan):
    if plan.name in MESH_TILES:
        return dict(FLAGS, num_warps=MESH_TILES[plan.name][3])
    return FLAGS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_packed_weight(ir):
    lines = ir.splitlines()
    weight_reads = [i for i, line in enumerate(lines)
                    if '= ttg.local_load' in line and 'opIdx = 1' in line]
    assert len(weight_reads) == 1
    index = weight_reads[0]
    shared_read = lines[index]
    fragment = re.search(r'-> (tensor<.*>) loc\(', shared_read)[1]
    shared = shared_read.split('ttg.local_load ')[1].split()[0]
    allocation = next(line for line in lines if ' ' + shared + ' = ttg.local_alloc ' in line)
    weight = allocation.split('ttg.local_alloc ')[1].split()[0]
    read = next(line for line in lines if ' ' + weight + ' = tt.load ' in line)
    ptr = read.split('tt.load ')[1].split()[0]
    addition = next(line for line in lines if ' ' + ptr + ' = tt.addptr ' in line)
    base, offset = re.search(r'tt.addptr (%[\w.]+), (%[\w.]+)', addition).groups()
    splat = next(line for line in lines if ' ' + base + ' = tt.splat ' in line)
    scalar = re.search(r'tt.splat (%[\w.]+)', splat)[1]
    grid_type = re.search(r', (tensor<[^>]*xi32, #blocked\d*>) loc\(', addition)[1]
    ptr_type = fragment.replace('xf32,', 'x!tt.ptr<f32>,')
    off_type = fragment.replace('xf32,', 'xi32,')
    loop = next(i for i, line in enumerate(lines) if ' = scf.for ' in line)
    assert any(' ' + offset + ' = ' in line for line in lines[:loop])
    result = shared_read.split('=')[0].strip()
    lines[index:index+1] = [
        f'      %packed_base = tt.splat {scalar} : !tt.ptr<f32> -> {ptr_type}',
        f'      %packed_address = tt.addptr %packed_base, %packed_offsets : {ptr_type}, {off_type}',
        f'      {result} = tt.load %packed_address : {ptr_type}',
    ]
    lines.insert(loop, f'    %packed_offsets = ttg.convert_layout {offset} : {grid_type} -> {off_type}')
    return '\n'.join(lines) + '\n'


def vendor_xf32(ttir, folder, plan):
    flags = flags_for(plan)
    # Canonicalize grouped SSA results for the vendor adapter's TTIR reader.
    for token, count in re.findall(r'(%[\w.]+):(\d+) = scf.for', ttir):
        values = [token+'_part'+str(i) for i in range(int(count))]
        ttir = ttir.replace(token+':'+count+' = scf.for', ', '.join(values)+' = scf.for')
        for i, value in reversed(list(enumerate(values))):
            ttir = re.sub(re.escape(token+'#'+str(i))+r'(?!\d)',value,ttir)
    def opt_in(match):
        line = match.group(0)
        if 'inputPrecision' in line:
            assert re.search(r'inputPrecision\s*=\s*ieee',line)
            return re.sub(r'inputPrecision\s*=\s*ieee','inputPrecision = tf32',line)
        return re.sub(r'(tt\.dot\s+%[\w.]+,\s*%[\w.]+,\s*%[\w.]+)(\s*:\s*)',
                      r'\1, inputPrecision = tf32\2',line)
    requested, count = re.subn(r'(?m)^.*\btt\.dot\s+.*$',opt_in,ttir)
    source=folder/'requested.ttir'
    source.write_text(requested)
    adapter_ir=folder/'adapter.ttir'
    capability=prepare_native_tf32(source,adapter_ir,TARGET)
    assert count and capability['explicit_tf32_dots']==count
    marker=re.search(r'flagtree.native_tf32_capability = "[^"]+"',adapter_ir.read_text()).group()
    # RNE is already expressed by the JAX caller or the activation-load helper.
    operands='rhs' if plan.round_in_kernel else 'both'
    ir,n=re.subn(r'(?m)^module \{','module attributes {'+marker+', gc.pre_rounded = "'+operands+'"} {',ttir,count=1)
    assert n==1
    source=folder/'prepared.ttir'
    source.write_text(ir)
    with native_tf32_lowering(True,TARGET):
        obj=triton.compile(str(source),target=TARGET,options=flags)
        if plan.swizzle_b:
            ir=obj.asm['ttgir']
            # Derive the LDS layout from the actual B operand load.
            layouts=set(re.findall(r'ttg.local_load .*?memdesc<[^>]*?, (#shared\d*), #[^>]+> -> .*?opIdx = 1',ir))
            assert len(layouts)==1,(plan,layouts)
            layout=layouts.pop()
            assert not re.search(r'ttg.local_load .*?memdesc<[^>]*?, '+layout+r', #[^>]+> -> .*?opIdx = 0',ir)
            pattern=r'(?m)^'+re.escape(layout)+r' = #ttg.swizzled_shared<.*>$'
            ir,n=re.subn(pattern,layout+' = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>',ir)
            assert n==1
            if plan.name in ("packk_reg", "packn_reg"):
                ir = load_packed_weight(ir)
            source=folder/'weight-layout.ttgir'
            source.write_text(ir)
            obj=triton.compile(str(source),target=TARGET,options=flags)
    return obj


def build_part(folder, rows, plan):
    flags = flags_for(plan)
    folder.mkdir(parents=True,exist_ok=True)
    bm,bn,bk=plan.tile
    if plan.name=='tiny':
        signature=dict.fromkeys(('a','b','c','bias'),'*fp32')
        ast=ASTSource(tiny_kernel,signature,constexprs=dict(M=rows,N=plan.columns,BM=bm,BN=bn),attrs=ATTRS)
        obj=triton.compile(ast,target=TARGET,options=flags)
    else:
        signature=dict.fromkeys(('a_ptr','b_ptr','c_ptr','bias_ptr'),'*fp32')
        constants=dict(M=rows,PK=plan.physical_k,WN=plan.weight_columns,CN=plan.output_columns,
                       BM=bm,BN=bn,BK=bk,ROUND=plan.round_in_kernel,REBASE=plan.rebase_rows)
        kernel, specialization = gemm_specialization(plan)
        constants.update(specialization)
        ast=ASTSource(kernel,signature,constexprs=constants,attrs=ATTRS)
        obj=vendor_xf32(triton.compile(ast,target=TARGET,options=flags).asm['ttir'],folder,plan)
    isa=obj.asm['amdgcn']
    kinds=sorted(set(re.findall(r'(?m)^\s*(v_(?:mmac|mfma)\S*)\s',isa)))
    assert kinds==([] if plan.name=='tiny' else ['v_mmac_f32_16x16x8_tf32'])
    assert int(re.search(r'\.amdhsa_kernarg_size\s+(\d+)',isa)[1])==48
    assert obj.metadata.profile_scratch_size==getattr(obj.metadata,'global_scratch_size',0)==0
    assert obj.metadata.shared<=65536
    code=obj.asm['hsaco']
    (folder/'mm_xf32.hsaco').write_bytes(code)
    (folder/'mm_xf32.s').write_text(isa)
    return dict(hsaco_sha256=digest(code),kernel_name=obj.metadata.name,shared_bytes=obj.metadata.shared,
                num_warps=obj.metadata.num_warps,instruction_kinds=kinds)


def build_variant(out, shape, name):
    m, k, n = shape
    plan = plan_for(m, k, n, name)
    receipt = build_part(out, plan.chunk_rows or m, plan)
    receipt.update(
        variant=name, plan=plan._asdict(), gpu_scratch=0, profile_scratch_size=0,
        fused_bias=True, external_rne=True, alignment=16, scratch_arg_count=2,
        constants=dict(zip(("BLOCK_M", "BLOCK_N", "BLOCK_K"), plan.tile)),
        logical_shapes=[[1, m, k], [1, k, n], [1, m, n]],
        flagtree_triton=triton.__version__,
        kernel_source_sha256=digest(Path(linear_kernels.__file__).read_bytes()),
        compiler_source_sha256=digest(Path(__file__).read_bytes()),
        plan_source_sha256=digest(Path(__file__).with_name("linear_plan.py").read_bytes()),
    )
    if name.startswith("stream"):
        block = int(name.removeprefix("stream"))
        ast = ASTSource(round_input_kernel, {"src": "*fp32", "dst": "*fp32"},
                        constexprs={"COUNT": m*k, "BLOCK": block},
                        attrs={(i,): [("tt.divisibility", 16)] for i in (0, 1)})
        obj = triton.compile(ast, target=TARGET, options=FLAGS)
        isa = obj.asm["amdgcn"]
        assert int(re.search(r"\.amdhsa_kernarg_size\s+(\d+)", isa)[1]) == 32
        assert obj.metadata.shared == 0 and obj.metadata.num_warps == 4
        assert obj.metadata.profile_scratch_size == getattr(obj.metadata, "global_scratch_size", 0) == 0
        code = obj.asm["hsaco"]
        (out / "round.hsaco").write_bytes(code)
        (out / "round.s").write_text(isa)
        receipt.update(round_block=block, round_sha256=digest(code))
    if plan.output_columns!=n:receipt['physical_output']=plan.output_columns
    if plan.chunk_rows:
        remainder=m%plan.chunk_rows
        assert 0<remainder<m
        tail=build_part(out/'tail',remainder,plan)
        shutil.copyfile(out/'tail/mm_xf32.hsaco',out/'tail.hsaco')
        receipt.update(chunk_rows=plan.chunk_rows,tail_sha=tail['hsaco_sha256'],
                       tail_shared=tail['shared_bytes'],tail_name=tail['kernel_name'])
    (out/'compiled.json').write_text(json.dumps(receipt,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True,
                        help="JSON object mapping M_K_N to a list of variants")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for key, variants in json.loads(args.selection.read_text()).items():
        shape = tuple(map(int, key.split("_")))
        if len(shape) != 3 or not isinstance(variants, list) or not variants:
            raise ValueError(f"Invalid shape/variant list for {key!r}")
        for name in variants:
            plan_for(*shape, name)
            target = args.output / f"build-{key}-{name}"
            if target.exists():
                raise FileExistsError(f"Build already exists: {target}")
            with TemporaryDirectory(dir=args.output) as temporary:
                stage = Path(temporary) / "build"
                build_variant(stage / "compiled", shape, name)
                stage.rename(target)
            print(f"compiled {key} {name}", flush=True)


if __name__ == "__main__":
    main()
