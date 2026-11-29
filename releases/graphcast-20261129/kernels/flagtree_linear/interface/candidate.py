"""Build and register one audited HIP module for the compiled Linear plan."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess

import haiku as hk
import jax
import jax.numpy as jnp

from linear_call import TARGET, linear
from linear_plan import plan_for


def compile_handler(run, m, k, n, receipt):
    plan=plan_for(m,k,n,receipt["plan"]["name"])
    if json.loads(json.dumps(plan._asdict())) != receipt["plan"]:
        raise ValueError("FFI dimensions differ from the compiled plan")
    rocm=Path(os.environ["ROCM_PATH"])
    library=run/"linear_ffi.so"
    source="slab_ffi.cpp" if plan.chunk_rows else "linear_ffi.cpp"
    definitions=dict(GC_ROWS=m,GC_DEPTH=k,GC_COLS=plan.output_columns,
                     GC_PHYSICAL_K=plan.physical_k,GC_PHYSICAL_N=plan.weight_columns,
                     GC_TILE_M=plan.tile[0],GC_TILE_N=plan.tile[1],GC_CHUNK_ROWS=plan.chunk_rows,
                     GC_ROUND_BLOCK=receipt.get("round_block",0),GC_WARPS=receipt['num_warps'],GC_ALIGNMENT=16,GC_FUSED_BIAS=1,
                     GC_ENV_PREFIX='"GC_'+receipt["variant"].upper()+'_"',GC_NT=0,GC_BAND=0)
    subprocess.run(["g++","-O2","-std=c++17","-shared","-fPIC","-D__HIP_PLATFORM_AMD__",
                    *[f"-D{key}={value}" for key,value in definitions.items()],
                    "-I"+jax.ffi.include_dir(),"-I"+str(rocm/"include"),str(Path(__file__).with_name(source)),
                    "-L"+str(rocm/"lib"),"-lamdhip64","-o",str(library)],check=True)
    return library


def register(hsaco, receipt, library):
    prefix="GC_"+receipt['variant'].upper()+"_"
    if hashlib.sha256(hsaco.read_bytes()).hexdigest()!=receipt['hsaco_sha256']:
        raise ValueError("Kernel checksum mismatch")
    entries=dict(HSACO=hsaco,KERNEL=receipt['kernel_name'],SHARED_BYTES=receipt['shared_bytes'],
                 SCRATCH_ARG_COUNT=receipt['scratch_arg_count'])
    if receipt.get('chunk_rows'):
        tail=hsaco.with_name('tail.hsaco')
        if hashlib.sha256(tail.read_bytes()).hexdigest()!=receipt['tail_sha']:
            raise ValueError("Last row chunk kernel checksum mismatch")
        entries.update(TAIL_HSACO=tail,TAIL_KERNEL=receipt['tail_name'],TAIL_SHARED=receipt['tail_shared'])
    for key,value in entries.items():
        os.environ[prefix+key]=str(value)
    lib=ctypes.CDLL(str(library),mode=ctypes.RTLD_LOCAL)
    jax.ffi.register_ffi_target(TARGET+'_'+receipt['variant'],jax.ffi.pycapsule(lib.GcFlagGemsMmMatmul),platform='ROCM',api_version=1)
    lib.GcFlagGemsMmLaunchCount.restype=ctypes.c_uint64
    if "round_block" in receipt:
        path = hsaco.with_name("round.hsaco")
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["round_sha256"]:
            raise ValueError("RNE binary checksum mismatch")
        lib.GcLoadRound.argtypes = [ctypes.c_char_p]
        if lib.GcLoadRound(str(path).encode()) != 0:
            raise RuntimeError("Unable to load the RNE kernel")
        lib.GcRoundCount.restype = ctypes.c_uint64
        jax.ffi.register_ffi_target(TARGET+"_"+receipt["variant"]+"_round",
                                    jax.ffi.pycapsule(lib.GcRound), platform="ROCM", api_version=1)
    return lib


def selected_linear(layer,m,k,n,variant):
    plan=plan_for(m,k,n,variant)

    def intercept(next_f,args,kwargs,context):
        module=context.module
        if not (isinstance(module,hk.Linear) and context.method_name=='__call__' and module.module_name==layer):
            return next_f(*args,**kwargs)
        x=args[0] if args else kwargs['inputs']
        w=hk.get_parameter('w',(k,n),jnp.float32)
        b=hk.get_parameter('b',(n,),jnp.float32)
        return linear(x,w,b,plan,TARGET+'_'+variant)

    @hk.without_apply_rng
    @hk.transform
    def forward(x):
        with hk.intercept_methods(intercept):
            return hk.Linear(n,name=hk.force_name(layer))(x)

    return lambda x,w,b: forward.apply({layer:{'w':w,'b':b}},x)
