"""Compile with room for vendor autotuning, then load that program for the paired run."""
import hashlib
import time
import io
import numpy as np
import json
import os
from pathlib import Path

import jax
from jax.experimental import serialize_executable as serial
from graphcast_bench.training import runner

mode = os.environ['COLD_PHASE']
directory = Path(os.environ['COLD_EXPORT'])
# Frozen export identity in the h12 receipt, retained across launcher refactors.
worker = 'second_edge_worker'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def compile_gradient(original, *args, **kwargs):
    compile_default = jax.stages.Lowered.compile
    def use_aot(lowered, *compile_args, **compile_kwargs):
        t_call = time.perf_counter()
        if compile_args or compile_kwargs:
            raise ValueError('Unexpected compile options')
        module = lowered.compiler_ir('stablehlo')
        if 'loss_apply' not in str(module.operation.attributes['sym_name']):
            raise ValueError('Expected the h12 loss and gradient program')
        program = module.operation.get_asm(enable_debug_info=False)
        signature = dict(ir_sha=sha(program.encode()),worker=worker,
                         in_tree=str(lowered.in_tree),out_tree=str(lowered.out_tree),
                         platform=jax.devices()[0].platform, jax=jax.__version__)
        artifact=directory/'h12-executable.bin'
        receipt=directory/'h12-executable.json'
        if mode=='export':
            t_compile=time.perf_counter()
            exe=compile_default(lowered)
            t_ready=time.perf_counter()
            data,i,o=serial.serialize(exe)
            assert (i,o)==(lowered.in_tree,lowered.out_tree)
            artifact.write_bytes(data)
            receipt.write_text(json.dumps(dict(signature,bytes_sha=sha(data)),indent=2))
            t_done=time.perf_counter()
            (kwargs['output']/'aot-export-timing.json').write_text(json.dumps(dict(
                signature_s=t_compile-t_call, serialize_and_write_s=t_done-t_ready,
                lower_compile_call_s=t_ready-t_compile, bytes=len(data))))
            return exe
        t_signature = time.perf_counter()
        expected=json.loads(receipt.read_text())
        data=artifact.read_bytes()
        if expected != dict(signature,bytes_sha=sha(data)):
            (kwargs['output']/'aot-mismatch.json').write_text(json.dumps(signature,indent=2))
            raise ValueError('Current h12 GraphCast signature differs from compiled artifact')
        # xarray cannot rebuild a Variable from a bare JAX ArgInfo leaf. Lowering
        # already built the correctly shaped xarray metadata; reuse it after
        # checking every serialized leaf and the complete StableHLO signature.
        t_read = time.perf_counter()
        native_seconds=[]
        class TimedUnpickler(serial._JaxPjrtUnpickler):
            def persistent_load(self, pid):
                if pid[0] != 'exec':
                    return super().persistent_load(pid)
                t0=time.monotonic()
                executable=super().persistent_load(pid)
                native_seconds.append([t0, time.monotonic()])
                return executable
        unloaded, saved_leaves, no_kwargs = TimedUnpickler(
            io.BytesIO(data), jax.devices()[0].client).load()
        live_leaves, live_tree = jax.tree_util.tree_flatten(lowered.args_info)
        if live_tree != lowered.in_tree or len(live_leaves) != len(saved_leaves):
            raise ValueError('AOT argument structure changed')
        if not all(np.array_equal(old, new) for old, new in zip(saved_leaves, live_leaves)):
            raise ValueError('AOT argument leaves changed')
        t_unpack = time.perf_counter()
        exe=jax.stages.Compiled(unloaded.load(), lowered.args_info, lowered.out_tree,
                                no_kwargs=no_kwargs)
        t_loaded = time.perf_counter()
        (kwargs['output']/'aot-timing.json').write_text(json.dumps(dict(
            native_deserialize_intervals=native_seconds, signature_s=t_signature-t_call, read_and_hash_s=t_read-t_signature,
            unpickle_and_check_s=t_unpack-t_read, executable_load_s=t_loaded-t_unpack,
            checked_aot_call_s=t_loaded-t_call, invoked_backend_compile=False)))
        (kwargs['output']/'aot-loaded.json').write_text(receipt.read_text())
        return exe
    jax.stages.Lowered.compile=use_aot
    try:
        return original(*args, **kwargs)
    finally:
        jax.stages.Lowered.compile=compile_default
