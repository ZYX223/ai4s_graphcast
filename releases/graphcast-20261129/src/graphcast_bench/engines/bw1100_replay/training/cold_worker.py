"""Install timing around gradient compilation or the verified h12 AOT load."""
from functools import partial
import json
import os
import time
from pathlib import Path


def install_gradient_compiler(stage):
    if os.environ['COLD_ARM'] == 'numa':
        cpu_list = Path('/sys/bus/pci/devices/0000:b3:00.0/local_cpulist').read_text()
        allowed = set()
        for item in cpu_list.strip().split(','):
            bounds = [int(value) for value in item.split('-')]
            allowed.update(range(bounds[0], bounds[-1] + 1))
        os.sched_setaffinity(0, allowed.intersection(os.sched_getaffinity(0)))

    import jax
    from jax._src import compiler
    from graphcast_bench.training import runner

    build = runner._compile_gradient
    if os.environ['COLD_ARM'] == 'buffers':
        from constant_buffers import build
    if os.environ['COLD_PHASE'] in ('export', 'load'):
        from aot_adapter import compile_gradient
        build = partial(compile_gradient, build)

    def measure(*args, **kwargs):
        backend = compiler.backend_compile
        compile_method = jax.stages.Lowered.compile
        info = dict(cpus=len(os.sched_getaffinity(0)), arm=os.environ['COLD_ARM'], backend=[])

        def timed_backend(client, module, *args, **kwargs):
            start = time.monotonic()
            result = backend(client, module, *args, **kwargs)
            info['backend'].append(dict(name=str(module.operation.attributes['sym_name']),
                                        start=start, end=time.monotonic()))
            return result

        def timed_compile(lowered, *args, **kwargs):
            info['lowered_compile_start'] = time.monotonic()
            result = compile_method(lowered, *args, **kwargs)
            info['lowered_compile_end'] = time.monotonic()
            return result

        assert not list((stage / 'cache').glob('jit_loss_apply-*-cache'))
        compiler.backend_compile = timed_backend
        jax.stages.Lowered.compile = timed_compile
        try:
            result = build(*args, **kwargs)
        finally:
            compiler.backend_compile = backend
            jax.stages.Lowered.compile = compile_method
        info['total_s'] = kwargs['report']['compile_seconds']
        (stage / 'cold-timing.json').write_text(json.dumps(info, indent=2))
        return result

    runner._compile_gradient = measure
