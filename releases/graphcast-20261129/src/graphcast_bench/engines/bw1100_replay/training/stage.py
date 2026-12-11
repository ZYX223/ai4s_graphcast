"""Launch one horizon from its predecessor, using a separately verified warm program."""
import sys
from pathlib import Path

from graphcast_bench.delivery.catalog import read
from graphcast_bench.delivery.runtime import build_router
from graphcast_bench.platforms.launch import make_plan, run_plan

def main(tag):
    root = Path('/experiment')
    release = Path('/release')
    spec = next(row for row in read(root/'schedule.json') if row['tag'] == tag)
    h = spec['horizon']
    run = root/tag
    stage = run/'stage'
    case = Path('/materials/cases/operational-025deg-13l-b1/v1')
    paths = dict(assets=str(case/'prepared-inference'), training_data=str(case/'training'),
                 training_graph='/materials/cases/operational-025deg-13l-b1/v1/static-graphs/training',
                 training_router=build_router(release,run/'build'), library_dirs=['/opt/hyhal/lib'])
    config = read(release/'configs/runtime/bw1100.json')
    # This stage already has its resolved fraction, including the h11 override.
    config['training'].update(memory_fraction=spec['memory_fraction'],
                              horizon11_memory_fraction=spec['memory_fraction'])
    previous = root/spec['previous']/'stage/checkpoint.pkl' if spec['previous'] else None
    card = read(root/'card.json')
    plan = make_plan('training',config,paths,str(stage),card['index'],card['pci'],
                     rollout=h,limit=spec['last'],resume=str(previous) if previous else None,warmup_iters=1)
    command = plan['command']
    module_arg = command.index('-m')
    command[module_arg:module_arg+2] = ['/experiment/persistent_worker.py']
    env = plan['environment']
    env['PYTHONPATH'] += ':/experiment:/frozen'
    env.update(MESH_BOUNDARY_SAVE='1', COLD_ARM='buffers',
               COLD_PHASE='load' if h == 12 else 'direct', COLD_EXPORT='/experiment/cache/aot/h12',
               LN_AUDIT=str(stage/'decoder-ln-audit.json'), GC_CACHE_PRIME='0', GC_JAX_CACHE=spec['jax_path'],
               XLA_FLAGTREE_CACHE_DIR='/experiment/cache/flagtree-locked',
               XLA_FLAGTREE_CACHE_NAMESPACE='gc-two-ln-buffers-r1',
               TRITON_CACHE_DIR=str(stage/'tmp/triton-cache'), XDG_CACHE_HOME=str(stage/'tmp/xdg-cache'),
               JAX_EXPLAIN_CACHE_MISSES='1', JAX_DEBUG_LOG_MODULES='jax._src.compiler',
               TF_CPP_VMODULE='gpu_compiler=2,amdgpu_compiler=2,llvm_gpu_backend=1')
    return run_plan(plan)

if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
