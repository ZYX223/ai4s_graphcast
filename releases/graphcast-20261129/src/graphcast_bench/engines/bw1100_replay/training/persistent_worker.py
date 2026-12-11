"""Run one BW1100 training horizon with the frozen cache and model optimizations."""
import json
import os
import time
from pathlib import Path


def install_cache_checks(stage, pinned):
    import jax
    from jax._src import compilation_cache, compiler

    original_update = jax.config.update
    original_lookup = compilation_cache.get_executable_and_time
    original_compile = compiler.backend_compile

    def configure(name, value):
        if name == 'jax_compilation_cache_dir':
            assert value == str(stage / 'cache') and pinned.is_dir()
            value = str(pinned)
        return original_update(name, value)

    def record_lookup(key, *args, **kwargs):
        start = time.monotonic()
        result = original_lookup(key, *args, **kwargs)
        if key.startswith('jit_loss_apply-'):
            receipt = dict(key=key, start=start, end=time.monotonic(), hit=result[0] is not None)
            (stage / 'jax-lookup.json').write_text(json.dumps(receipt))
        return result

    def require_cached_gradient(client, module, *args, **kwargs):
        name = str(module.operation.attributes['sym_name'])
        if 'jit_loss_apply' in name and os.environ['GC_CACHE_PRIME'] == '0':
            raise ValueError('Gradient executable did not come from its prepared cache')
        return original_compile(client, module, *args, **kwargs)

    jax.config.update = configure
    compilation_cache.get_executable_and_time = record_lookup
    compiler.backend_compile = require_cached_gradient


def install_training_policy(output, candidate):
    from graphcast_bench.training import entry, runner
    import mesh_two_endpoint_projection
    import receiver_cross_projection

    if os.environ['MESH_BOUNDARY_SAVE'] == '1':
        import boundary_routes as routes
        from midpoint import install_boundary
        install_boundary(output)
    else:
        import hybrid_worker as routes

    routes.original_install = entry.install_remat
    routes.install_routes(output, candidate)
    mesh_two_endpoint_projection.install(output)
    receiver_cross_projection.install()

    original_diagnostics = runner.record_update_diagnostics

    def record_diagnostics(row, params, grads, previous_flat, args, context):
        final = original_diagnostics(row, params, grads, previous_flat, args, context)
        # These copies run after the measured train-update interval.
        runner.np.save(output / ('grad-%02d.npy' % row['update']),
                       runner.flatten(runner.tree_numpy(grads)), allow_pickle=False)
        runner.np.save(output / ('delta-%02d.npy' % row['update']), final - previous_flat,
                       allow_pickle=False)
        return final

    runner.record_update_diagnostics = record_diagnostics


def main():
    from graphcast_bench.training import entry
    from cold_worker import install_gradient_compiler

    stage = Path(os.environ['LN_AUDIT']).parent
    install_cache_checks(stage, Path(os.environ['GC_JAX_CACHE']))
    install_gradient_compiler(stage)
    from second_edge_ln import install as install_decoder_layernorms
    install_decoder_layernorms()
    # The entry installs the model policy after geometry and before RNE lowering.
    entry.main(install_policy=install_training_policy)


if __name__ == '__main__':
    main()
