"""Use the native post-AD rocBLAS path except for entries in route.json."""
import json
from contextlib import contextmanager
from functools import wraps, partial
from pathlib import Path

from graphcast_bench.training import entry

ROOT = Path('/experiment')
FROZEN = Path('/frozen')


def read(path):
    return json.loads(path.read_text())


def install_routes(output, candidate):
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from graphcast_bench.model import remat
    from graphcast_bench.training import runner
    from candidate import register
    from linear_call import linear, TARGET
    from linear_plan import plan_for
    from model_libraries import descriptor, digest, inputs
    from plans import descriptors
    from products import Products

    original_install(output, candidate)
    policy = read(ROOT / 'route.json')
    variants = read(FROZEN / 'routing.json')['merged']
    allowed = {r['module'] for r in read(Path('/release/kernels/xf32_rne/weights.json'))['layers']}
    products = Products()
    handles = {}
    operations = {}
    gradient_shapes = {}

    def make_operation(shape, roles):
        m, k, n = map(int, shape.split('_'))
        dx, dw = descriptors(m, k, n)
        gradient_shapes[dw.tag] = shape
        if 'forward' in roles:
            variant = variants[shape]
            compiled = FROZEN / f'build-{shape}-{variant}/compiled'
            meta = descriptor(compiled, shape, variant)
            directory = FROZEN / 'model-libraries' / shape / variant
            library = directory / 'linear_ffi.so'
            proof = read(directory / 'build.json')
            assert proof['source'] == inputs(FROZEN, compiled, meta) and proof['library_sha'] == digest(library)
            handles[shape] = register(compiled / 'mm_xf32.hsaco', meta, library)
            forward = partial(linear, plan=plan_for(m, k, n, variant), target=f'{TARGET}_shape_{shape}')
        else:
            def forward(x, w, bias):
                return jnp.dot(x, w) + bias

        op = jax.custom_vjp(forward)

        def save(x, w, bias):
            return forward(x, w, bias), (x, w)

        def backward(saved, dy):
            x, w = saved
            gy = dy.reshape(m, n)
            # The release post-AD lowering inserts RNE on both operands of this dot.
            gx = jax.lax.dot_general(gy, w, (((1,), (1,)), ((), ())))
            with jax.named_scope('np92_dw'):
                gw = products(dw, x.reshape(m, k), gy)
            return gx.reshape(x.shape), gw, jnp.sum(gy, axis=0)

        op.defvjp(save, backward)
        return op

    for shape, roles in policy.items():
        assert 'dW' in roles and set(roles) <= {'forward', 'dW'}
        operations[shape] = make_operation(shape, roles)

    def intercept(next_f, args, kwargs, context):
        mod = context.module
        if not (isinstance(mod, hk.Linear) and context.method_name == '__call__' and mod.module_name in allowed):
            return next_f(*args, **kwargs)
        x = args[0] if args else kwargs['inputs']
        m, batch, k = x.shape
        n = mod.output_size
        key = f'{m}_{k}_{n}'
        if key not in operations:
            return next_f(*args, **kwargs)
        assert batch == 1 and x.dtype == jnp.float32 and mod.with_bias
        w = hk.get_parameter('w', (k, n), jnp.float32)
        bias = hk.get_parameter('b', (n,), jnp.float32)
        return operations[key](x, w, bias)

    original_remat = remat.rematerialize

    @contextmanager
    def with_routes():
        with original_remat() as coverage, hk.intercept_methods(intercept):
            yield coverage
    remat.rematerialize = with_routes

    def snapshot():
        counts = {'forward/' + s: lib.GcFlagGemsMmLaunchCount() for s, lib in handles.items()}
        for tag, s in gradient_shapes.items():
            for symbol in ('training_gemm', 'sum_partials'):
                idx = products.ids[(tag, symbol)]
                counts[symbol + '/' + s] = products.lib.LaunchCount(idx)
        return counts

    original_update = runner.run_update
    expected = read(ROOT / 'expected.json')

    @wraps(original_update)
    def checked_update(spec, *args, **kwargs):
        before = snapshot()
        result = original_update(spec, *args, **kwargs)
        row = kwargs['report']['rows'][-1]
        calls = {key: val - before[key] for key, val in snapshot().items()}
        actual = {key.replace('training_gemm/', 'dW/'): val for key, val in calls.items()
                  if not key.startswith('sum_partials/')}
        want = expected[str(spec['rollout'])]
        audit = dict(calls=calls, logical=actual, native=row['gemm'], expected=want)
        (output / ('hybrid-update-%02d.json' % spec['update'])).write_text(json.dumps(audit, indent=2))
        assert actual.keys() == want['triton'].keys(), audit
        assert all(actual[k] == want['triton'][k] for k in actual if k.startswith('dW/')), audit
        assert row['gemm']['rounded'] == row['gemm']['calls'] > 0, audit
        # Verify all per-role/shape counters including forwards against the independent
        # physical-stream/HLO attribution after XSpace is flushed.

        assert all(calls['sum_partials/' + s] == actual['dW/' + s] for s in policy), audit
        return result
    runner.run_update = checked_update


if __name__ == '__main__':
    original_install = entry.install_remat
    entry.install_remat = install_routes
    entry.main()
