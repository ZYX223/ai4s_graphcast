"""Run the BW1100 predictor with frozen inputs, audited Linear routes and H100 references."""
import ctypes
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

PROBE = Path('/probe')
RELEASE = Path('/release')
OUTPUT = Path('/out')
REFERENCE_ID = 'h100-earth-tf32-20261103-v1'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2))


def register_kernels(choices):
    from candidate import compile_handler, register
    from model_libraries import descriptor, digest, inputs

    libraries = {}
    for shape, variant in choices.items():
        m, k, n = map(int, shape.split('_'))
        build = PROBE / ('build-' + shape + '-' + variant) / 'compiled'
        receipt = read(build / 'compiled.json')
        assert receipt['fused_bias'] and receipt['external_rne']
        assert receipt['logical_shapes'] == [[1, m, k], [1, k, n], [1, m, n]]
        meta = descriptor(build, shape, variant)
        folder = OUTPUT / ('shape_' + shape)
        folder.mkdir()
        cache = PROBE / 'model-libraries' / shape / variant
        if (cache / 'build.json').is_file():
            lock = read(cache / 'build.json')
            library = cache / 'linear_ffi.so'
            assert lock['source'] == inputs(PROBE, build, meta) and lock['library_sha'] == digest(library)
        else:
            library = compile_handler(folder, m, k, n, meta)
        libraries[shape] = register(build / 'mm_xf32.hsaco', meta, library)
    return libraries


def install_projection_hooks(variant, layers, cases, choices, traced):
    if choices:
        from model_hook import install
        install(layers, cases, choices, traced)
    expected = {shape: cases[shape]['occurrences'] for shape in choices}
    if variant in ('mesh16-decoder', 'mesh16-decoder-encoder'):
        from projection import install as install_mesh
        from decoder_projection import install as install_decoder

        install_mesh(layers, choices, traced)
        expected['327660_1536_512'] -= 16
        expected['327660_512_512'] += 16
        expected['40962_512_512'] += 32
        install_decoder(layers, choices, traced)
        expected['3114720_1536_512'] -= 1
        expected['3114720_512_512'] += 1
        expected['40962_512_512'] += 1
        expected['1038240_512_512'] += 1
    if variant == 'mesh16-decoder-encoder':
        from encoder_projection import install as install_encoder
        install_encoder(layers, choices, traced)
        expected['1618746_1536_512'] -= 1
        expected['1618746_512_512'] += 1
        expected['1038240_512_512'] += 1
        expected['40962_512_512'] += 1
    assert sum(expected.values()) == (120 if variant == 'mesh16-decoder-encoder' else 118)
    return expected


class LinearAudit:
    """Compare per-step hardware launch counters with the installed model routes."""
    def __init__(self, native, libraries, choices, traced, layers, cases, expected, hook):
        self.native = native
        self.library = native.library
        self.libraries = libraries
        self.choices = choices
        self.traced = traced
        self.layers = layers
        self.cases = cases
        self.expected = expected
        self.hook = hook

    def select(self, *args):
        self.native.select(*args)

    def snapshot(self):
        launches = {s: lib.GcFlagGemsMmLaunchCount() for s, lib in self.libraries.items()}
        rounds = {s: self.libraries[s].GcRoundCount() for s, v in self.choices.items()
                  if v.startswith('stream')}
        return self.native.snapshot(), launches, rounds

    def verify(self, before, mode):
        if not self.choices:
            return self.native.verify(before[0], mode)
        assert set(self.traced) == set(self.layers)
        assert Counter(self.traced.values()) == Counter({s: c['occurrences'] for s, c in self.cases.items()})
        native, custom, rounding = self.snapshot()
        previous, old_custom, old_rounding = before
        counts = {s: custom[s] - old_custom[s] for s in self.choices}
        assert counts == self.expected, (counts, self.expected)
        round_counts = {s: total - old_rounding[s] for s, total in rounding.items()}
        assert all(counts[s] == calls for s, calls in round_counts.items())
        remaining = [name for name, shape in self.traced.items() if shape not in self.choices]
        assert native[0] - previous[0] == native[1] - previous[1] == len(remaining)
        for bit, (now, old) in enumerate(zip(native[2], previous[2])):
            assert now - old == sum(self.layers[name]['bit'] == bit for name in remaining)
        assert native[3] - previous[3] == sum(name in self.hook.targets for name in remaining)
        assert self.library.graphcast_stage_unknown() == 0
        return dict(native=len(remaining), custom=counts, stream_rne=round_counts)


def check_compiled_routes(apply, sample, run, variant, audit):
    from candidate import TARGET
    hlo = apply.lower(**sample).compile().as_text()
    (run / 'optimized.hlo').write_text(hlo)
    for shape, calls in audit.expected.items():
        assert ((TARGET + '_shape_' + shape) in hlo) == bool(calls), (shape, calls)
    if variant in ('mesh16-decoder', 'mesh16-decoder-encoder'):
        from projection import target_names
        assert target_names == {name for name, shape in audit.traced.items() if shape == '327660_1536_512'}


def run_round(execution, data, steps, number, run, variant, sampling):
    import jax
    from graphcast_bench.inference.reporting import save_prediction
    from graphcast_bench.metrics import compare
    from graphcast_bench.validation.inference_comparison import load_frame

    warm = execution.run_rollout('rne_xf32', f'warm-{number}', sampling.warmup_steps,
                                 round_id=number, repeats=sampling.repeats, warmup=True)
    audit = execution.router
    audit.hook.verify_traced()
    if number == 1:
        check_compiled_routes(execution.apply, warm.first_inputs, run, variant, audit)
    del warm
    # Only the independent forecast belongs inside the GPU trace.
    label = f'round-{number}'
    with jax.profiler.trace(str(OUTPUT / 'traces' / label)):
        with jax.profiler.TraceAnnotation('graphcast-inference-' + label):
            result = execution.run_rollout('rne_xf32', label, steps, round_id=number, repeats=sampling.repeats)
    outfile = run / f'prediction-{number}.nc'
    save_prediction(outfile, result.final_prediction, data.target)
    if steps == 1:
        ref = Path('/reference/inference/single/run/round2-tf32/prediction.nc')
    else:
        ref = Path(f'/reference/inference/full40/run/round{number}-tf32/prediction.nc')
    case = dict(read(RELEASE / 'configs/case.json'), lead_hours=steps * 6)
    with load_frame(outfile, case) as prediction, load_frame(ref, case) as reference:
        metric = compare(prediction, reference, case=case)
    write(run / f'accuracy-{number}.json', dict(metric, reference=REFERENCE_ID,
                                                reference_path=str(ref), lead_hours=steps * 6))
    assert metric['metrics_within_limits'], (metric['overall_mean_percent'], metric['z500_percent'])
    return dict(round=number, predictor_seconds=sum(result.step_seconds), rollout_seconds=result.wall_seconds,
                overall_percent=metric['overall_mean_percent'], z500_percent=metric['z500_percent'], reference=str(ref))


def main(argv=None):
    from graphcast_bench.delivery.options import replay_sampling_parser
    parser = replay_sampling_parser(__doc__)
    parser.add_argument('stage')
    parser.add_argument('strategy')
    parser.add_argument('step_list')
    sampling = parser.parse_args(argv)

    import jax
    from graphcast_bench.inference.runner import load_inputs, prepare_targets, build_model
    from graphcast_bench.inference.rollout import RolloutRunner
    from graphcast_bench.model import reference_graph
    from graphcast_bench.optimizations.inference import regular3, layernorm, mesh
    from graphcast_bench.platforms.inference_router import CandidateRouter
    from graphcast_bench.platforms.runtime import check_runtime
    from model_libraries import digest
    from one_case import check_device

    strategy = sampling.strategy
    schedule = [int(value) for value in sampling.step_list.split(',')]
    variant = os.environ['GC_VARIANT']
    data_root = Path('/materials/cases/operational-025deg-13l-b1/v1/prepared-inference')
    graph = Path('/materials/cases/operational-025deg-13l-b1/v1/static-graphs/inference')
    layers = {r['module']: r for r in read(RELEASE / 'kernels/xf32_rne/weights.json')['layers']}
    cases = {case['id']: case for case in read(PROBE / 'cases.json')}
    assert len(layers) == 84 and len(cases) == 15
    config = read(RELEASE / 'configs/runtime/bw1100.json')
    pci = check_device()
    check_runtime(config)
    assert os.environ['XLA_MODE'] == 'fl_only' and jax.default_backend() in ('gpu', 'rocm')
    assert not jax.config.jax_enable_x64

    reference_graph.install(graph, config['inference']['reference_graph_sha256'], OUTPUT / 'graph.jsonl')
    regular3.install()
    layernorm.install(include_regular3=False)
    mesh.install()
    native = CandidateRouter(PROBE / 'unified/native/libxf32_rne_router.so')
    route_file = PROBE / ('routing-decoder.json' if strategy == 'decoder' else 'routing.json')
    choices = read(route_file)[strategy]
    write(OUTPUT / 'route.json', dict(strategy=strategy, shapes=choices, routing_sha256=digest(route_file),
                                      reference=REFERENCE_ID))
    libraries = register_kernels(choices)
    traced = {}
    expected = install_projection_hooks(variant, layers, cases, choices, traced)

    data = load_inputs(SimpleNamespace(data=data_root, steps=max(schedule), warmup_steps=sampling.warmup_steps))
    targets = prepare_targets(data)
    model = build_model(data_root)
    params = jax.device_put(model.params)
    apply = jax.jit(lambda rng, inputs, targets_template, forcings:
                    model.predict.apply(params, {}, rng, inputs, targets_template, forcings)[0])
    audit = LinearAudit(native, libraries, choices, traced, layers, cases, expected, model.hook)
    execution = RolloutRunner(apply, data.inputs, targets, data.forcings, audit,
                              ctypes.CDLL('libamdhip64.so').hipDeviceSynchronize)
    for steps in schedule:
        run = OUTPUT / f'steps-{steps}'
        run.mkdir()
        report = dict(strategy=strategy, pci=pci, steps=steps, rounds=[])
        with jax.default_matmul_precision('tensorfloat32'):
            for number in range(1, sampling.repeats + 1):
                row = run_round(execution, data, steps, number, run, variant, sampling)
                report['rounds'].append(row)
                write(run / 'report.json', report)
                write(run / 'audit.json', execution.step_audit)
                print(row, flush=True)
        print('model completed', strategy, steps)
    layernorm.save_audit(OUTPUT / 'layernorm-audit.json')
    mesh.save_audit(OUTPUT / 'mesh-audit.json')
    write(OUTPUT / 'coverage.json', traced)


if __name__ == '__main__':
    main()
