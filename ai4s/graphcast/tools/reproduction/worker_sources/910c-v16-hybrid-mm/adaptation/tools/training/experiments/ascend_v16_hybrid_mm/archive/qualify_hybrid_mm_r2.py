"""Qualify the exact Native/Gems default routes on one exclusively locked 910C chip."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter


def rel_error(torch, actual, reference, *, match_stride=False):
    assert actual.shape == reference.shape and actual.dtype == reference.dtype
    assert actual.device == reference.device
    if match_stride:
        assert actual.stride() == reference.stride()
    numerator = torch.linalg.vector_norm(actual - reference)
    denominator = torch.linalg.vector_norm(reference).clamp_min(1e-20)
    return (numerator / denominator).item()


def synchronized_ms(torch, fn):
    samples = []
    with torch.no_grad():
        for _ in range(3):
            fn()
        for _ in range(3):
            torch.npu.synchronize()
            start = perf_counter()
            for _ in range(5):
                fn()
            torch.npu.synchronize()
            samples.append((perf_counter() - start) * 200)
    return samples


def record_kernel_names(torch, torch_npu, fn, out):
    api = torch_npu.profiler
    config = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level0)
    with torch.no_grad(), api.profile(
        activities=[api.ProfilerActivity.CPU, api.ProfilerActivity.NPU],
        schedule=api.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=api.tensorboard_trace_handler(str(out)), experimental_config=config,
    ) as profile:
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        profile.step()
    csv_paths = list(out.rglob('kernel_details.csv'))
    assert len(csv_paths) == 1, csv_paths
    with csv_paths[0].open() as handle:
        kernels = list(csv.DictReader(handle))
    names = sorted({row['Name'] for row in kernels})
    assert names, csv_paths
    return names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', required=True)
    p.add_argument('--method', choices=['native-out', 'native-functional'])
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    template = json.loads((root / 'V15_TRAINING_TEMPLATE.json').read_text())
    source = Path(template['new_source']).resolve()
    sys.path.insert(0, str(source / 'src'))
    import torch
    import torch_npu
    import flag_gems
    from hybrid_mm_routing_r2 import ADDMM_CASES, MM_CASES, HybridMatrixRouting, OPS, eligible

    out = root / 'operator' / args.label
    out.mkdir(parents=True, exist_ok=False)
    assert Path(flag_gems.__file__).resolve() == source / 'src/flag_gems/__init__.py'
    import inspect
    for op_name in OPS:
        fn = inspect.unwrap(getattr(flag_gems, op_name))
        path = Path(inspect.getsourcefile(fn)).resolve()
        assert path.is_relative_to(source)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == template['expected_operator_sha256'][op_name]
    torch.npu.set_device(0)
    torch.npu.set_op_timeout_ms(20000)
    torch.npu.matmul.allow_hf32 = True
    torch.manual_seed(27)
    torch.npu.manual_seed(27)
    method = args.method or ('native-functional' if callable(getattr(torch.library, 'get_kernel', None)) else 'native-out')
    (out / 'probe.json').write_text(json.dumps(dict(method=method, torch=torch.__version__,
                                                     torch_npu=torch_npu.__version__, source=str(source)), indent=2))
    rows = []
    for name, cases in (('mm', MM_CASES), ('addmm', ADDMM_CASES)):
        for m, k, n in sorted(cases):
            case = f'{name}-{m}-{k}-{n}'
            a = torch.randn((m, k), device='npu', requires_grad=True)
            b = torch.randn((k, n) if name == 'mm' else (n, k), device='npu')
            b = (b if name == 'mm' else b.t()).requires_grad_(True)
            bias = torch.randn(n, device='npu', requires_grad=True) if name == 'addmm' else None
            inputs = (a, b) if bias is None else (bias, a, b)
            fn = lambda: OPS[name].default(*inputs)
            assert eligible(a, b, bias) == (m, k, n)
            profiler_probe = (m == 327660)
            kernels = {}
            native_samples = synchronized_ms(torch, fn)
            ref = fn()
            upstream_grad = torch.randn_like(ref)
            ref_grads = torch.autograd.grad(ref, inputs, upstream_grad)
            if profiler_probe:
                kernels['native_default'] = record_kernel_names(torch, torch_npu, fn, out / case / 'native-default')
            with flag_gems.use_gems(include=['mm', 'addmm']):
                gems_samples = synchronized_ms(torch, fn)
                if profiler_probe:
                    kernels['flaggems_default'] = record_kernel_names(torch, torch_npu, fn, out / case / 'flaggems')
            router = HybridMatrixRouting(flag_gems, method).install()
            try:
                with flag_gems.use_gems(include=['mm', 'addmm']):
                    hybrid_samples = synchronized_ms(torch, fn)
                    got = fn()
                    assert type(got.grad_fn) is type(ref.grad_fn) and got.grad_fn is not None
                    got_grads = torch.autograd.grad(got, inputs, upstream_grad)
                    out_error = rel_error(torch, got, ref, match_stride=True)
                    grad_errors = [rel_error(torch, x, y) for x, y in zip(got_grads, ref_grads)]
                    if profiler_probe:
                        kernels['mixed_default'] = record_kernel_names(torch, torch_npu, fn, out / case / 'mixed')
                    receipt = router.record()
            finally:
                router.close()
            row = dict(name=name, mnk=[m, n, k], mkn=[m, k, n], native_ms=median(native_samples),
                       candidate_gems_ms=median(gems_samples), hybrid_ms=median(hybrid_samples),
                       timings_ms=dict(native=native_samples, gems=gems_samples, mixed=hybrid_samples),
                       output_relative_l2=out_error, gradient_relative_l2=grad_errors,
                       kernels=kernels, routing=receipt)
            rows.append(row)
            (out / 'qualification.json').write_text(json.dumps(dict(method=method, rows=rows), indent=2))
            print('HYBRID_CASE', case, {key: row[key] for key in (
                'native_ms', 'candidate_gems_ms', 'hybrid_ms', 'output_relative_l2', 'gradient_relative_l2', 'kernels')},
                flush=True)
            assert out_error <= 1e-3 and all(error <= 2e-3 for error in grad_errors), row
            assert receipt['native_cases'].get(f'{name}:{m}x{k}x{n}', 0) >= 19, receipt
            if profiler_probe:
                # Allocation/format helper names can vary. The native matrix
                # compute kernel must appear in both Native and selected runs.
                common = set(kernels['native_default']) & set(kernels['mixed_default'])
                assert any('matmul' in x.lower() or 'gemm' in x.lower() for x in common), kernels
                assert set(kernels['flaggems_default']).isdisjoint(common), kernels
            del ref, got, upstream_grad, ref_grads, got_grads, inputs, a, b, bias
    (out / 'done.json').write_text(json.dumps(dict(method=method, qualified=len(rows)), indent=2))


if __name__ == '__main__':
    main()
