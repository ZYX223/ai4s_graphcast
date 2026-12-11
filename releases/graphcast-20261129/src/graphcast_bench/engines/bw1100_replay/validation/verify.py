"""Verify BW1100 rollout traces, Linear routes and outputs against the frozen H100 reference."""
from collections import Counter
import json
from math import isclose
import os
from pathlib import Path
from statistics import median

from graphcast_bench.delivery.catalog import read
from graphcast_bench.delivery.options import replay_sampling_parser


def projection_counts(cases, variant):
    counts = {case['id']: case['occurrences'] for case in cases}
    if variant in ('mesh16-decoder', 'mesh16-decoder-encoder'):
        # The 16 mesh layers and the decoder project each endpoint once per node.
        counts['327660_1536_512'] -= 16
        counts['327660_512_512'] += 16
        counts['40962_512_512'] += 32
        counts['3114720_1536_512'] -= 1
        counts['3114720_512_512'] += 1
        counts['40962_512_512'] += 1
        counts['1038240_512_512'] += 1
    if variant == 'mesh16-decoder-encoder':
        counts['1618746_1536_512'] -= 1
        counts['1618746_512_512'] += 1
        counts['1038240_512_512'] += 1
        counts['40962_512_512'] += 1
    return counts


def verify_admission(out):
    from verify_full40 import digest

    admission = read(out / 'admission.json')
    assert (out / 'exit-code').read_text().strip() == '0'
    assert not (out / 'resource-interruption.json').exists()
    assert admission['release_sha256'] == digest(Path('/release/release.json')), 'Wrong release at GPU admission'
    assert admission['mode'] == 'exclusive at admission' and not admission['owners']
    samples = [json.loads(line) for line in (out / 'device-samples.jsonl').read_text().splitlines()]
    assert samples and any(sample['processes'] for sample in samples)
    assert all('error' not in sample and all(p['own'] for p in sample['processes']) for sample in samples)
    return admission


def verify_launches(out, probe, run, counts, sampling):
    route = read(out / 'route.json')
    assert route['reference'] == 'h100-earth-tf32-20261103-v1'
    assert route['shapes'] == read(probe / 'routing.json')['merged']
    expected = Counter()
    for shape, variant in route['shapes'].items():
        receipt = read(probe / f'build-{shape}-{variant}/compiled/compiled.json')
        expected[receipt['kernel_name']] += counts[shape]
        if receipt.get('round_block'):
            expected['round_input_kernel'] += counts[shape]
    audit = read(run / 'audit.json')
    assert len(audit) == sampling.repeats * (sampling.warmup_steps + sampling.steps)
    for row in audit:
        assert row['native'] == 0 and row['custom'] == counts
        assert row['stream_rne'] == {'3114720_1536_512': counts['3114720_1536_512']}
    assert len(read(out / 'coverage.json')) == 84
    assert read(out / 'mesh-audit.json')['actual_replacements'] == 16
    return audit, expected


def main(argv=None):
    parser = replay_sampling_parser(__doc__)
    parser.add_argument('steps', type=int)
    sampling = parser.parse_args(argv)
    from graphcast_bench.validation.inference_comparison import check_sha, compare_frames, load_frame, reference_files, frozen_run_path
    from verify_full40 import gpu_time

    steps = sampling.steps
    out = Path('/out')
    probe = Path('/probe')
    run = out / f'steps-{steps}'
    variant = os.environ['GC_VARIANT']
    cases = read(probe / 'cases.json')
    counts = projection_counts(cases, variant)
    admission = verify_admission(out)
    case = dict(read(Path('/release/configs/case.json')), lead_hours=steps * 6)
    prepared = Path('/materials/cases/operational-025deg-13l-b1/v1/prepared-inference')
    for filename, sha in case['assets'].items():
        check_sha(prepared / filename, sha)
    ref_report, refs = reference_files(Path('/reference'), steps)
    assert ref_report['original_case_sha256'] == case['source_case_sha256']
    assert ref_report['data'] == read(prepared / 'manifest.json')
    assert ref_report['mode'] == 'tf32' and ref_report['router_build'] is None
    report = read(run / 'report.json')
    assert report['steps'] == steps and report['pci'] == admission['pci']
    assert [r['round'] for r in report['rounds']] == list(range(1, sampling.repeats + 1))
    audit, expected = verify_launches(out, probe, run, counts, sampling)

    timings = []
    pairs = []
    for result in report['rounds']:
        idx = result['round']
        for label, length in [(f'warm-{idx}', sampling.warmup_steps), (f'round-{idx}', steps)]:
            rows = [row for row in audit if row['label'] == label]
            assert [row['step'] for row in rows] == list(range(1, length + 1))
            if label == f'round-{idx}':
                assert isclose(sum(row['seconds'] for row in rows), result['predictor_seconds'])
        measurement = gpu_time(out, idx, expected, steps)
        assert 0 < measurement['gpu_active_s'] <= result['rollout_seconds']
        timings.append(dict(result, **measurement))
        with load_frame(run / f'prediction-{idx}.nc', case) as candidate:
            for number, path, _ in refs:
                with load_frame(path, case) as reference:
                    metric = compare_frames(candidate, reference, case)
                assert len(metric['layers']) == 78 and metric['internal_under_5_percent']
                pairs.append(dict(bw=idx, h100=number, overall_percent=metric['overall_mean_percent'],
                                  z500_percent=metric['z500_percent']))

    def flops(occurrences):
        return steps * sum(2 * r['archive_rows'] * r['K'] * r['N'] * occurrences[r['id']] for r in cases)

    active = median(r['gpu_active_s'] for r in timings)
    base = flops({r['id']: r['occurrences'] for r in cases})
    own = flops(counts)
    summary = dict(
        variant=variant, steps=steps, pci=admission['pci'], card=admission['card'], rounds=timings,
        logical_linear_per_step=84, triton_gemm_per_step=sum(counts.values()), native_gemm_per_step=0,
        reference='h100-earth-tf32-20261103-v1', accuracy=pairs, all_internal_pass=True,
        max_overall_percent=max(p['overall_percent'] for p in pairs),
        max_z500_percent=max(p['z500_percent'] for p in pairs), gpu_active_s=active,
        predictor_s=median(r['predictor_seconds'] for r in timings),
        rollout_s=median(r['rollout_seconds'] for r in timings),
        fixed_flops=base, own_flops=own, fixed_mfu_percent=100 * base / (active * 170.3936e12),
        own_mfu_percent=100 * own / (active * 170.3936e12),
    )
    if steps == 40:
        h100 = read(Path('/reference/REFERENCE.json'))
        raw = read(frozen_run_path(Path('/reference'), h100['inference']['timing']['path'], 'full40'))
        assert raw['useful_flops_per_40_steps'] == base
        summary['h100_mfu_percent'] = raw['median_mfu_percent']
        summary['relative_fixed_mfu_percent'] = 100 * summary['fixed_mfu_percent'] / raw['median_mfu_percent']
    (out / 'verified.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print({k: v for k, v in summary.items() if k not in ('rounds', 'accuracy')}, flush=True)


if __name__ == '__main__':
    main()
