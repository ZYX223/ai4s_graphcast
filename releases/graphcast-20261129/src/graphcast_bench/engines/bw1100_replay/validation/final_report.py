"""Compare the measured 38-update trajectory with the eight-update estimate."""
import csv
import math


def main():
    from compile_share import analyze
    from evidence_utils import read, root, sha, write
    from graphcast_bench.validation.loss_metrics import aggregate_comparisons
    from graphcast_bench.validation.training_loss import REFERENCE_ID

    schedule = read(root / 'schedule.json')
    stages = [read(root / spec['tag'] / 'verified.json') for spec in schedule]
    card = read(root / 'card.json')
    assert len(stages) == 12 and {stage['pci'] for stage in stages} == {card['pci']}
    rows = [row for stage in stages for row in stage['rows']]
    updates = list(range(1, 39))
    assert [row['update'] for row in rows] == updates
    loss = aggregate_comparisons([stage['comparison'] for stage in stages], expected_updates=updates)
    assert loss['trajectory_verified']

    estimate = read(root / 'result-80.json')
    assert estimate['valid'] and estimate['reference'] == REFERENCE_ID
    reference = root / 'frozen-h100-summary.json'
    assert sha(reference) == '1d85bc10ce1e8f51f45d9d0fe12d3f6c2404a35fe4f59d94e8254a1c181b9cbc'
    h100 = read(reference)
    h100_seconds = h100['gpu_kernel_seconds']
    assert math.isclose(h100_seconds, estimate['h100_full38_active_s']) and h100['completed_updates'] == 38

    # Both platforms use the frozen workload for the relative MFU comparison.
    fixed_flops = estimate['fixed_useful_flops']
    bw_seconds = math.fsum(row['gpu_active_s'] for row in rows)
    bw_mfu = 100 * fixed_flops / (estimate['bw_peak'] * bw_seconds)
    h100_mfu = 100 * fixed_flops / (estimate['h100_peak'] * h100_seconds)
    relative_mfu = bw_mfu / h100_mfu * 100
    estimated_seconds = estimate['estimated_full38_gpu_active_s']
    estimated_mfu = estimate['relative_fixed_workload_mfu_pct']
    worst = max(rows, key=lambda row: row['relative_loss_pct'])
    per_stage = [dict(
        h=stage['horizon'], updates=stage['updates'],
        active_s=sum(row['gpu_active_s'] for row in stage['rows']), peak_gib=stage['peak_gib'],
        trace_sha256=stage['trace_sha256'], report_sha256=stage['report_sha256'],
        checkpoint_sha256=stage['checkpoint_sha256'],
    ) for stage in stages]
    result = dict(
        status='completed', case=estimate['case'], scope=estimate['clock'], reference=REFERENCE_ID,
        updates=len(rows), card=card, fixed_useful_flops=fixed_flops,
        bw_peak_flops_s=estimate['bw_peak'], h100_peak_flops_s=estimate['h100_peak'],
        bw_active_s=bw_seconds, h100_active_s=h100_seconds, estimated_active_s=estimated_seconds,
        actual_minus_estimate_s=bw_seconds - estimated_seconds,
        actual_minus_estimate_percent=100 * (bw_seconds / estimated_seconds - 1),
        bw_mfu_pct=bw_mfu, h100_mfu_pct=h100_mfu, relative_mfu_pct=relative_mfu,
        estimated_relative_mfu_pct=estimated_mfu, actual_minus_estimate_pp=relative_mfu - estimated_mfu,
        relative_target_pct=80, margin_pp=relative_mfu - 80, relative_target_met=relative_mfu >= 80,
        bw_rewritten_mfu_pct=100 * estimate['rewritten_useful_flops'] / (estimate['bw_peak'] * bw_seconds),
        loss_error_pct=loss['loss_error_percent'], loss_5pct_passed=loss['metric_passed'],
        max_relative_loss_pct=worst['relative_loss_pct'], max_relative_loss_update=worst['update'],
        last_update=rows[-1], peak_gib=max(stage['peak_gib'] for stage in stages),
        synchronized_s=math.fsum(row['sync_s'] for row in rows), per_stage=per_stage,
    )
    write(root / 'loss-full38.json', loss)
    with (root / 'updates.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    analyze()
    result['compile_wall_detail'] = 'compile-wall.json'
    write(root / 'full38-result.json', result)
    print({key: value for key, value in result.items() if key != 'per_stage'})


if __name__ == '__main__':
    main()
