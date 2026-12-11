"""Stream one independent 40-step accuracy rollout. The warmup never writes frames."""
from contextlib import contextmanager
import json
from pathlib import Path


@contextmanager
def capture_rollout(folder, targets):
    import numpy as np
    from graphcast import rollout
    from graphcast_bench.inference.reporting import save_prediction

    original = rollout.chunked_prediction_generator
    records = []
    folder.mkdir()

    def recorded(*args, **kwargs):
        stream = original(*args, **kwargs)
        if kwargs['targets_template'].sizes['time'] != 40:
            yield from stream
            return
        if records:
            raise ValueError('Expected one independent trajectory')
        for i, frame in enumerate(stream, 1):
            hours = i * 6
            if not np.array_equal(frame.time.values, [np.timedelta64(hours, 'h')]):
                raise ValueError(f'Unexpected time at step {i}')
            if set(frame.data_vars) != set(targets.data_vars):
                raise ValueError(f'Forecast fields differ at step {i}')
            filename = f'lead-{hours:03d}h.nc'
            temp = folder / (filename + '.tmp')
            digest = save_prediction(temp, frame, targets)
            temp.rename(folder / filename)
            records.append(dict(hours=hours, file=filename, sha256=digest))
            print(f'Accuracy frame {i}/40: +{hours}h', flush=True)
            yield frame

    rollout.chunked_prediction_generator = recorded
    try:
        yield
    finally:
        rollout.chunked_prediction_generator = original
    if len(records) != 40:
        raise ValueError(f'Incomplete accuracy trajectory: {len(records)}/40')
    (folder / 'frames.json').write_text(json.dumps(records, indent=2) + '\n')


def main():
    import argparse
    import os
    import xarray as xr
    p = argparse.ArgumentParser()
    p.add_argument('platform', choices=['h100', 'bw1100'])
    args = p.parse_args()
    data = Path('/materials/cases/operational-025deg-13l-b1/v1/prepared-inference')
    with xr.open_dataset(data / 'assets/target_template.nc') as target, capture_rollout(Path('/out/frames'), target):
        if args.platform == 'bw1100':
            import predictor
            predictor.main(['full40', 'merged', '40', '--warmup-steps', '5', '--repeats', '1'])
        else:
            from graphcast_bench.assets import ROOT
            from graphcast_bench.platforms.context import RuntimeContext
            from graphcast_bench.inference.h100 import runner
            from graphcast_bench.inference.h100.hooks import HookPolicy
            from graphcast_bench.delivery.options import resolve_options
            values = resolve_options('infer', 'h100', {'steps':40, 'repeats':1})['inference']
            ctx = RuntimeContext('inference', 'h100', '/out', json.loads(os.environ['DEVICE_INFO']),
                dict(assets=str(data), inference_engine=str(ROOT/'src/graphcast_bench/engines/operational_h100/inference')),
                dict(recipe='custom', variant='shifted_mesh', inference=values))
            policy = HookPolicy(ctx)
            runner.main(ctx, policy)
            policy.save_audits(ctx.output)


if __name__ == '__main__':
    main()
