"""Rank-local routing adapter around the verified index-only training worker."""

import argparse
import json
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root, out = Path(__file__).resolve().parent, Path(plan['output_dir'])
    sys.path.insert(0, str(Path(plan['model']) / 'src'))
    import torch_npu  # noqa: F401
    from graphcast_compat import backend

    backend._activate_flaggems_source_root()
    import flag_gems
    from hybrid_mm_routing_r2 import HybridMatrixRouting

    assert Path(flag_gems.__file__).resolve() == Path(plan['new_source']) / 'src/flag_gems/__init__.py'
    router = None
    if plan['matrix_policy'] == 'hybrid':
        router = HybridMatrixRouting(flag_gems, plan['matrix_method']).install()
    try:
        runpy.run_path(str(root / 'training_worker_v15.py'), run_name='__main__')
    finally:
        receipt = dict(method='all-flaggems-default', route_counts={}, native_cases={})
        if router is not None:
            try:
                receipt = router.record()
            finally:
                router.close()
        (out / 'hybrid-matrix-routing.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
