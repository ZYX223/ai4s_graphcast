"""Audit imports and precision, then run the frozen model without timing hooks."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys

p = argparse.ArgumentParser()
p.add_argument('--plan', required=True, type=Path)
a = p.parse_args()
plan = json.loads(a.plan.read_text())
out = Path(plan['output_dir'])
import torch
import torch_npu
sys.path.insert(0, str(Path(plan['model']) / 'src'))
from graphcast_compat import backend
backend._activate_flaggems_source_root()
import flag_gems
source = Path(plan['new_source']).resolve()
assert Path(flag_gems.__file__).resolve() == source / 'src/flag_gems/__init__.py'
receipts = {}
expected = dict(plan['expected_operator_sha256'], layer_norm_backward=plan['expected_ln_sha'])
for name, digest in expected.items():
    path = Path(inspect.getsourcefile(inspect.unwrap(getattr(flag_gems, name)))).resolve()
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.is_relative_to(source) and actual == digest, (name, path, actual, digest)
    receipts[name] = dict(path=str(path), sha256=actual)
(out / 'import-receipt.json').write_text(json.dumps(dict(
    file=flag_gems.__file__, operators=receipts, torch=torch.__version__,
    torch_npu=torch_npu.__version__, visibility=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),
    backend=plan['backend'], observer=plan['observer']), indent=2))
sys.argv = plan['command'][6:]
probe = None
if plan.get('copy_probe'):
    from copy_trace import CopyTrace
    probe = CopyTrace(torch,flag_gems).install()
router = None
if plan.get('clip_routing'):
    from coverage_extension_npu import ClipRouting
    router = ClipRouting(torch,flag_gems).install()
project = None
if plan.get('project_routes'):
    from project_routes_v13 import ProjectRoutes
    project = ProjectRoutes(torch,flag_gems).install()
from diagnostic_rollout import bind
close_schedule = bind(plan)
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
finally:
    close_schedule()
    if probe is not None:
        probe.close()
        (out/'copy-metadata.json').write_text(json.dumps(list(probe.records.values()),indent=2))
    if project is not None:
        project.close()
        (out/'project-routing.json').write_text(json.dumps(project.record(),indent=2))
    if router is not None:
        router.close()
        (out/'clip-routing.json').write_text(json.dumps(router.record(),indent=2))
    import importlib
    zero = importlib.import_module(flag_gems.zeros.__module__)
    (out/'zero-routing.json').write_text(json.dumps(dict(counts=dict(getattr(zero,'COUNTS',{})),source=str(Path(zero.__file__).resolve())),indent=2))
    from flag_gems.runtime.backend._ascend.ops import nonmatrix_v13 as fast
    (out/'nonmatrix-routing.json').write_text(json.dumps(dict(enabled=sorted(fast._ENABLED),retained=sorted(fast._RETAINED),counts=dict(fast.COUNTS)),indent=2))
    from flag_gems.runtime.backend._ascend.ops import broadcast_v14 as broadcast
    (out/'broadcast-routing.json').write_text(json.dumps(dict(counts=dict(broadcast.COUNTS)),indent=2))
    actual = {}
    model = Path(plan['model']).resolve()
    for name, module in list(sys.modules.items()):
        file = getattr(module, '__file__', None)
        if not file:
            continue
        path = Path(file).resolve()
        if path.is_file() and path.is_relative_to(model):
            actual[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out / 'actual-model-imports.json').write_text(json.dumps(actual, indent=2))
    fusion=sys.modules.get('graphcast_compat.graph_index_fusion_v10')
    if fusion is not None:
        path=Path(fusion.__file__).resolve()
        (out/'graph-fusion-runtime.json').write_text(json.dumps(dict(source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),plan_stats=dict(fusion._PLAN_STATS),gather_stats=dict(fusion._GATHER_STATS)),indent=2))
    feedback = sys.modules.get('graphcast_compat.feedback_fusion')
    if feedback is not None:
        path = Path(feedback.__file__).resolve()
        (out/'feedback-runtime.json').write_text(json.dumps(dict(source=str(path),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), stats=dict(feedback._FEEDBACK_STATS)), indent=2))
    precision = dict(npu_matmul_allow_hf32=bool(torch.npu.matmul.allow_hf32),
                     npu_conv_allow_hf32=bool(torch.npu.conv.allow_hf32))
    (out / 'exit-precision.json').write_text(json.dumps(dict(
        precision=precision, stage='after_training', observer=plan['observer']), indent=2))
    assert all(precision.values()), precision
