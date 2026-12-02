import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "scripts/training/run_training.py"


class HygonDiagnostic(unittest.TestCase):
    def preview(self, mode, *extra):
        return subprocess.run([sys.executable, str(ENTRY), "--mode", mode, "--dry-run",
                               "--recipe", "bw1101-mm-full-store", *extra],
                              text=True, capture_output=True)

    def test_native_dw_is_default_for_all_three_modes(self):
        for mode in ("train", "short8", "coverage"):
            command = [sys.executable, str(ENTRY), "--platform", "bw1101", "--mode", mode, "--dry-run"]
            default = json.loads(subprocess.check_output(command))
            explicit = json.loads(subprocess.check_output([*command, "--recipe", "bw1101-native-dw"]))
            old = json.loads(subprocess.check_output([*command, "--recipe", "bw1101-mm-full-store"]))
            self.assertEqual(default["platform_selection"], explicit["platform_selection"])
            self.assertEqual(default["platform_selection"]["recipe"], "bw1101-native-dw")
            self.assertIn("native_dw", default["platform_selection"]["adapters"])
            self.assertNotIn("native_dw", old["platform_selection"]["adapters"])
            self.assertEqual(default["platform_selection"]["requested_operators"],
                             old["platform_selection"]["requested_operators"])
            route = default["training_profile"]["native_dw"]
            self.assertEqual((route["autograd_node"], route["m"], route["n"], route["k"]),
                             ("AddmmBackward0", 512, 1536, [327660, 131072]))

    def test_short8_uses_hygon_writeback(self):
        p = self.preview("short8")
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["platform"], "hygon")
        self.assertEqual(plan["global_batch_size"], 2)
        self.assertEqual(plan["sampling"]["rollout_budget"], [1, 1, 1, 6, 6, 6, 12, 12, 12])
        self.assertEqual(plan["training_profile"]["accepted_source_manifest_sha256"],
                         "c91bacc592c0359766f61c7bc74c7badb04c174e0a35ee817a2ebcdee5c63ff3")
        self.assertFalse(plan["formal_mfu_eligible"])

    def test_train_uses_writeback_without_the_short8_controller(self):
        p = self.preview("train")
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        short = json.loads(self.preview("short8").stdout)
        self.assertEqual(plan["training_profile"]["accepted_source_manifest_sha256"],
                         short["training_profile"]["accepted_source_manifest_sha256"])
        self.assertEqual(plan["environment"]["GRAPHCAST_FLAGGEMS_OPS"], short["environment"]["GRAPHCAST_FLAGGEMS_OPS"])
        self.assertEqual(plan["launch_command"][2], short["launch_command"][2])
        self.assertEqual(Path(plan["launch_command"][3]).name, "bw1101_formal.py")
        self.assertNotIn("sampling", plan)
        args = plan["engine_argv"]
        self.assertEqual(args[args.index("--stop-after-global-step") + 1], "38")
        self.assertEqual(args[args.index("--checkpoint-every-steps") + 1], "3")
        self.assertEqual(Path(args[args.index("--save-checkpoint") + 1]).parts[-2:], ("run", "final_checkpoint.pt"))

    def test_coverage_runs_all_rollouts_separately(self):
        p = self.preview("coverage")
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["sampling"]["rollout_budget"], [1, *range(1, 13)])
        self.assertFalse(plan["sampling"]["curve_prediction_only"])

    def test_refuses_mixed_arguments(self):
        for mode, args in [("short8", ["--platform", "metax"]), ("train", ["--max-updates", "8"]),
                           ("short8", ["--physical-devices", "2"]), ("short8", ["--max-updates", "38"])]:
            self.assertNotEqual(self.preview(mode, *args).returncode, 0)


def test_continuous_completion_requires_real_course_and_routes(tmp_path, monkeypatch):
    import pytest
    monkeypatch.syspath_prepend(str(ENTRY.parent))
    from bw1101_formal import validate_course

    run = tmp_path / "run"
    run.mkdir()
    (run / "COMPLETED").touch()
    checkpoint = run / "final_checkpoint.pt"
    checkpoint.touch()
    rollouts = [1] * 16 + [r for r in range(2, 13) for _ in range(2)]
    rows = [dict(step=i, rollout_steps=r, grad_ok=True, loss=1., end_to_end_step_seconds=1.)
            for i, r in enumerate(rollouts, start=1)]
    summary = dict(status="OK", completed_optimizer_steps=38, target_optimizer_updates=38,
                   schedule_digest="course", metrics=rows, saved_checkpoint=str(checkpoint))
    (run / "summary.json").write_text(json.dumps(summary))
    routes = dict(matmul_tf32=True, convolution_tf32=True,
                  fusion={"counts": {"cat_fused": 10}}, clip={"calls": {"aten._foreach_norm.Scalar": 38}})
    (tmp_path / "exit-routing.json").write_text(json.dumps(routes))
    validate_course(tmp_path, "course")

    (tmp_path / "exit-routing.json").write_text(json.dumps(dict(routes, clip={"calls": {}})))
    with pytest.raises(ValueError, match="routing"):
        validate_course(tmp_path, "course")
    (run / "summary.json").write_text(json.dumps(dict(summary, metrics=rows[:8])))
    with pytest.raises(ValueError, match="continuous course"):
        validate_course(tmp_path, "course")


def test_formal_native_dw_uses_the_pinned_bundle_adapter(tmp_path, monkeypatch):
    import hashlib
    import pytest
    monkeypatch.syspath_prepend(str(ENTRY.parent))
    from bw1101_formal import install_native_dw
    from bw1101_diagnostic import verify_native_dw_receipt

    def mm(): pass

    adapter = tmp_path / "native_dw.py"
    adapter.write_text("class NativeDW:\n    def __init__(self, module): self.module = module\n"
                       "    def install(self): return self\n")
    policy = dict(sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
                  autograd_node="AddmmBackward0", k=[327660, 131072])
    plan = dict(native_dw_path=str(adapter), native_dw=policy)
    assert install_native_dw({}, mm) is None
    assert install_native_dw(plan, mm).module is sys.modules[__name__]
    adapter.write_text("raise AssertionError('unexpected adapter execution')")
    with pytest.raises(ValueError, match="unexpected BW runtime file"):
        install_native_dw(plan, mm)
    receipt = dict(adapter_sha256=policy["sha256"], autograd_node="AddmmBackward0", higher_order=False,
                   restored=True, native_calls_by_K={"131072": 2, "327660": 1})
    verify_native_dw_receipt(receipt, policy)
    for invalid in (dict(restored=False), dict(adapter_sha256="wrong"), dict(higher_order=True),
                    dict(native_calls_by_K={"131072": 2}), dict(native_calls_by_K={"131072": 0, "327660": 1})):
        with pytest.raises(ValueError, match="both pinned routes"):
            verify_native_dw_receipt({**receipt, **invalid}, policy)
