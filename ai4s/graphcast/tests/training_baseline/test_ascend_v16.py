"""CPU-only V16 entry checks; set GRAPHCAST_V16_PACKAGE to test the archived router."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
NAME = "910c-v16-hybrid-mm"
CASES = {
    "addmm": [(327660, 1536, 512), (131072, 1536, 512), (131072, 512, 512)],
    "mm": [(327660, 512, 1536), (131072, 512, 1536)],
}


def preview(*options):
    return subprocess.run(["bash", "scripts/train.sh", "--dry-run", *options],
                          cwd=ROOT, capture_output=True, text=True)


class V16Test(unittest.TestCase):
    def test_coverage_control_uses_separate_output_and_disables_project_dispatch(self):
        import tempfile
        sys.path.insert(0, str(ROOT / "scripts/training"))
        try:
            from ascend_v16 import native_coverage_control
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            engine = str(out / "scripts/training/run_official_epoch_training.py")
            plan = dict(output_dir=temp, model=temp, new_source=str(out / "runtime"),
                        command=[engine, "--run-dir", "original", "--save-checkpoint", "original.pt"])
            env = {"PYTHONPATH": os.pathsep.join([str(out/"runtime/src"),str(out/"deps")])}
            with patch("ascend_v16.subprocess.call", return_value=0) as launch:
                self.assertEqual(native_coverage_control(plan, {"launch_command":["torchrun","worker","plan"]}, env), 0)
            native = json.loads((out/"native-control/launch.json").read_text())
            self.assertEqual(native["command"][2], str(out/"native-control/run"))
            self.assertEqual(native["backend"], "native")
            self.assertEqual(plan["command"][2], "original")
            self.assertEqual(launch.call_args.kwargs["env"]["GRAPHCAST_FLAGOS_MODE"], "off")
            self.assertEqual(launch.call_args.kwargs["env"]["PYTHONPATH"], str(out/"deps"))

    def test_coverage_credits_only_device_tasks_with_registered_source(self):
        import sqlite3
        import tempfile
        sys.path.insert(0, str(ROOT / "scripts/training"))
        try:
            from ascend_v16_coverage import attribute, compare
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "capture.db"
            with sqlite3.connect(path) as conn:
                conn.executescript("""
                create table STRING_IDS(id integer,value text);
                create table TASK(globalPid,streamId,taskId,taskType,startNs,endNs,connectionId);
                create table CONNECTION_IDS(id,connectionId);
                create table PYTORCH_API(globalTid,startNs text,endNs text,name,connectionId);
                insert into STRING_IDS values(1,'aten::mm'),(2,'GC_OP/aten.mm.default'),(3,'aclnnMatMul'),
                (4,'KERNEL_MIX_AIC'),(5,'MIX_AIV'),(6,'MEMCPY_ASYNC'),(7,'mm_kernel');
                insert into PYTORCH_API values(10,0,25,1,null),(10,1,24,2,null),
                (10,5,6,3,30),(10,9,10,7,32);
                insert into CONNECTION_IDS values(30,50),(32,52);
                insert into TASK values(1,2,3,4,100,200,50),(1,2,3,5,105,180,null),
                (1,2,4,6,300,302,null),(1,2,5,4,400,420,52);
                """)
            report = attribute(path)
            self.assertEqual(report["operations"]["mm"], {"aclnnMatMul":2, "mm_kernel":1})
            self.assertFalse(compare(report, report, {})["passed"])
            self.assertTrue(compare(report, report, {"mm_kernel":["mm.py"]})["passed"])
            self.assertFalse(compare(dict(report, unknown={"KERNEL_AIVEC":1}), report,
                                     {"mm_kernel":["mm.py"]})["passed"])
            generated = dict(report, operations={"mm": {"_index_adjacent_kernel": 1}})
            self.assertFalse(compare(report, generated, {"_index_adjacent_kernel":["generated.py"]})["passed"])
            ambiguous = dict(report, operations={"mm": {"_copy_contiguous": 2}})
            self.assertFalse(compare(report, ambiguous, {"_copy_contiguous": ["nonmatrix_v13.py"]})["passed"])

    def test_worker_schedules_match_preview_and_learning_rates(self):
        from dataclasses import make_dataclass
        sys.path.insert(0, str(ROOT / "scripts/training"))
        try:
            from ascend_v16_worker import DiagnosticSchedule
        finally:
            sys.path.pop(0)
        value = make_dataclass("Value", "update_index phase_index phase_name phase_update_index learning_rate rollout_steps".split())
        original = SimpleNamespace(value_for_update=lambda i: value(i, 0, "warmup", i, i * 0.0002, 1))
        for mode, rollouts, warmup in [("short8", [1,1,1,6,6,6,12,12], 3),
                                      ("coverage", [1, *range(1,13)], 2)]:
            s = DiagnosticSchedule(original, mode)
            rows = [s.value_for_update(i) for i in range(len(rollouts))]
            self.assertEqual([r.rollout_steps for r in rows], rollouts)
            self.assertEqual([r.learning_rate for r in rows],
                             [i * 0.0002 for i in range(warmup)] + [3e-7] * (len(rows)-warmup))

    def test_short8_comparison_rejects_missing_updates_wrong_inputs_and_unstable_timing(self):
        sys.path.insert(0, str(ROOT / "scripts/training"))
        try:
            from ascend_v16_short8_audit import compare
        finally:
            sys.path.pop(0)
        rollouts = (1, 1, 1, 6, 6, 6, 12, 12)
        ref = [dict(step=i, optimizer_step=i, rollout_steps=r, grad_ok=True, global_batch_size=2,
                    global_micro_batch_size=1, gradient_accumulation_steps=2, valid_sample_count=2,
                    inference_only=False, loss=1.0, grad_norm_before_clip=1.0, end_to_end_step_seconds=2+r,
                    training_flops=173142566854656*r, origins_by_rank=[{"sample": i}], epoch_plan_digest="fixed",
                    learning_rate=0.0) for i, r in enumerate(rollouts, 1)]
        rows = [dict(v) for v in ref]
        self.assertAlmostEqual(compare(rows, ref)["predicted_course_seconds"], 246)
        with self.assertRaises(ValueError):
            compare(rows[:-1], ref)
        rows[-1]["origins_by_rank"] = []
        with self.assertRaisesRegex(ValueError, "origins_by_rank"):
            compare(rows, ref)
        rows[-1] = dict(ref[-1], end_to_end_step_seconds=30.0)
        rows[-2].update(step_seconds=13.5, data_load_seconds=0.5)
        rows[-1].update(step_seconds=29.4, data_load_seconds=0.6)
        result = compare(rows, ref)
        self.assertIn("R12_pair_spread", result["timing_gate_failures"])
        self.assertIn("R6_interpolation_residual", result["timing_gate_failures"])
        diag = result["r12_timing"]
        self.assertEqual([s["step"] for s in diag["samples"]], [7, 8])
        self.assertAlmostEqual(diag["step_8_minus_7_seconds"]["step_seconds"], 15.9)
        self.assertAlmostEqual(diag["step_8_minus_7_seconds"]["data_load_seconds"], 0.1)
        self.assertIsNone(result["predicted_mfu_pct"])
        self.assertTrue(result["loss_within_five_percent"])

    def test_modes_and_legacy(self):
        old = json.loads(preview("--platform", "910c").stdout)
        self.assertEqual(old["training_profile"]["name"], "910c-source-mm")
        old_argv = old["engine_argv"]
        self.assertEqual(old_argv[old_argv.index("--peak-tflops-per-device")+1], "182.565")
        for mode, count in [("train", 38), ("short8", 8), ("coverage", 13)]:
            result = preview("--platform", "910c", "--recipe", NAME, "--mode", mode)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            argv = plan["engine_argv"]
            self.assertEqual(plan["stop_at_update"], count)
            self.assertEqual(argv[argv.index("--peak-tflops-per-device")+1], "182.565")
            self.assertEqual("--profile-hotspots" in argv, mode == "coverage")
            self.assertEqual(plan["environment"]["GRAPHCAST_FLAGGEMS_OPS"].split(","),
                             old["environment"]["GRAPHCAST_FLAGGEMS_OPS"].split(",") + ["zeros", "zeros_like", "new_zeros", "neg"])
            expected = sorted(op + ":" + "x".join(map(str, shape)) for op in CASES for shape in CASES[op])
            self.assertEqual(plan["training_profile"]["native_cases"], expected)
            self.assertEqual(plan["environment"]["ASCEND_LAUNCH_BLOCKING"], "0")
            if mode != "train":
                expected = [1,1,1,6,6,6,12,12] if mode == "short8" else [1, *range(1,13)]
                self.assertEqual(plan["sampling"]["rollout_budget"], expected)
            self.assertFalse(plan["training_profile"]["hardware_validated"])

    def test_reject_wrong_configuration(self):
        for options in [("--platform", "s5000"), ("--peak-tflops-per-device", "365.13"),
                        ("--mode", "short8", "--max-updates", "38"), ("--seed", "28")]:
            self.assertNotEqual(preview("--recipe", NAME, *options).returncode, 0)

    @unittest.skipUnless(os.environ.get("GRAPHCAST_V16_PACKAGE"), "needs pinned adaptation checkout")
    def test_frozen_selector_and_inputs(self):
        repo = Path(os.environ["GRAPHCAST_V16_PACKAGE"]) / "adaptation"
        lock = json.loads((repo/"provenance/training/ascend-v16-hybrid-mm/source-lock.json").read_text())
        router = repo/"tools/training/experiments/ascend_v16_hybrid_mm/archive/hybrid_mm_routing_r2.py"
        self.assertEqual(hashlib.sha256(router.read_bytes()).hexdigest(),lock["historical_sources_sha256"][router.name])
        torch = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(mm=None,addmm=None)),
                                float32="fp32",strided="strided")
        with patch.dict(sys.modules,torch=torch):
            original = runpy.run_path(str(router))
        device = SimpleNamespace(type="npu")
        def tensor(shape, stride, offset=0):
            return SimpleNamespace(ndim=len(shape), shape=shape, stride=lambda: stride,
                    device=device,dtype="fp32",layout="strided",storage_offset=lambda:offset,
                    is_conj=lambda:False,is_neg=lambda:False)
        for op, shapes in CASES.items():
            for m,k,n in shapes:
                a=tensor((m,k),(k,1)); b=tensor((k,n),(n,1) if op=="mm" else (1,k))
                bias=tensor((n,),(1,)) if op=="addmm" else None
                self.assertEqual(original["eligible"](a,b,bias), (m,k,n))
                self.assertIsNone(original["eligible"](tensor((m,k),(k,1),1),b,bias))
                self.assertIsNone(original["eligible"](a,tensor((k,n),(2,2)),bias))
                if bias:
                    self.assertIsNone(original["eligible"](a,b,bias,beta=2))
        self.assertIsNone(original["eligible"](tensor((131072,4),(4,1)),tensor((4,512),(1,4)),tensor((512,),(1,))))
        inputs=json.loads((ROOT/"configs/training/single_device_formal38.json").read_text())["input_sha256"]
        archive=json.loads((repo/"provenance/training/ascend-v14-r2/full38/launch.json").read_text())["input_file_sha256"]
        self.assertEqual(set(archive.values()), {inputs["corpus"],inputs["config"],inputs["initial"],*inputs["stats"].values()})

def test_timing_context_uses_prelaunch_files_and_preserves_unknowns(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    from ascend_v16_worker import short8_timing_context

    cache = tmp_path / "cache"
    env = {"TRITON_CACHE_DIR": str(cache)}
    driver = tmp_path / "version.info"
    context = short8_timing_context(env, driver)
    assert context["driver_version"] is None
    assert context["cache_before_import"]["TRITON_CACHE_DIR"]["state"] == "missing"
    driver.write_text("Version=26.2.rc1\n")
    cache.mkdir()
    context = short8_timing_context(env, driver)
    assert context["driver_version"] == "26.2.rc1"
    assert context["cache_before_import"]["TRITON_CACHE_DIR"]["state"] == "empty"
    (cache / "compiled").touch()
    assert short8_timing_context(env, driver)["cache_before_import"]["TRITON_CACHE_DIR"]["state"] == "nonempty"
