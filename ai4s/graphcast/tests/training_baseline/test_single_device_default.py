"""Public default selects one device on every backend without loading Torch."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "scripts/training/run_training.py"
PLATFORMS = (
    ("h100", "nvidia", "cuda", "CUDA_VISIBLE_DEVICES"),
    ("metax", "metax", "cuda", "CUDA_VISIBLE_DEVICES"),
    ("hygon", "hygon", "cuda", "HIP_VISIBLE_DEVICES"),
    ("thead", "ptg", "cuda", "CUDA_VISIBLE_DEVICES"),
    ("mthreads", "mthreads", "musa", "MUSA_VISIBLE_DEVICES"),
    ("ascend910c", "ascend", "npu", "ASCEND_RT_VISIBLE_DEVICES"),
)


class SingleDeviceDefaultTests(unittest.TestCase):
    def preview(self, *args, script=None):
        command = [sys.executable, str(ENTRY)] if script is None else ["bash", str(ROOT / script)]
        env = dict(os.environ, PYTHON_BIN=sys.executable)
        env.pop("RANK", None)
        return subprocess.run(
            [*command, "--dry-run", *args], env=env,
            capture_output=True, text=True, timeout=20,
        )

    def test_all_platforms_and_operator_backends_accept_one_selected_device(self):
        for platform, vendor, device, visibility in PLATFORMS:
            for backend in ("native", "flaggems"):
                with self.subTest(platform=platform, backend=backend):
                    result = self.preview("--platform", platform, "--backend", backend,
                                          "--physical-devices", "8", "--devices", "0")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    row = json.loads(result.stdout)
                    self.assertEqual(row["rank_device_groups"], [[0]])
                    self.assertEqual((row["mp"], row["dp"]), (1, 1))
                    self.assertEqual(row["environment"][visibility], "8")
                    self.assertEqual(row["environment"]["GRAPHCAST_BACKEND"], vendor)
                    self.assertEqual(row["environment"]["GRAPHCAST_ACCELERATOR_TYPE"], device)
                    self.assertEqual(row["requested_backend"], backend)
                    argv = row["engine_argv"]
                    self.assertEqual(argv[argv.index("--mp-devices-per-replica") + 1], "1")
                    self.assertEqual(argv[argv.index("--data-parallel-replicas") + 1], "1")
                    self.assertEqual(row["launch_command"][4:6], ["--nproc-per-node", "1"])
                    self.assertIsNone(row["training_mfu"])

    def test_formal_shell_aliases_inherit_single_device_default(self):
        for script in ("scripts/train.sh", "scripts/training/train_official.sh",
                       "scripts/training/train_pipeline.sh"):
            with self.subTest(script=script):
                result = self.preview("--platform", "metax", "--physical-devices", "8", script=script)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["rank_device_groups"], [[0]])

    def test_explicit_multi_device_topologies_remain_available(self):
        for mp, dp, groups in ((2, 1, [[0, 1]]), (2, 2, [[0, 1], [2, 3]]),
                               (4, 1, [[0, 1, 2, 3]]),
                               (4, 2, [[0, 1, 2, 3], [4, 5, 6, 7]])):
            with self.subTest(mp=mp, dp=dp):
                result = self.preview("--platform", "metax", "--mp", str(mp), "--dp", str(dp))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["rank_device_groups"], groups)

    def test_native_default_and_batch_accumulation_are_independent_of_device_count(self):
        for batch, accumulation in ((None, 2), ("16", 16)):
            with self.subTest(batch=batch):
                args = () if batch is None else ("--global-batch-size", batch)
                result = self.preview("--platform", "metax", *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                row = json.loads(result.stdout)
                self.assertEqual(row["rank_device_groups"], [[0]])
                self.assertEqual(row["requested_backend"], "native")
                self.assertEqual(row["environment"]["GRAPHCAST_BACKEND"], "metax")
                self.assertEqual(row["environment"]["FLAGOS_REPLACE"], "0")
                self.assertEqual(row["gradient_accumulation_steps"], accumulation)


if __name__ == "__main__":
    unittest.main()
