"""QK-only routing, original-object preservation and exact source-trace coverage.

CPU/NumPy only: no JAX import, no GPU allocation and no full-model tracing.
"""

from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "source-manifest.json").is_file()
)
sys.path.insert(0, str(ROOT / "gencast/infer/runtime"))
from types import SimpleNamespace
import unittest
import numpy as np
import aligned_selector as selected
from runtime_contract import Backend, Shape, ShapeJnp, sparse_factory

HERE = Path(__file__).resolve().parent


class QKContracts(unittest.TestCase):
    def setUp(self):
        self.mode = os.environ.pop("ROCBLAS_MATH_MODE", None)

    def tearDown(self):
        if self.mode is not None:
            os.environ["ROCBLAS_MATH_MODE"] = self.mode

    def test_only_qk_and_no_linear_or_padding(self):
        config = selected.load_group("QK")
        self.assertEqual(config["selected_linears"], {})
        self.assertEqual(config["k4_modules"], {})
        self.assertEqual(config["category_ids"], ["QK"])
        cases = selected.call_specs("QK", k4_policy="pad32")
        self.assertEqual([c["case_id"] for c in cases], ["QK-01"])
        self.assertEqual(cases[0]["padding_only_K"], 0)
        self.assertEqual(
            (cases[0]["B"], cases[0]["M"], cases[0]["N"], cases[0]["K"]),
            (16, 10273, 10273, 128),
        )

    def test_full_native_shapes_exact96_qk_and96_raw_av_zero_fast_linear(self):
        config = selected.load_group("QK")
        all_linears = json.loads(
            (ROOT / "audits/fixtures/selector-regression-G2.json").read_text()
        )["selected_linears"]
        for platform in ("h100", "bw"):
            sparse = sparse_factory(ShapeJnp)
            backend = Backend(platform=platform)
            original = (
                sparse.hk.Linear.__call__,
                sparse.Block.__call__,
                ShapeJnp.dot,
                ShapeJnp.einsum,
            )
            with selected.bind_aligned(
                sparse, group="QK", backend=backend, k4_policy="pad32"
            ) as report:
                for _ in range(2):
                    for name, t in all_linears.items():
                        out = sparse.hk.Linear(name, Shape(t["weight_shape"]))(
                            Shape(t["input_shape"])
                        )
                        self.assertEqual(out.shape, tuple(t["output_shape"]))
                    for name in config["qk_blocks"]:
                        a = Shape(config["qk_operand_shape"])
                        sparse.Block(name)(a, a, a)
            self.assertTrue(report.coverage_passed)
            self.assertEqual(report.linear_calls, Counter())
            self.assertEqual(report.fast_linear_calls, Counter())
            self.assertEqual(report.k4_raw_calls, Counter())
            self.assertEqual(sum(report.qk_calls.values()), 96)
            self.assertEqual(sum(report.raw_av_calls.values()), 96)
            self.assertEqual(len(backend.calls), 96)
            self.assertTrue(
                all(rounding == (platform == "bw") for _, _, rounding in backend.calls)
            )
            self.assertEqual(
                original,
                (
                    sparse.hk.Linear.__call__,
                    sparse.Block.__call__,
                    ShapeJnp.dot,
                    ShapeJnp.einsum,
                ),
            )

    def test_all_linear_classes_and_av_preserve_original_objects_kwargs_low_bits(self):
        seen = []
        av = []

        def rawdot(a, b, **kw):
            seen.append((a, b, kw))
            return np.dot(a, b, **kw)

        def raweinsum(eq, *operands, **kw):
            av.append((eq, operands, kw))
            return np.einsum(eq, *operands, **kw)

        jnp = SimpleNamespace(
            float32=np.float32,
            transpose=np.transpose,
            pad=np.pad,
            dot=rawdot,
            einsum=raweinsum,
        )
        sparse = sparse_factory(jnp)
        backend = Backend(jnp)
        names = list(
            json.loads(
                (ROOT / "audits/fixtures/selector-regression-G2.json").read_text()
            )["selected_linears"]
        ) + [
            "noise/linear",
            "norm_conditioning/linear",
            "decoder/final",
            "spectral/linear",
        ]
        a = np.array([[1.0000001192092896, 2.000000238418579]], dtype=np.float32)
        b = np.ones((2, 3), np.float32)
        q = np.full((1, 2, 3, 4, 8), np.float32(1.0000001192092896))
        k = q.copy()
        v = q.copy()
        with selected.bind_aligned(
            sparse,
            group="QK",
            backend=backend,
            k4_policy="pad32",
            require_all_targets_seen=False,
            validate_pinned_shapes=False,
        ):
            for name in names:
                sparse.hk.Linear(name, b)(a)
            expected = np.einsum("bnqhd,bnkhd->bnhqk", q, k)
            values = sparse.Block(selected.load_group("QK")["qk_blocks"][0])(q, k, v)
        self.assertEqual(len(seen), len(names))
        for lhs, rhs, kw in seen:
            self.assertIs(lhs, a)
            self.assertIs(rhs, b)
            self.assertEqual(kw, {})
        self.assertEqual(len(av), 3)
        for eq, operands, kw in av:
            self.assertEqual(eq, "bnhqk,bnkhd->bnqhd")
            self.assertIs(operands[1], v)
            self.assertEqual(kw, {})
        self.assertEqual(len(backend.calls), 3)
        for out in values:
            np.testing.assert_allclose(out, expected, rtol=2e-6, atol=2e-6)
        self.assertEqual(a[0, 0].view(np.uint32), np.uint32(0x3F800001))

    def test_incomplete96_trace_is_rejected_and_restored(self):
        sparse = sparse_factory(ShapeJnp)
        config = selected.load_group("QK")
        old = sparse.hk.Linear.__call__
        with self.assertRaisesRegex(RuntimeError, "QK96/AV96"):
            with selected.bind_aligned(
                sparse, group="QK", backend=Backend(), k4_policy="pad32"
            ):
                for name in config["qk_blocks"]:
                    a = Shape(config["qk_operand_shape"])
                    sparse.Block(name)(a, a, a)
        self.assertIs(sparse.hk.Linear.__call__, old)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(QKContracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(
        schema="gencast.qk_only.jax060.cpu_contract.v1",
        passed=result.wasSuccessful(),
        tests=result.testsRun,
        failures=len(result.failures),
        errors=len(result.errors),
        GPU_executed=False,
        JAX_imported=False,
        whole_model_JIT=False,
    )
    (ROOT / "outputs/audits/qk-cpu.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    raise SystemExit(0 if result.wasSuccessful() else 1)
