"""Mesh projection contracts, independent of accelerator libraries."""

import json
from pathlib import Path

import pytest
import torch

from graphcast_compat.training_model import GoogleSmallCompatibleModel

ROOT = Path(__file__).resolve().parents[2]


def test_short8_replay_validates_the_projected_workload(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import matrix_diagnostics as sample

    metrics = tmp_path / "metrics"
    metrics.mkdir()
    row = {
        "step": 1,
        "optimizer_step": 1,
        "rollout_steps": 1,
        "grad_ok": True,
        "global_batch_size": 2,
        "global_micro_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "valid_sample_count": 2,
        "inference_only": False,
        "loss": 1.0,
        "end_to_end_step_seconds": 10.0,
        "training_flops": sample.per_lead_flops(True),
    }
    (metrics / "segment_01.jsonl").write_text(json.dumps(row))
    assert sample.read_declared_segments(tmp_path, [1], [1], factorized=True) == [row]
    with pytest.raises(ValueError, match="workload FLOPs"):
        sample.read_declared_segments(tmp_path, [1], [1])


def test_mesh_groups_preserve_order_and_gradients():
    def run(group):
        calls = []

        class Mesh:
            node_types = ("node",)
            edge_types = ("edge",)
            message_passing_steps = 16

            def __call__(self, nodes, edges, indices, *, checkpoint_chunks, step_start, step_end):
                assert checkpoint_chunks
                calls.append((step_start, step_end))
                a, b = nodes["node"], edges["edge"]
                for _ in range(step_start, step_end):
                    a, b = (a + 0.1 * b).tanh(), (b + a).sin()
                return {"node": a}, {"edge": b}

        x, y = [torch.tensor(v, requires_grad=True) for v in (0.12, 0.42)]
        nodes, edges = GoogleSmallCompatibleModel._run_graphnet_stage(
            Mesh(),
            {"node": x},
            {"edge": y},
            {},
            checkpoint_stage=True,
            checkpoint_chunks=True,
            checkpoint_per_step=True,
            checkpoint_group=group,
        )
        assert calls == [(i, i + group) for i in range(0, 16, group)]
        loss = nodes["node"] + edges["edge"]
        loss.backward()
        return torch.stack([loss, x.grad, y.grad])

    torch.testing.assert_close(run(4), run(1), rtol=0, atol=0)
