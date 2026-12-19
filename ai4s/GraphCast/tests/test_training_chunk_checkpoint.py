"""Checkpoint boundaries must release edge temporaries and preserve gradients."""

from copy import deepcopy

import pytest
import torch
from training_graph import (
    _assert_forward_and_all_gradients_equal,
    _autograd_node_counts,
    graphnet,
    inputs,
    run,
)

from graphcast_compat.recompute_flops import tracked_reentrant_checkpoint


def test_chunk_checkpoint_recomputes_raw_edge_encoder():
    network = graphnet()
    calls = []
    handle = network.encoder_edges_edge_mlp.register_forward_pre_hook(
        lambda module, args: calls.append(tuple(args[0].shape))
    )
    try:
        outputs = run(network, inputs(), chunks=True)
        forward_calls = len(calls)
        sum(x.square().sum() for x in outputs).backward()
    finally:
        handle.remove()
    assert forward_calls == 3  # Two full chunks and a nonempty tail.
    assert len(calls) == 6  # The raw encoder is inside, not before, checkpoint.


@pytest.mark.parametrize("steps,group", [(1, 1), (3, 2)])
def test_chunk_checkpoint_does_not_save_concatenated_edge_features(steps, group):
    network = graphnet(steps)
    network.edge_gather_group_size = group
    saved_shapes = []

    def pack(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        run(network, inputs(), chunks=True)
    # Latent width 4: edge + sender + receiver would retain width 12.
    assert not any(len(shape) == 3 and shape[-1] == 12 for shape in saved_shapes)


@pytest.mark.parametrize("stage", [False, True])
def test_chunk_checkpoint_trains_encoder_when_inputs_do_not_require_grad(stage):
    torch.manual_seed(23)
    eager = graphnet()
    checkpointed = deepcopy(eager)
    values = tuple(x.detach() for x in inputs())
    for network, chunks in ((eager, False), (checkpointed, True)):
        outputs = run(network, values, chunks=chunks, stage=stage)
        sum(x.square().sum() for x in outputs).backward()
    for a, b in zip(eager.parameters(), checkpointed.parameters(), strict=True):
        assert a.grad is not None and b.grad is not None
        torch.testing.assert_close(a.grad, b.grad, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize(
    "stage,per_step,outer",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_chunk_checkpoint_matches_eager_outputs_and_all_gradients(steps, stage, per_step, outer):
    torch.manual_seed(19)
    eager = graphnet(steps)
    checkpointed = deepcopy(eager)
    source = inputs()
    cloned = tuple(x.detach().clone().requires_grad_() for x in source)
    expected = run(eager, source, chunks=False)

    def forward(*values):
        return run(checkpointed, values, chunks=True, stage=stage, per_step=per_step)

    actual = tracked_reentrant_checkpoint(forward, *cloned) if outer else forward(*cloned)
    _assert_forward_and_all_gradients_equal(eager, checkpointed, source, cloned, expected, actual)


@pytest.mark.parametrize("group,expected", [(1, 6), (2, 4), (4, 2)])
def test_grouping_reduces_full_node_index_backward_count(group, expected):
    network = graphnet()
    network.edge_gather_group_size = group
    result = run(network, inputs(), chunks=False)
    joined = sum(value.sum() for value in result)
    counts = _autograd_node_counts(joined)
    assert sum(n for key, n in counts.items() if key.startswith("IndexBackward")) == expected


@pytest.mark.parametrize("group", [2, 4])
@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize(
    "chunks,stage,outer",
    [
        (False, False, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_grouped_replay_keeps_tail_duplicate_indices_and_all_gradients(
    group, steps, chunks, stage, outer
):
    torch.manual_seed(101)
    reference = graphnet(steps)
    candidate = deepcopy(reference)
    candidate.edge_gather_group_size = group
    source = inputs()
    copied = tuple(x.detach().clone().requires_grad_() for x in source)
    expected = run(reference, source, chunks=chunks, stage=stage, per_step=stage)

    def forward(*values):
        return run(candidate, values, chunks=chunks, stage=stage, per_step=stage)

    actual = tracked_reentrant_checkpoint(forward, *copied) if outer else forward(*copied)
    _assert_forward_and_all_gradients_equal(reference, candidate, source, copied, expected, actual)
