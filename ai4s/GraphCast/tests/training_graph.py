"""Tiny training graphs and gradient comparisons shared by replay and projection tests."""

from collections import Counter

import torch

from graphcast_compat.training_model import (
    GoogleSmallCompatibleModel,
    GoogleSmallConfig,
    GoogleSmallGraphNet,
)


def graphnet(steps=1):
    return GoogleSmallGraphNet(
        edge_types=("edge",),
        edge_node_sets={"edge": ("sender", "receiver")},
        node_types=("sender", "receiver"),
        node_input_dims={"sender": 3, "receiver": 3},
        edge_input_dims={"edge": 2},
        node_processor_input_dims={"sender": 4, "receiver": 8},
        edge_processor_input_dims={"edge": 12},
        node_output_dims=None,
        extra_final_node_output_dims=None,
        edge_update_chunk_sizes={"edge": 2},
        message_passing_steps=steps,
        config=GoogleSmallConfig(latent_size=4, hidden_layers=1),
    ).double()


def inputs():
    return (
        torch.randn(1, 3, 3, dtype=torch.float64, requires_grad=True),
        torch.randn(1, 4, 3, dtype=torch.float64, requires_grad=True),
        torch.randn(1, 5, 2, dtype=torch.float64, requires_grad=True),
    )


def run(network, tensors, *, chunks, stage=False, per_step=False):
    nodes, edges = GoogleSmallCompatibleModel._run_graphnet_stage(
        network,
        {"sender": tensors[0], "receiver": tensors[1]},
        {"edge": tensors[2]},
        {"edge": (torch.tensor([0, 1, 2, 0, 1]), torch.tensor([0, 1, 2, 3, 0]))},
        checkpoint_stage=stage,
        checkpoint_chunks=chunks,
        checkpoint_per_step=per_step,
    )
    # One-step adapters deliberately discard the unused edge state.
    return (*nodes.values(), *(x for x in edges.values() if x is not None))


def _autograd_node_counts(output: torch.Tensor) -> Counter[str]:
    counts: Counter[str] = Counter()
    seen = set()
    pending = [output.grad_fn]
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        counts[type(node).__name__] += 1
        pending.extend(parent for parent, _ in node.next_functions)
    return counts


def _full_input_backward_count(output: torch.Tensor) -> int:
    """Count backward nodes whose contract can process a source-wide buffer.

    CopySlices assembles a full destination gradient, SliceBackward scatters a
    view gradient into a source-sized buffer, and SplitBackward jointly maps
    all split gradients back to one source. One split therefore costs one by
    this allocation contract, while repeated slice/write costs per chunk.
    """

    counts = _autograd_node_counts(output)
    return sum(
        count
        for name, count in counts.items()
        if name.startswith(("CopySlices", "SliceBackward", "Split"))
    )


def _assert_forward_and_all_gradients_equal(
    reference: GoogleSmallGraphNet,
    candidate: GoogleSmallGraphNet,
    source: tuple[torch.Tensor, ...],
    copied: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    actual: tuple[torch.Tensor, ...],
    *,
    grad_rtol: float = 1e-9,
    grad_atol: float = 1e-10,
) -> None:
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-9, atol=1e-10)
    sum(value.square().sum() for value in expected).backward()
    sum(value.square().sum() for value in actual).backward()
    for left_group, right_group in (
        (source, copied),
        (reference.parameters(), candidate.parameters()),
    ):
        for left, right in zip(left_group, right_group, strict=True):
            assert (left.grad is None) == (right.grad is None)
            if left.grad is not None:
                torch.testing.assert_close(left.grad, right.grad, rtol=grad_rtol, atol=grad_atol)
