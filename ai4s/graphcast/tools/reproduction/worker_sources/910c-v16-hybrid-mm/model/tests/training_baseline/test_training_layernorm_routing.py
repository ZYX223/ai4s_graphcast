"""Model-side LayerNorm reshaping tests; no accelerator kernel claims."""
import copy

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from graphcast_compat.training_layernorm_routing import ModelLayerNormRouting


class TinyGraph(nn.Module):
    def __init__(self, normalized_shape=(5,), *, dtype=torch.float32, affine=True):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape, elementwise_affine=affine, dtype=dtype)

    def forward(self, value):
        return self.layer_norm(value)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape,normalized_shape,noncontiguous", [
    ((2, 7, 5), (5,), False),
    ((2, 7, 5), (5,), True),
    ((2, 3, 4, 5), (4, 5), False),
    ((4, 5), (4, 5), False),
    ((5,), (5,), False),
])
@pytest.mark.parametrize("checkpoint_mode", [None, True, False])
@pytest.mark.parametrize("affine", [True, False])
def test_output_input_and_parameter_gradients(dtype, shape, normalized_shape,
                                            noncontiguous, checkpoint_mode, affine):
    torch.manual_seed(7)
    reference = TinyGraph(normalized_shape, dtype=dtype, affine=affine)
    with ModelLayerNormRouting(TinyGraph) as routing:
        actual = TinyGraph(normalized_shape, dtype=dtype, affine=affine)
        actual.load_state_dict(reference.state_dict())
        original = torch.randn(shape, dtype=dtype)
        if noncontiguous:
            original = original.transpose(0, 1).contiguous().transpose(0, 1)
            assert not original.is_contiguous()
        left = original.detach().requires_grad_()
        right = original.detach().requires_grad_()
        upstream = torch.randn(shape, dtype=dtype)

        def run(model, value):
            if checkpoint_mode is None:
                return model(value)
            return checkpoint(model, value, use_reentrant=checkpoint_mode)

        expected = run(reference, left)
        output = run(actual, right)
        expected.backward(upstream)
        output.backward(upstream)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(right.grad, left.grad, rtol=0, atol=0)
        for ref, got in zip(reference.parameters(), actual.parameters()):
            torch.testing.assert_close(got.grad, ref.grad, rtol=0, atol=0)
        assert routing.metadata()["adapted_modules"] == 1


def test_autograd_saves_canonical_input_and_preserves_parameters_and_state_dict():
    with ModelLayerNormRouting(TinyGraph) as routing:
        model = TinyGraph()
        layer = model.layer_norm
        parameter_ids = [id(p) for p in model.parameters()]
        state = copy.deepcopy(model.state_dict())
        routing.attach(model)  # Attaching twice must be harmless.
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        saved_shapes = []
        value = torch.randn(2, 7, 5, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(
            lambda tensor: (saved_shapes.append(tuple(tensor.shape)), tensor)[1],
            lambda tensor: tensor,
        ):
            model(value).square().sum().backward()
        assert (14, 5) in saved_shapes
        assert (14, 1) in saved_shapes
        assert [id(p) for p in model.parameters()] == parameter_ids
        assert model.layer_norm is layer
        assert list(model.state_dict()) == list(state)
        for name in state:
            torch.testing.assert_close(model.state_dict()[name], state[name], rtol=0, atol=0)
        assert [id(p) for p in optimizer.param_groups[0]["params"]] == parameter_ids
        assert routing.metadata()["reshaped_calls"] == 1


def test_scope_restores_constructor_and_instance_forward_on_error():
    constructor = TinyGraph.__init__
    with pytest.raises(ValueError, match="training failed"):
        with ModelLayerNormRouting(TinyGraph):
            model = TinyGraph()
            assert "forward" in model.layer_norm.__dict__
            raise ValueError("training failed")
    assert TinyGraph.__init__ is constructor
    assert "forward" not in model.layer_norm.__dict__
    assert "forward" not in TinyGraph().layer_norm.__dict__


def test_custom_layernorm_subclasses_are_not_modified():
    class CustomLayerNorm(nn.LayerNorm):
        pass

    class Graph(nn.Module):
        def __init__(self):
            super().__init__()
            self.standard = nn.LayerNorm(5)
            self.custom = CustomLayerNorm(5)

    with ModelLayerNormRouting(Graph) as routing:
        model = Graph()
        assert "forward" in model.standard.__dict__
        assert "forward" not in model.custom.__dict__
        assert routing.metadata()["skipped_custom_modules"] == 1


def test_invalid_normalized_shape_retains_native_error_and_empty_input_is_explicit():
    with ModelLayerNormRouting(TinyGraph):
        model = TinyGraph()
        with pytest.raises(RuntimeError, match="normalized_shape"):
            model(torch.ones(2, 7, 4))
        with pytest.raises(RuntimeError, match="empty LayerNorm input"):
            model(torch.empty(0, 7, 5))


def test_existing_instance_forward_is_restored_and_conflicts_are_not_overwritten():
    class Graph(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_norm = nn.LayerNorm(5)
            self.original_forward = self.layer_norm.forward
            self.layer_norm.forward = self.original_forward

    with ModelLayerNormRouting(Graph):
        model = Graph()
    assert model.layer_norm.__dict__["forward"] is model.original_forward

    routing = ModelLayerNormRouting(Graph)
    replacement = lambda x: x
    with pytest.raises(RuntimeError, match="changed outside"):
        with routing:
            changed = Graph()
            changed.layer_norm.forward = replacement
    assert changed.layer_norm.forward is replacement


def test_constructor_error_restores_scope_and_reentry_fails():
    class FailingGraph(nn.Module):
        def __init__(self):
            raise ValueError("bad config")

    constructor = FailingGraph.__init__
    routing = ModelLayerNormRouting(FailingGraph)
    with pytest.raises(ValueError, match="bad config"):
        with routing:
            with pytest.raises(RuntimeError, match="already active"):
                routing.__enter__()
            FailingGraph()
    assert FailingGraph.__init__ is constructor


def test_preexisting_models_and_layernorm_global_forward_are_not_modified():
    preexisting = TinyGraph()
    original_forward = nn.LayerNorm.forward
    with ModelLayerNormRouting(TinyGraph):
        constructed = TinyGraph()
        assert "forward" not in preexisting.layer_norm.__dict__
        assert "forward" in constructed.layer_norm.__dict__
        assert nn.LayerNorm.forward is original_forward
    assert nn.LayerNorm.forward is original_forward


def test_default_scope_covers_actual_graphcast_layernorm_instances():
    from graphcast_compat.training_model import GoogleSmallCompatibleModel, GoogleSmallConfig

    constructor = GoogleSmallCompatibleModel.__init__
    config = GoogleSmallConfig(latent_size=8, gnn_msg_steps=2,
                               node_input_dim=5, output_dim=3)
    with ModelLayerNormRouting() as routing:
        model = GoogleSmallCompatibleModel(config)
        layers = [module for module in model.modules() if type(module) is nn.LayerNorm]
        assert layers
        assert all("forward" in module.__dict__ for module in layers)
        assert routing.metadata()["adapted_modules"] == len(layers)
        layer = layers[0]
        value = torch.randn(2, 7, *layer.normalized_shape, requires_grad=True)
        expected = nn.functional.layer_norm(value, layer.normalized_shape,
                                            layer.weight, layer.bias, layer.eps)
        torch.testing.assert_close(layer(value), expected, rtol=0, atol=0)
    assert GoogleSmallCompatibleModel.__init__ is constructor
    assert all("forward" not in module.__dict__ for module in layers)
