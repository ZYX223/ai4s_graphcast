from __future__ import annotations

from dataclasses import asdict

import pytest
import torch
from torch import nn

from graphcast_compat import google_small as inference_definitions
from graphcast_compat import training_model as training_definitions
from graphcast_compat.google_small import (
    GoogleSmallCompatibleModel as InferenceModel,
)
from graphcast_compat.google_small import GoogleSmallConfig
from graphcast_compat.precision import PrecisionLinear
from graphcast_compat.training_model import (
    GoogleSmallCompatibleModel as TrainingModel,
)
from graphcast_compat.training_model import GoogleSmallConfig as TrainingConfig


def _tiny_config() -> GoogleSmallConfig:
    return GoogleSmallConfig(
        latent_size=4,
        hidden_layers=1,
        gnn_msg_steps=2,
        node_input_dim=6,
        edge_input_dim=4,
        output_dim=3,
    )


def test_training_model_preserves_seeded_inference_parameter_contract() -> None:
    config = _tiny_config()
    training_config = TrainingConfig(**asdict(config))

    torch.manual_seed(27)
    inference = InferenceModel(config)
    torch.manual_seed(27)
    training = TrainingModel(training_config)

    assert list(inference.state_dict()) == list(training.state_dict())
    for name, value in inference.state_dict().items():
        torch.testing.assert_close(value, training.state_dict()[name], rtol=0, atol=0)


def test_training_model_selects_precision_linear_without_changing_inference() -> None:
    config = _tiny_config()
    inference = InferenceModel(config)
    training = TrainingModel(TrainingConfig(**asdict(config)))

    inference_linears = [module for module in inference.modules() if type(module) is nn.Linear]
    training_linears = [
        module for module in training.modules() if isinstance(module, PrecisionLinear)
    ]

    assert inference_linears
    assert training_linears
    assert not any(isinstance(module, PrecisionLinear) for module in inference.modules())


@pytest.mark.parametrize(
    "module,model,config,canonical",
    [
        (inference_definitions, InferenceModel, GoogleSmallConfig, False),
        (training_definitions, TrainingModel, TrainingConfig, True),
    ],
)
def test_graph_initialization_requests_the_correct_topology(
    monkeypatch, module, model, config, canonical
):
    class GraphCallObserved(RuntimeError):
        pass

    def capture_graph_call(**kwargs):
        assert kwargs["canonical"] is canonical
        raise GraphCallObserved

    monkeypatch.setattr(module, "build_google_small_graph", capture_graph_call)
    with pytest.raises(GraphCallObserved):
        model(config(**asdict(_tiny_config()))).init_graph()


def test_static_graph_staging_moves_nonpersistent_buffers_not_parameters():
    model = TrainingModel(TrainingConfig(latent_size=4, gnn_msg_steps=2))
    model.register_buffer("grid2mesh_senders", torch.tensor([1, 0, 1]), persistent=False)
    model.stage_static_graph(torch.device("meta"))
    assert model.grid2mesh_senders.device.type == "meta"
    assert model.grid2mesh_senders.dtype == torch.int64
    assert next(model.parameters()).device.type == "cpu"
    assert "grid2mesh_senders" not in model.state_dict()
