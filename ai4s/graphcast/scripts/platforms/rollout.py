"""Platform-specific options for the 25 km rollout launcher and worker."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from . import ascend910c, ptg810e, s5000


@dataclass(frozen=True)
class RolloutAdapter:
    tf32_flag: str | None = None
    comparison_config: Path | None = None
    forcing_time_decode: str = "xarray_default"
    execution_profile: str = "domestic-v1"
    index_add_execution: str = "inline"
    report_cuda_device: bool = False

    def accepts_config(self, selected: Path, default: Path) -> bool:
        return selected.resolve() == default.resolve() or (
            self.comparison_config is not None and selected.resolve() == self.comparison_config.resolve()
        )

    def model_scope(self, args, model_type):
        """Validate direct worker flags as well as flags selected by infer.sh."""
        if args.feedback_mul_2d and (self.tf32_flag != ascend910c.ROLLOUT_FLAG or args.precision != "tf32"):
            raise ValueError("2D feedback requires the 910C TF32 rollout")
        if args.np26_compat:
            if self.tf32_flag != ptg810e.ROLLOUT_FLAG or args.precision != "tf32":
                raise ValueError("NP-26 compatibility requires the 810E TF32 rollout")
            return ptg810e.layernorm_scope(model_type)
        return nullcontext()


_DEFAULT = RolloutAdapter()
_ADAPTERS = {
    "h100": RolloutAdapter(execution_profile="baseline", report_cuda_device=True),
    "s5000": RolloutAdapter(index_add_execution=s5000.INDEX_ADD_EXECUTION),
    "810e": RolloutAdapter(ptg810e.ROLLOUT_FLAG, ptg810e.COMPARISON_CONFIG, "cf_lead_units"),
    "910c": RolloutAdapter(ascend910c.ROLLOUT_FLAG),
}


COMPARISON_CONFIGS = frozenset(a.comparison_config for a in _ADAPTERS.values() if a.comparison_config)
ROUTE_FLAGS = frozenset(a.tf32_flag for a in _ADAPTERS.values() if a.tf32_flag)
EXECUTION_PROFILES = {
    "baseline": dict(edge_input_projection="concatenated", grid2mesh_edge_chunk_size=None,
                     mesh2grid_edge_chunk_size=None, mesh2grid_full_grid_fast_path=False),
    "domestic-v1": dict(edge_input_projection="factorized", grid2mesh_edge_chunk_size=131072,
                        mesh2grid_edge_chunk_size=131072, mesh2grid_full_grid_fast_path=True),
}


def add_route_arguments(parser):
    parser.add_argument(ascend910c.ROLLOUT_FLAG, action="store_true", help="910C batch-one TF32 feedback view")
    parser.add_argument(ptg810e.ROLLOUT_FLAG, action="store_true",
                        help="Enable the NP-26 FlagGems model LayerNorm route")


def rollout_adapter(platform):
    return _ADAPTERS.get(platform, _DEFAULT)


def load_rollout_forcings(path, steps, step_hours, *, platform):
    """Decode the same lead times for Native and FlagGems on a given platform."""
    import xarray as xr

    if rollout_adapter(platform).forcing_time_decode == "cf_lead_units":
        return ptg810e.load_forcings(path, steps, step_hours)
    return xr.open_dataset(path).load()
