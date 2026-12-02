"""Platform-specific options for the 25 km rollout launcher and worker."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RolloutAdapter:
    tf32_flag: str | None = None
    comparison_config: Path | None = None
    forcing_time_decode: str = "xarray_default"

    def accepts_config(self, selected: Path, default: Path) -> bool:
        return selected.resolve() in (default.resolve(), self.comparison_config)

    def model_scope(self, args, model_type):
        """Validate direct worker flags as well as flags selected by infer.sh."""
        if args.feedback_mul_2d and (self.tf32_flag != "--feedback-mul-2d" or args.precision != "tf32"):
            raise ValueError("2D feedback requires the 910C TF32 rollout")
        if args.np26_compat:
            if self.tf32_flag != "--np26-compat" or args.precision != "tf32":
                raise ValueError("NP-26 compatibility requires the 810E TF32 rollout")
            from graphcast_compat.training_layernorm_routing import ModelLayerNormRouting
            return ModelLayerNormRouting(model_type=model_type)
        return nullcontext()


_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "flaggems"
_DEFAULT = RolloutAdapter()
_ADAPTERS = {
    "810e": RolloutAdapter(tf32_flag="--np26-compat", comparison_config=_CONFIG_DIR / "810e_np26_inference.yaml",
                           forcing_time_decode="cf_lead_units"),
    "910c": RolloutAdapter(tf32_flag="--feedback-mul-2d"),
}


def rollout_adapter(platform):
    return _ADAPTERS.get(platform, _DEFAULT)


def load_rollout_forcings(path, steps, step_hours, *, platform):
    """Decode the same lead times for Native and FlagGems on a given platform."""
    import xarray as xr

    if rollout_adapter(platform).forcing_time_decode == "xarray_default":
        return xr.open_dataset(path).load()

    import inspect
    import numpy as np
    from xarray.coding.times import CFTimedeltaCoder

    parameters = inspect.signature(CFTimedeltaCoder).parameters
    options = {"decode_via_units": True, "decode_via_dtype": False}
    supported = {key: value for key, value in options.items() if key in parameters}
    decoder = CFTimedeltaCoder(**supported) if supported else True
    with xr.open_dataset(path, decode_timedelta=decoder) as dataset:
        forcings = dataset.load()
    times = np.asarray(forcings.coords["time"].values)
    expected = np.arange(1, steps + 1) * np.timedelta64(step_hours, "h")
    if times.dtype.kind != "m" or not np.array_equal(times[:steps], expected):
        raise ValueError("NP-26 forcing lead times differ from the requested rollout")
    return forcings
