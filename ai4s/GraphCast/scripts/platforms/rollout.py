"""Platform-specific options for the 25 km rollout launcher and worker."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from . import ascend910c, ptg810e
from .common import CATALOG, CONFIGS, operator_document, reference_environment


@dataclass(frozen=True)
class RolloutAdapter:
    tf32_flag: str | None = None
    comparison_config: Path | None = None
    forcing_time_decode: str = "xarray_default"
    execution_profile: str = "domestic-v1"
    index_add_execution: str = "inline"
    report_cuda_device: bool = False
    tf32_overrides: dict | None = None
    tf32_environment: dict[str, str] = field(default_factory=dict)
    tf32_reference: dict | None = None

    def verify_tf32_runtime(self, runtime):
        if not self.tf32_reference:
            return
        # FlagTree distributes the triton module. Its distribution and import versions differ.
        installed = runtime["versions"]
        imported = runtime["imported_versions"]
        for name, expected in self.tf32_reference["versions"].items():
            actual = (installed if name == "flagtree" else imported).get(name)
            if actual != expected:
                raise ValueError(f"TF32 rollout requires {name} {expected}, got {actual}. "
                                 f"Use {self.tf32_reference['image']} with the inference "
                                 f"environment at {self.tf32_reference['mount']} and "
                                 f"MACA {self.tf32_reference['maca']} at {self.tf32_reference['maca_mount']}")

    def execution_options(self, precision):
        options = dict(EXECUTION_PROFILES[self.execution_profile], index_add_execution=self.index_add_execution)
        if precision == "tf32" and self.tf32_overrides:
            options.update(self.tf32_overrides)
        return options

    def model_scope(self, args, model_type):
        """Validate direct worker flags as well as flags selected by infer.sh."""
        if args.feedback_mul_2d and (args.platform != "910c" or args.precision != "tf32"):
            raise ValueError("2D feedback requires the 910C TF32 rollout")
        if args.np26_compat:
            if args.platform != "810e" or args.precision != "tf32":
                raise ValueError("NP-26 compatibility requires the 810E TF32 rollout")
            return ptg810e.layernorm_scope(model_type)
        return nullcontext()


# The C550 image auto-loads FlagCX on torch import. Disable it only for the Native trace.
NATIVE_TRACE_ENV = {"c550": {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}}

ROLLOUT_MODELS = {spec["rollout_platform"]: model for model, spec in CATALOG["models"].items()}
EXECUTION_PROFILES = {
    "baseline": dict(edge_input_projection="concatenated", grid2mesh_edge_chunk_size=None,
                     mesh2grid_edge_chunk_size=None, mesh2grid_full_grid_fast_path=False),
    "domestic-v1": dict(edge_input_projection="factorized", grid2mesh_edge_chunk_size=131072,
                        mesh2grid_edge_chunk_size=131072, mesh2grid_full_grid_fast_path=True),
}


def rollout_registrar(args):
    if args.np26_compat:
        return ptg810e.np26_registrar
    if args.platform == "910c":
        return ascend910c.rollout_registrar
    return None


def add_route_arguments(parser):
    parser.add_argument("--feedback-mul-2d", action="store_true", help="910C batch-one TF32 feedback view")
    parser.add_argument("--np26-compat", action="store_true",
                        help="Enable the NP-26 FlagGems model LayerNorm route")


@cache
def rollout_adapter(platform):
    if platform == "h100":
        return RolloutAdapter(execution_profile="baseline", report_cuda_device=True)
    model = ROLLOUT_MODELS.get(platform)
    doc = operator_document(model)
    options = dict(doc.get("inference", {}).get("rollout", {}))
    if "comparison_config" in options:
        options["comparison_config"] = (CONFIGS.parent / options["comparison_config"]).resolve()
    return RolloutAdapter(tf32_reference=reference_environment(model, "inference"), **options)


def load_rollout_forcings(path, steps, step_hours, *, platform):
    """Decode the same lead times for Native and FlagGems on a given platform."""
    import xarray as xr

    if rollout_adapter(platform).forcing_time_decode == "cf_lead_units":
        return ptg810e.load_forcings(path, steps, step_hours)
    return xr.open_dataset(path).load()
