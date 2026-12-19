"""810E training defaults, device selection and rollout compatibility."""

import os


def training_defaults(args, values, env):
    env.update(
        GRAPHCAST_SKIP_PROCESS_GROUP_TEARDOWN="1",
        GRAPHCAST_BYPASS_STATIC_DESTRUCTORS_ON_SUCCESS="1",
    )
    values.update(
        single_step_rollout_checkpoint="enabled",
        mesh2grid_stage_device="mesh_second",
        mesh2grid_stage_checkpoint="enabled",
    )


def clip_adapter(torch, flag_gems, metadata, *, annotation=None):
    from graphcast_compat.ptg_clip_routing import ClipRoutes

    from .common import ScopedRoutingAdapter

    return ScopedRoutingAdapter(ClipRoutes(torch, flag_gems, annotation), metadata)


def inference_device(device, requested, env):
    from . import ppu_devices

    if device not in ("auto", "cuda", "cuda:0"):
        raise ValueError(f"DEVICE={device} conflicts with single-device 810E inference")
    inherited = os.environ.get(ppu_devices.MASK)
    policy = ppu_devices.selection_policy(requested, inherited)
    return (
        "cuda" if device == "auto" else device,
        env.get(ppu_devices.MASK, inherited),
        {"device_selection": policy},
    )


def inference_scope(plan, env):
    from . import ppu_devices

    return ppu_devices.select_for_worker(plan["device_selection"], env)


def np26_registrar(config, *, full_config_by_func, **options):
    """Keep the NP-26 forward while leaving the PPU training bindings intact."""
    from flag_gems import registrar
    from flag_gems.ops import native_layer_norm

    bindings = full_config_by_func.copy()
    bindings["native_layer_norm"] = [("native_layer_norm", native_layer_norm)]
    return registrar(config, full_config_by_func=bindings, **options)


def layernorm_scope(model_type):
    from graphcast_compat.training_layernorm_routing import ModelLayerNormRouting

    return ModelLayerNormRouting(model_type=model_type)


def load_forcings(path, steps, step_hours):
    import inspect

    import numpy as np
    import xarray as xr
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
