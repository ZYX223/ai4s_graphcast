"""Plan or launch the operational 25 km forecast. Planning uses the standard library."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from platform_catalog import (
    CATALOG, RECIPES, default_operator_config, family_model, operator_backend, platform_for_backend,
    platform_selection, task_settings,
)
from launch_settings import add_launch_options, machine_settings, read_path_config
from operator_release import bind_release, preview_operators
from platforms import PLATFORMS, inference_device, inference_scope
from platforms.rollout import rollout_adapter
from inference.report_operator_reference import report_operator_reference


CASE_FIELDS = ("inputs", "target_template", "forcings")
ROLLOUT_FIELDS = ("inputs", "target_template", "rollout_forcings")


def resolve_inputs(args, default_case=None):
    requested_mode = getattr(args, "mode", None)
    smoke = args.smoke or requested_mode == "smoke"
    if (smoke and (args.case or args.paths)) or (args.case and args.paths):
        raise ValueError("choose one of --case, three NetCDF paths, or --smoke")
    case = args.case
    if not (case or args.paths or smoke):
        case = default_case
    if case:
        paths = read_path_config(case, (*CASE_FIELDS, "rollout_forcings"))
        if "forcings" in paths and "rollout_forcings" in paths:
            raise ValueError(f"{case}: choose forcings for forecast or rollout_forcings for rollout")
        workload = "rollout" if "rollout_forcings" in paths else "forecast"
        fields = ROLLOUT_FIELDS if workload == "rollout" else CASE_FIELDS
        missing = set(fields) - paths.keys()
        if missing:
            raise ValueError(f"{case}: missing {sorted(missing)}")
    elif args.paths:
        if len(args.paths) != len(CASE_FIELDS):
            raise ValueError("forecast needs inputs.nc, target_template.nc and forcings.nc")
        workload = "forecast"
        paths = dict(zip(CASE_FIELDS, args.paths))
    else:
        if not smoke and any((args.platform, args.backend, args.settings, args.physical_devices,
                              args.output_dir, args.flaggems_source_root, getattr(args, "flaggems_config", None))):
            raise ValueError("provide --case, inference_case_file in settings, three NetCDF paths, or --smoke")
        workload, paths = "smoke", {}
    if requested_mode and requested_mode != workload:
        raise ValueError(f"--mode {requested_mode} conflicts with the selected {workload} inputs")
    return workload, paths


def inherited(name, default):
    return os.environ.get(name) or default


def build_plan(args):
    settings = machine_settings(args)
    args.machine = settings
    workload, inputs = resolve_inputs(args, settings.get("inference_case_file"))
    vendor = inherited("GRAPHCAST_BACKEND", "auto")
    device = inherited("DEVICE", "auto")
    env = {}
    mask = None
    if args.platform:
        hardware = PLATFORMS[args.platform]
        kind, vendor, visibility = hardware.device, hardware.vendor, hardware.visibility
        if device != "auto" and device.split(":")[0] != kind:
            raise ValueError(f"DEVICE={device} conflicts with --platform {args.platform}")
        if args.physical_devices is not None:
            if not args.physical_devices.strip() or "," in args.physical_devices:
                raise ValueError("inference selects one device in the launch environment")
            if device not in ("auto", kind, kind + ":0"):
                raise ValueError(f"DEVICE={device} is outside the selected single-device mask")
            env[visibility] = args.physical_devices
        mask = env.get(visibility, os.environ.get(visibility))
        device = kind if device == "auto" else device
    elif args.physical_devices is not None:
        raise ValueError("--physical-devices requires a platform in --settings or --platform")

    platform = args.platform or platform_for_backend(vendor)
    device, mask, selection = inference_device(platform, device, mask, args.physical_devices, env)
    rollout = workload == "rollout"
    steps = getattr(args, "steps", None)
    precision = getattr(args, "precision", None)
    if not rollout and (steps is not None or precision):
        raise ValueError("--steps and --precision apply to rollout")
    coverage_dir = getattr(args, "coverage_dir", None)
    peak = getattr(args, "peak_tflops_per_device", None)
    if (coverage_dir or peak is not None) and not rollout:
        raise ValueError("coverage and peak settings require rollout")
    if peak is not None and (not math.isfinite(peak) or peak <= 0):
        raise ValueError("explicit peak must be finite and positive")
    if steps is not None and steps < 1:
        raise ValueError("--steps must be positive")
    if rollout:
        args.hardware_model = args.hardware_model or family_model(platform)
        if not args.hardware_model:
            raise ValueError("rollout requires a specific hardware model, e.g. --platform BW1101")
    settings_for_task = task_settings("inference", platform, model=args.hardware_model)
    if workload not in settings_for_task["modes"]:
        raise ValueError(f"{platform} inference does not support {workload}; supported: {settings_for_task['modes']}")

    if rollout:
        policy = json.loads((ROOT / settings_for_task["rollout_policy"]).read_text())
        precision = precision or policy["precision"]
        steps = steps or policy["steps"]

    model = CATALOG["models"].get(args.hardware_model, {})
    explicit_config = getattr(args, "flaggems_config", None)
    if explicit_config and args.backend == "native":
        raise ValueError("--flaggems-config requires FlagGems inference")
    override = args.backend or ("flaggems" if explicit_config else os.environ.get("GRAPHCAST_FLAGOS_MODE"))
    backend = operator_backend(args.hardware_model, override)
    mode = "off" if backend == "native" else backend
    config = default_operator_config("inference", platform, model=args.hardware_model, mode=workload, precision=precision)
    manual_config = explicit_config or os.environ.get("GRAPHCAST_FLAGGEMS_CONFIG")
    operator_config = str(explicit_config.resolve()) if explicit_config else inherited("GRAPHCAST_FLAGGEMS_CONFIG", str(config))
    source = args.flaggems_source_root or ((settings.get("inference_flaggems_source_root") or settings.get("flaggems_source_root")) if mode == "flaggems" else None)
    if source:
        source = str(Path(source).resolve())
    else:
        source = os.environ.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", "")
    fusion = settings_for_task["operators"]["fusions"]["post_layer_norm_residual"]
    residual = inherited(fusion["enable_env"], "1" if fusion["default"] else "0")
    env.update(
        GRAPHCAST_INFERENCE_SOURCE_PROFILE="",
        GRAPHCAST_INFERENCE_HISTORICAL_REFERENCE="",
        GRAPHCAST_GATHER_MODE=inherited("GRAPHCAST_GATHER_MODE", "advanced_index"),
        GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL=residual,
        GRAPHCAST_BACKEND=vendor,
        GRAPHCAST_FLAGOS_MODE=mode,
        GRAPHCAST_FLAGGEMS_CONFIG=operator_config,
        GRAPHCAST_FLAGGEMS_OPS="" if explicit_config else os.environ.get("GRAPHCAST_FLAGGEMS_OPS", ""),
        GRAPHCAST_FLAGGEMS_VARIANT=inherited("GRAPHCAST_FLAGGEMS_VARIANT", "installed"),
        FLAGGEMS_RUNTIME_DEST=inherited("FLAGGEMS_RUNTIME_DEST", str(ROOT / "third_party/flaggems-runtime")),
        GRAPHCAST_FLAGGEMS_SOURCE_ROOT=source,
        GRAPHCAST_STRICT_FLAGOS="1" if mode == "flaggems" and (args.backend or args.hardware_model or explicit_config)
        else inherited("GRAPHCAST_STRICT_FLAGOS", "0"),
    )
    # Select source checks independently of the TF32-only model routes.
    selected_config = (ROOT / operator_config).resolve()
    use_model_sources = (mode == "flaggems" and operator_backend(args.hardware_model) == "flaggems"
                         and not env["GRAPHCAST_FLAGGEMS_OPS"])
    if use_model_sources and selected_config == (ROOT / RECIPES["inference"]["standard"]["operators"]["list"]).resolve():
        env["GRAPHCAST_INFERENCE_SOURCE_PROFILE"] = args.hardware_model
    worker = settings_for_task["modes"][workload]
    prediction_name = "rollout.nc" if rollout else "operational_25km_prediction.nc"
    report_name = "rollout.json" if rollout else "operational_25km_inference.md"
    output = inherited("OUTPUT", f"outputs/predictions/{prediction_name}")
    report = inherited("REPORT", f"outputs/reports/{report_name}")
    if args.output_dir:
        directory = args.output_dir.resolve()
        output = str(directory / "prediction.nc")
        report = str(directory / ("report.json" if rollout else "report.md"))
    weights = settings.get("inference_weights") or inherited("WEIGHTS", "data/checkpoints/google_graphcast_operational_25km_compat_state.pt")
    stats = settings.get("stats_dir") or inherited("STATS_DIR", "stats")
    cmd = [inherited("PYTHON_BIN", "python"), f"scripts/inference/{worker}",
           "--device", device, "--config", inherited("CONFIG", settings_for_task["workload"]),
           "--weights", weights, "--stats-dir", stats, "--output", output, "--report", report]
    if rollout:
        worker_platform = model["rollout_platform"]
        adapter = rollout_adapter(worker_platform)
        execution = adapter.execution_profile
        cmd.extend(["--platform", worker_platform, "--model-execution-profile", execution,
                    "--steps", str(steps), "--step-hours", str(policy["step_hours"]),
                    "--warmup-calls", str(policy["warmup_calls"]), "--precision", precision])
        if coverage_dir:
            cmd.extend(["--coverage-dir", str(coverage_dir.resolve())])
        if peak is None and precision == "tf32":
            peak = policy["tf32_peak_tflops_per_device"][worker_platform]
        if peak is not None:
            cmd.extend(["--peak-tflops-per-device", str(peak)])
        if mode == "flaggems":
            env["GRAPHCAST_FLAGGEMS_RECORD"] = "1"
            env["GRAPHCAST_STRICT_FLAGOS"] = "1"
            if (precision == "tf32" and use_model_sources
                    and adapter.accepts_config(selected_config, ROOT / RECIPES["inference"]["standard"]["operators"]["rollout_tf32_list"])):
                env["GRAPHCAST_INFERENCE_SOURCE_PROFILE"] = args.hardware_model
                if (steps == 40 and (ROOT / operator_config).resolve() == config.resolve()
                        and env["GRAPHCAST_FLAGGEMS_VARIANT"] == "installed"
                        and env["GRAPHCAST_GATHER_MODE"] == "advanced_index"):
                    selection["historical_operator_reference"] = report_operator_reference(args.hardware_model)
                    env["GRAPHCAST_INFERENCE_HISTORICAL_REFERENCE"] = args.hardware_model
                if adapter.tf32_flag:
                    cmd.append(adapter.tf32_flag)
    if inputs:
        for key in (ROLLOUT_FIELDS if rollout else CASE_FIELDS):
            cmd.extend(["--" + key.replace("_", "-"), inputs[key]])
    else:
        cmd.extend(["--synthetic-grid", "tiny"])
    if not rollout and residual.lower() in ("1", "true", "yes", "on"):
        cmd.append("--fuse-post-layer-norm-residual")
    native_modes = ("off", "none", "native", "0", "false")
    return dict(mode=workload, operator_config_overridden=bool(manual_config), platform=args.platform or vendor, hardware_model=args.hardware_model, device=device,
                device_mask=mask, requested_backend="native" if mode.strip().lower() in native_modes else mode,
                resolved_backend="unverified", requested_precision=precision or "runtime_default", resolved_precision="unverified",
                inputs=dict(weights=weights, stats=stats, **inputs), outputs=dict(prediction=output, report=report),
                working_directory=str(ROOT), environment=env, launch_command=cmd, **selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_launch_options(parser)
    parser.add_argument("--flaggems-config", type=Path, help="Explicit inference operator list for version comparisons")
    parser.add_argument("--mode", choices=tuple(dict.fromkeys(mode for recipe in RECIPES["inference"].values() for mode in recipe["modes"])), help="Default: infer the mode from the selected inputs")
    parser.add_argument("--steps", type=int, help="Override the number of dependent leads in the rollout recipe")
    parser.add_argument("--precision", choices=("fp32", "tf32", "bf16"), help="Override the rollout recipe precision, e.g. fp32 for a numerical comparison")
    parser.add_argument("--coverage-dir", type=Path, help="Fresh directory for the measured rollout device trace (diagnostic run)")
    parser.add_argument("--peak-tflops-per-device", type=float, help="Explicit per-device dense peak for this rollout precision")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--case", type=Path, help="Override inference_case_file from settings. Use forcings for forecast or rollout_forcings for rollout")
    modes.add_argument("--smoke", action="store_true", help="Run the tiny synthetic check")
    parser.add_argument("--output-dir", type=Path, help="Directory for prediction.nc and report.md")
    parser.add_argument("paths", nargs="*", help="Legacy forecast: three NetCDF paths relative to the model directory")
    args = parser.parse_args()
    try:
        plan = build_plan(args)
        selected = platform_selection("inference", plan, selected_platform=args.platform)
        bind_release("inference", args, plan, selected)
        if args.dry_run or args.write_operator_lock:
            selected["operators"] = preview_operators("inference", plan, selected)
            plan["platform_selection"] = selected
            print(json.dumps(plan, sort_keys=True))
            return
        os.chdir(ROOT)
        env = {**os.environ, **plan["environment"]}
        source = env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"]
        if source:
            src = Path(source) / "src"
            if not (src / "flag_gems/__init__.py").is_file():
                raise ValueError(f"invalid GRAPHCAST_FLAGGEMS_SOURCE_ROOT: {source}")
            env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
        for directory in ("outputs/predictions", "outputs/reports", "outputs/logs"):
            (ROOT / directory).mkdir(parents=True, exist_ok=True)
        cmd = plan["launch_command"]
        print("running:", shlex.join(cmd), flush=True)
        print(f"requested backend: {env['GRAPHCAST_BACKEND']} / {plan['requested_backend']}", flush=True)
        with inference_scope(plan, env):
            os.execvpe(cmd[0], cmd, env)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
