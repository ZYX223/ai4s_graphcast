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
from platform_catalog import CATALOG, default_operator_config, platform_for_backend, platform_selection, task_settings
from launch_settings import PLATFORMS, add_launch_options, machine_settings, read_path_config


CASE_FIELDS = ("inputs", "target_template", "forcings")


ROLLOUT_FIELDS = ("inputs", "target_template", "rollout_forcings")


def resolve_inputs(args):
    if getattr(args, "mode", None) == "rollout":
        if not args.case or args.smoke or args.paths:
            raise ValueError("rollout requires --case with inputs, target_template and rollout_forcings")
        paths = read_path_config(args.case, ROLLOUT_FIELDS)
        missing = set(ROLLOUT_FIELDS) - paths.keys()
        if missing:
            raise ValueError(f"{args.case}: missing {sorted(missing)}")
        return paths
    if args.case:
        paths = read_path_config(args.case, CASE_FIELDS)
        missing = set(CASE_FIELDS) - paths.keys()
        if missing:
            raise ValueError(f"{args.case}: missing {sorted(missing)}")
    elif args.paths:
        if len(args.paths) != len(CASE_FIELDS):
            raise ValueError("forecast needs inputs.nc, target_template.nc and forcings.nc")
        paths = dict(zip(CASE_FIELDS, args.paths))
    else:
        if not args.smoke and any((args.platform, args.backend, args.settings,
                                   args.physical_devices, args.output_dir, args.flaggems_source_root,
                                   getattr(args, "flaggems_config", None))):
            raise ValueError("select forecast inputs with --case, pass three NetCDF paths, or use --smoke")
        return {}
    if args.smoke or (args.case and args.paths):
        raise ValueError("choose one of --case, three NetCDF paths, or --smoke")
    return paths


def inherited(name, default):
    return os.environ.get(name) or default


def build_plan(args):
    settings = machine_settings(args)
    inputs = resolve_inputs(args)
    vendor = inherited("GRAPHCAST_BACKEND", "auto")
    device = inherited("DEVICE", "auto")
    env = {}
    mask = None
    if args.platform:
        kind, vendor, _, visibility, _ = PLATFORMS[args.platform]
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
    settings_for_task = task_settings("inference", platform)
    workload = getattr(args, "mode", None) or ("forecast" if inputs else "smoke")
    rollout = workload == "rollout"
    if (workload == "forecast" and not inputs) or (workload == "smoke" and inputs):
        raise ValueError(f"{workload}: input selection conflicts with mode")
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
        args.hardware_model = (args.hardware_model
                               or CATALOG["platforms"].get(platform, {}).get("model"))
        if not args.hardware_model:
            raise ValueError("rollout requires a specific hardware model, e.g. --platform BW1101")
        precision = precision or "tf32"
    if workload not in settings_for_task["modes"]:
        raise ValueError(f"{platform} inference does not support {workload}; supported: {settings_for_task['modes']}")

    model = CATALOG["models"].get(args.hardware_model, {})
    explicit_config = getattr(args, "flaggems_config", None)
    if explicit_config and args.backend == "native":
        raise ValueError("--flaggems-config requires FlagGems inference")
    default_backend = inherited("GRAPHCAST_FLAGOS_MODE", model.get("backend", "off"))
    backend = args.backend or ("flaggems" if explicit_config else default_backend)
    mode = "off" if backend == "native" else backend
    config = default_operator_config("inference", platform, model=args.hardware_model, mode=workload)
    if rollout and precision != "tf32":
        config = default_operator_config("inference", platform)
    manual_config = explicit_config or os.environ.get("GRAPHCAST_FLAGGEMS_CONFIG")
    operator_config = str(explicit_config.resolve()) if explicit_config else inherited("GRAPHCAST_FLAGGEMS_CONFIG", str(config))
    source = args.flaggems_source_root or (settings.get("flaggems_root") if mode == "flaggems" else None)
    if source:
        source = str(Path(source).resolve())
    else:
        source = os.environ.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", "")
    env.update(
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
    worker = "run_operational_40step_inference.py" if rollout else "run_google_small_inference.py"
    prediction_name = "rollout.nc" if rollout else "operational_25km_prediction.nc"
    report_name = "rollout.json" if rollout else "operational_25km_inference.md"
    output = inherited("OUTPUT", f"outputs/predictions/{prediction_name}")
    report = inherited("REPORT", f"outputs/reports/{report_name}")
    if args.output_dir:
        directory = args.output_dir.resolve()
        output = str(directory / "prediction.nc")
        report = str(directory / ("report.json" if rollout else "report.md"))
    weights = settings.get("inference_weights") or inherited("WEIGHTS", "data/checkpoints/google_graphcast_operational_25km_compat_state.pt")
    stats = settings.get("stats") or inherited("STATS_DIR", "stats")
    cmd = [inherited("PYTHON_BIN", "python"), f"scripts/inference/{worker}",
           "--device", device, "--config", inherited("CONFIG", "configs/inference/google_graphcast_operational_25km.yaml"),
           "--weights", weights, "--stats-dir", stats, "--output", output, "--report", report]
    if rollout:
        env["GRAPHCAST_INFERENCE_SOURCE_PROFILE"] = ""
        worker_platform = model["rollout_platform"]
        execution = "baseline" if worker_platform == "h100" else "domestic-v1"
        cmd.extend(["--platform", worker_platform, "--model-execution-profile", execution,
                    "--steps", str(steps or 40), "--step-hours", "6", "--warmup-calls", "3", "--precision", precision])
        if coverage_dir:
            cmd.extend(["--coverage-dir", str(coverage_dir.resolve())])
        if peak is None and precision == "tf32":
            policy = json.loads((ROOT / "configs/inference/rollout_metrics.json").read_text())
            peak = policy["tf32_peak_tflops_per_device"][worker_platform]
        if peak is not None:
            cmd.extend(["--peak-tflops-per-device", str(peak)])
        if mode == "flaggems":
            env["GRAPHCAST_FLAGGEMS_RECORD"] = "1"
            env["GRAPHCAST_STRICT_FLAGOS"] = "1"
            bundled_810e = worker_platform == "810e" and (ROOT / operator_config).resolve() in {
                config, ROOT / "configs/flaggems/810e_np26_inference.yaml"
            }
            if (precision == "tf32" and (not manual_config or (ROOT / operator_config).resolve() == config or bundled_810e) and not env["GRAPHCAST_FLAGGEMS_OPS"]
                    and model.get("inference_operator_configs")):
                env["GRAPHCAST_INFERENCE_SOURCE_PROFILE"] = args.hardware_model
                if worker_platform == "810e":
                    cmd.append("--np26-compat")
                elif worker_platform == "910c":
                    cmd.append("--feedback-mul-2d")
    if inputs:
        for key in (ROLLOUT_FIELDS if rollout else CASE_FIELDS):
            cmd.extend(["--" + key.replace("_", "-"), inputs[key]])
    else:
        cmd.extend(["--synthetic-grid", "tiny"])
    if not rollout and inherited("GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL", "0").lower() in ("1", "true", "yes", "on"):
        cmd.append("--fuse-post-layer-norm-residual")
    native_modes = ("off", "none", "native", "0", "false")
    return dict(mode=workload, operator_config_overridden=bool(manual_config), platform=args.platform or vendor, hardware_model=args.hardware_model, device=device,
                device_mask=mask, requested_backend="native" if mode.strip().lower() in native_modes else mode,
                resolved_backend="unverified", requested_precision=precision or "runtime_default", resolved_precision="unverified",
                inputs=dict(weights=weights, stats=stats, **inputs), outputs=dict(prediction=output, report=report),
                working_directory=str(ROOT), environment=env, launch_command=cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_launch_options(parser)
    parser.add_argument("--flaggems-config", type=Path, help="Explicit inference operator list for version comparisons")
    parser.add_argument("--mode", choices=("smoke", "forecast", "rollout"), help="Default: infer smoke/forecast from inputs")
    parser.add_argument("--steps", type=int, help="Dependent rollout leads (default 40)")
    parser.add_argument("--precision", choices=("fp32", "tf32", "bf16"), help="Rollout precision (default tf32)")
    parser.add_argument("--coverage-dir", type=Path, help="Fresh directory for the measured rollout device trace (diagnostic run)")
    parser.add_argument("--peak-tflops-per-device", type=float, help="Explicit per-device dense peak for this rollout precision")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--case", type=Path, help="Case JSON: inputs, target_template and forcings (rollout: rollout_forcings)")
    modes.add_argument("--smoke", action="store_true", help="Run the tiny synthetic check")
    parser.add_argument("--output-dir", type=Path, help="Directory for prediction.nc and report.md")
    parser.add_argument("paths", nargs="*", help="Legacy forecast: three NetCDF paths relative to the model directory")
    args = parser.parse_args()
    try:
        if args.mode == "smoke":
            args.smoke = True
        plan = build_plan(args)
        if args.dry_run:
            plan["platform_selection"] = platform_selection("inference", plan, selected_platform=args.platform)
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
        os.execvpe(cmd[0], cmd, env)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
