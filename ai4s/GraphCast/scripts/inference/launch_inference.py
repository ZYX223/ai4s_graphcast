"""Plan or launch the operational 25 km forecast. Planning uses the standard library."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from coverage_reuse import (  # noqa: E402
    configure_reuse,
    device_identity,
    find_native,
    link_native,
    native_candidates,
)
from inference.rollout_sources import source_fingerprints  # noqa: E402
from launch_settings import (  # noqa: E402
    add_launch_options,
    flaggems_source_root,
    launch_summary,
    machine_settings,
    read_path_config,
    resolve_device,
)
from operator_release import bind_release  # noqa: E402
from platform_catalog import (  # noqa: E402
    CATALOG,
    RECIPES,
    default_operator_config,
    family_model,
    operator_backend,
    platform_for_backend,
    task_settings,
)
from platforms import PLATFORMS, inference_device, inference_scope  # noqa: E402
from platforms.common import mfu_peak  # noqa: E402
from platforms.rollout import NATIVE_TRACE_ENV, rollout_adapter  # noqa: E402

ROLLOUT_FIELDS = ("inputs", "target_template", "rollout_forcings")


def inherited(name, default):
    return os.environ.get(name) or default


def build_plan(args):
    device = resolve_device(args) or inherited("DEVICE", "auto")
    args.machine = machine_settings(args)
    case = args.case or args.machine.get("inference_case_file")
    if not case:
        raise ValueError("provide --case or set inference_case_file in --settings")
    inputs = read_path_config(case, ROLLOUT_FIELDS)
    missing = set(ROLLOUT_FIELDS) - inputs.keys()
    if missing:
        raise ValueError(f"{case}: missing {sorted(missing)}")

    vendor = inherited("GRAPHCAST_BACKEND", "auto")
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
    args.hardware_model = args.hardware_model or family_model(platform)
    if not args.hardware_model:
        raise ValueError("rollout requires a specific hardware model, e.g. --platform BW1101")
    recipe = task_settings("inference", platform, model=args.hardware_model)
    if args.mode not in recipe["modes"]:
        raise ValueError(f"{platform} inference does not support {args.mode}")
    policy = json.loads((ROOT / recipe["rollout_policy"]).read_text())
    model = CATALOG["models"][args.hardware_model]
    if args.mode == "coverage":
        backend = model["backend"]
        if args.backend and args.backend != backend:
            raise ValueError("--mode coverage selects its own backends; omit --backend")
    else:
        override = args.backend or (
            "flaggems" if args.flaggems_config else os.getenv("GRAPHCAST_FLAGOS_MODE")
        )
        backend = operator_backend(args.hardware_model, override).strip().lower()
    if args.flaggems_config and backend == "native":
        raise ValueError("--flaggems-config requires FlagGems inference")

    def route(implementation):
        plan = dict(
            mode=args.mode,
            platform=platform,
            hardware_model=args.hardware_model,
            device=device,
            device_mask=mask,
            environment=dict(env, GRAPHCAST_BACKEND=vendor),
            working_directory=str(ROOT),
            **selection,
        )
        configure_rollout(plan, args, implementation, inputs, recipe, policy)
        bind_release("inference", plan, selected_platform=platform, dry_run=args.dry_run)
        return plan

    plan = route(backend)
    if args.mode == "coverage" and backend == "flaggems":
        plan["native_control"] = route("native")
    configure_reuse(args, plan, "native")
    return plan


def configure_rollout(plan, args, backend, inputs, recipe, policy):
    env = plan["environment"]
    settings = args.machine
    precision = policy["precision"]
    worker_platform = CATALOG["models"][args.hardware_model]["rollout_platform"]
    adapter = rollout_adapter(worker_platform)
    explicit_config = args.flaggems_config if backend == "flaggems" else None
    mode = "off" if backend == "native" else backend
    config = default_operator_config(
        "inference",
        plan["platform"],
        model=args.hardware_model,
        mode=args.mode,
        precision=precision,
    )
    operator_config = (
        str(explicit_config.resolve())
        if explicit_config
        else inherited("GRAPHCAST_FLAGGEMS_CONFIG", str(config))
    )
    source = flaggems_source_root(args, mode) if mode == "flaggems" else None
    fusions = recipe["operators"].get("fusions", {})
    env.update(
        GRAPHCAST_INFERENCE_SOURCE_PROFILE="",
        GRAPHCAST_INFERENCE_HISTORICAL_REFERENCE="",
        GRAPHCAST_GATHER_MODE=inherited("GRAPHCAST_GATHER_MODE", "advanced_index"),
        GRAPHCAST_ROLLOUT_FUSIONS="",
        GRAPHCAST_FLAGOS_MODE=mode,
        GRAPHCAST_FLAGGEMS_CONFIG=operator_config,
        GRAPHCAST_FLAGGEMS_OPS=""
        if explicit_config
        else os.environ.get("GRAPHCAST_FLAGGEMS_OPS", ""),
        GRAPHCAST_FLAGGEMS_VARIANT=inherited("GRAPHCAST_FLAGGEMS_VARIANT", "installed"),
        FLAGGEMS_RUNTIME_DEST=inherited(
            "FLAGGEMS_RUNTIME_DEST", str(ROOT / "third_party/flaggems-runtime")
        ),
        GRAPHCAST_FLAGGEMS_SOURCE_ROOT=str(Path(source).resolve())
        if source
        else os.getenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", ""),
        GRAPHCAST_STRICT_FLAGOS="1"
        if mode == "flaggems"
        else inherited("GRAPHCAST_STRICT_FLAGOS", "0"),
        **adapter.tf32_environment,
    )
    selected_config = (ROOT / operator_config).resolve()
    registered = (
        selected_config in (config.resolve(), adapter.comparison_config)
        and mode == "flaggems"
        and operator_backend(args.hardware_model) == "flaggems"
        and not env["GRAPHCAST_FLAGGEMS_OPS"]
    )
    residual = fusions.get("post_layer_norm_residual", {})
    default_residual = registered and residual.get("rollout_default")
    env["GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL"] = (
        inherited("GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL", "1" if default_residual else "0")
        if mode == "flaggems"
        else "0"
    )
    if registered:
        env["GRAPHCAST_INFERENCE_SOURCE_PROFILE"] = args.hardware_model
        env["GRAPHCAST_ROLLOUT_FUSIONS"] = ",".join(
            name for name in fusions if name != "post_layer_norm_residual"
        )

    directory = args.output_dir
    if args.mode == "coverage":
        directory = (directory or ROOT / "outputs/coverage") / backend
        if backend == "native":
            env.update(NATIVE_TRACE_ENV.get(worker_platform, {}))
    if directory:
        directory = directory.resolve()
        output, report = str(directory / "prediction.nc"), str(directory / "report.json")
    else:
        output = inherited("OUTPUT", "outputs/predictions/rollout.nc")
        report = inherited("REPORT", "outputs/reports/rollout.json")
    peak, basis = mfu_peak(args.hardware_model)
    worker = recipe["modes"][args.mode]
    weights = settings.get("inference_weights") or inherited(
        "WEIGHTS", "data/checkpoints/google_graphcast_operational_25km_compat_state.pt"
    )
    stats = settings.get("stats_dir") or inherited("STATS_DIR", "stats")
    cmd = [
        inherited("PYTHON_BIN", "python"),
        f"scripts/inference/{worker}",
        "--device",
        plan["device"],
        "--config",
        inherited("CONFIG", recipe["workload"]),
        "--weights",
        weights,
        "--stats-dir",
        stats,
        "--output",
        output,
        "--report",
        report,
        "--platform",
        worker_platform,
        "--model-execution-profile",
        adapter.execution_profile,
        "--steps",
        str(policy["steps"]),
        "--step-hours",
        str(policy["step_hours"]),
        "--warmup-calls",
        str(policy["warmup_calls"]),
        "--precision",
        precision,
    ]
    outputs = {"prediction": output, "report": report}
    if args.mode == "coverage":
        outputs["trace"] = str(directory / "trace")
        cmd.extend(["--coverage-dir", outputs["trace"]])
    cmd.extend(["--peak-tflops-per-device", str(peak)])
    if mode == "flaggems":
        env["GRAPHCAST_FLAGGEMS_RECORD"] = "1"
        if registered and adapter.tf32_flag:
            plan["rollout_route"] = adapter.tf32_flag
            cmd.append(adapter.tf32_flag)
    for key in ROLLOUT_FIELDS:
        cmd.extend(["--" + key.replace("_", "-"), inputs[key]])
    plan.update(
        peak_tflops_per_device=peak,
        peak_tflops_source=basis,
        requested_backend="native" if mode in ("off", "none", "native", "0", "false") else mode,
        resolved_backend="unverified",
        requested_precision=precision,
        resolved_precision="unverified",
        inputs=dict(weights=weights, stats=stats, **inputs),
        outputs=outputs,
        launch_command=cmd,
        rollout_execution=adapter.execution_options(precision),
    )


def collect_pair(plan, env):
    """Return True if FlagGems ran already while checking for a compatible Native trace."""
    control = plan["native_control"]
    visibility = PLATFORMS[plan["platform"]].visibility
    env["GRAPHCAST_COVERAGE_DEVICE"] = json.dumps(device_identity(env.get(visibility)))
    trace = Path(control["outputs"]["trace"])
    if trace.exists():
        raise FileExistsError(f"coverage directory must be fresh: {trace}")
    if source := control.get("reuse_from"):
        trace.parent.parent.mkdir(parents=True, exist_ok=True)
        link_native(source, trace.parent)
        env["GRAPHCAST_REUSE_NATIVE"] = str(trace)
        return False

    candidates = native_candidates(control, trace.parent, "native/trace/capture.json")
    if candidates:
        # The worker resolves the actual device, runtime, inputs and execution profile.
        print(launch_summary(plan), flush=True)
        subprocess.run(plan["launch_command"], env=env, check=True)
        sys.path.insert(0, str(ROOT / "src/graphcast_compat"))
        from operator_coverage import verified_manifest

        actual = verified_manifest(plan["outputs"]["trace"])
        if (
            actual["mode"] != "flagos"
            or actual["rank"] != 0
            or "device_identity" not in actual["contract"]
        ):
            raise ValueError("Expected a single-device FlagGems coverage capture")
        source, _ = find_native(
            candidates, lambda side: verified_manifest(side / "trace", native_for=actual)
        )
        if source:
            link_native(source, trace.parent)
            return True

    native_env = {**os.environ, **control["environment"]}
    native_env["GRAPHCAST_COVERAGE_DEVICE"] = env["GRAPHCAST_COVERAGE_DEVICE"]
    if visibility in env:
        native_env[visibility] = env[visibility]
    print("COLLECT Native", flush=True)
    print(launch_summary(control), flush=True)
    subprocess.run(control["launch_command"], env=native_env, check=True)
    return bool(candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_launch_options(parser)
    parser.add_argument(
        "--mode",
        choices=tuple(RECIPES["inference"]["standard"]["modes"]),
        default="rollout",
        help="40-step rollout (default) or separate Native and FlagGems traces (H100 Native only)",
    )
    parser.add_argument("--case", type=Path, help="Override the rollout case from machine settings")
    parser.add_argument(
        "--output-dir", type=Path, help="Output directory; coverage separates native/ and flaggems/"
    )
    parser.add_argument(
        "--flaggems-config",
        type=Path,
        help="Explicit inference operator list for version comparisons",
    )
    args = parser.parse_args()
    try:
        plan = build_plan(args)
        if args.dry_run:
            plan["source"] = source_fingerprints(ROOT)
            print(json.dumps(plan, sort_keys=True))
            return
        os.chdir(ROOT)
        env = {**os.environ, **plan["environment"]}
        env.pop("GRAPHCAST_REUSE_NATIVE", None)
        source = env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"]
        if source and plan["requested_backend"] == "flaggems":
            env["PYTHONPATH"] = str(Path(source) / "src") + os.pathsep + env.get("PYTHONPATH", "")
        with inference_scope(plan, env):
            if "native_control" in plan and collect_pair(plan, env):
                return
            print(launch_summary(plan), flush=True)
            cmd = plan["launch_command"]
            os.execvpe(cmd[0], cmd, env)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
