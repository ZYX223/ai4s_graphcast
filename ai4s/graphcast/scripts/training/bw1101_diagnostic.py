"""Bind the BW1101 writeback source and device helpers for training and diagnostics."""
import json
import os
from pathlib import Path
import subprocess
import sys

from bw1101_formal import validate_course
from training_profile import digest, load_profile, verify_tree


def configure_sampling(args, values):
    if args.mode not in ("short8", "coverage"):
        raise ValueError("the BW1101 writeback recipe supports short8 and coverage")
    if (args.max_updates is not None or args.resume_checkpoint or args.profile_hotspots
            or args.physical_devices not in (None, "0") or args.peak_tflops_per_device
            or args.peak_tflops_source != "unavailable" or sys.flags.optimize
            or os.environ.get("PYTHONOPTIMIZE") or os.environ.get("WORLD_SIZE", "1") != "1"
            or os.environ.get("RANK", "0") != "0"):
        raise ValueError("BW diagnostic requires original initialization, schedule, physical 0 and one rank")
    timing = args.mode == "short8"
    rollouts = [1, 1, 1, 6, 6, 6, 12, 12, 12] if timing else [1, *range(1, 13)]
    out = Path(args.output_dir).resolve()
    values.update(stop_after_global_step=len(rollouts), checkpoint_every_steps=10000,
                  run_dir=str(out / "run"), save_checkpoint=str(out / "FORBIDDEN-new-checkpoint.pt"))
    # Keep the frozen engine cap of nine. The native-dW sampler always stops at eight.
    _, runtime = load_profile(args.training_profile)
    budget = runtime["diagnostics"][args.mode].get("max_updates", len(rollouts))
    return dict(rollout_budget=rollouts[:budget], min_updates=8 if timing else 13, max_updates=budget,
                curve_prediction_only=timing, checkpoint_written=False)


def configure_worker(args, contract, recipe, runtime):
    output = Path(args.output_dir).resolve()
    env = contract["environment"]
    env.update(recipe["environment"])
    env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] = str(Path(args.flaggems_source_root).resolve()) if args.flaggems_source_root else ""
    for key, leaf in (("FLAGGEMS_CACHE_DIR", "flaggems"), ("TRITON_CACHE_DIR", "triton"), ("XDG_CACHE_HOME", "xdg")):
        env[key] = str(output / "cache" / leaf)
    formal = args.mode == "train"
    if formal:
        if (args.max_updates != 38 or args.profile_hotspots or args.physical_devices not in (None, "0")
                or sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE")
                or any(os.environ.get(k, v) != v for k, v in
                       (("WORLD_SIZE", "1"), ("LOCAL_WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")))):
            raise ValueError("BW writeback train requires a fresh single-rank 38-update course on physical 0")
        argv = contract["engine_argv"]
        argv[argv.index("--run-dir") + 1] = str(output / "run")
        argv[argv.index("--save-checkpoint") + 1] = str(output / "run/final_checkpoint.pt")
    # The short8 bundle pins the writeback source, model and numerical adapters.
    # Only the diagnostics use its sampling worker.
    spec = runtime["diagnostics"]["short8" if formal else args.mode]
    package = args.diagnostic_runtime.resolve() if args.diagnostic_runtime else Path("<diagnostic-runtime>")
    bundle = package / spec["directory"] / "bundle"
    worker = Path(__file__).with_name("bw1101_formal.py") if formal else bundle / "worker.py"
    contract["launch_command"] = [sys.executable, "-S", str(bundle / "bootstrap.py"),
                                  str(worker), "--plan", str(output / "launch.json")]
    if getattr(args, "operator_lock", None) or (getattr(args, "machine", None) or {}).get("training_operator_lock"):
        contract["launch_command"].insert(3, str(Path(__file__).with_name("locked_worker.py")))
    contract["training_profile"] = dict(name=args.training_profile, adapters=recipe["adapters"],
        accepted_source_manifest_sha256=runtime["accepted_manifest_sha256"],
        diagnostic_manifest_sha256=spec["manifest_sha256"], hardware_validated=False)
    if "native_dw" in runtime:
        contract["training_profile"]["native_dw"] = runtime["native_dw"]
    return contract


def read(path):
    return json.loads(Path(path).read_text())


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"source or input drift: {path}")


def prepare(args, contract):
    if not all((args.diagnostic_runtime, args.flaggems_source_root, args.corpus, args.stats, args.pretrained_checkpoint)):
        raise ValueError("BW1101 needs --diagnostic-runtime, FlagGems source, corpus, stats and initial weights")
    _, policy = load_profile(args.training_profile)
    formal = args.mode == "train"
    spec = policy["diagnostics"]["short8" if formal else args.mode]
    package = args.diagnostic_runtime.resolve()
    bundle = package / spec["directory"] / "bundle"
    require_hash(bundle / "bundle-manifest.json", spec["manifest_sha256"])
    verify_tree(bundle, read(bundle / "bundle-manifest.json"), reject_unlisted=False)
    old = read(bundle / "candidate-plan.json")
    cfg = read(bundle / "config.json")
    model, source, out = Path(old["model"]), Path(args.flaggems_source_root).resolve(), Path(args.output_dir).resolve()
    if source != Path(old["new_source"]).resolve():
        raise ValueError("the pinned BW bootstrap requires its original source mount")
    for protected in (model, source, package, Path(args.corpus).resolve().parent, Path(args.stats).resolve()):
        if out == protected or out in protected.parents or protected in out.parents:
            raise ValueError("BW output overlaps a protected path")
    require_hash(source / "retest-source-manifest.json", policy["accepted_manifest_sha256"])
    source_count = verify_tree(source, read(source / "retest-source-manifest.json"), reject_unlisted=False)
    if source_count != 2985:
        raise ValueError("incomplete BW source tree")
    verify_tree(model, cfg["model_files"], reject_unlisted=False)
    for name, expected in cfg["runtime_files"].items():
        require_hash(name, expected)

    # Check the full engine vector against the frozen diagnostic. Continuous training
    # restores the original stop and checkpoint settings below.
    engine = model / "scripts/training/run_official_epoch_training.py"
    original = old["command"]
    boundary = original.index(str(engine)) + 1
    reference = original[boundary:]
    engine_args = list(contract["engine_argv"])
    # The child switches to its frozen model directory after the launcher checks inputs.
    for option in ("--config", "--stats-dir", "--corpus-manifest", "--init-checkpoint"):
        index = engine_args.index(option) + 1
        engine_args[index] = str(Path(engine_args[index]).resolve())
    for opt in ("--profile-wait", "--profile-warmup", "--profile-active", "--profile-repeat", "--profile-top-k"):
        engine_args += [opt, reference[reference.index(opt) + 1]]
    normalized = list(reference)
    for opt in ("--config", "--stats-dir", "--corpus-manifest", "--init-checkpoint", "--run-dir", "--save-checkpoint"):
        normalized[normalized.index(opt) + 1] = engine_args[engine_args.index(opt) + 1]
    if formal:
        for opt, value in (("--stop-after-global-step", "38"), ("--checkpoint-every-steps", "3")):
            normalized[normalized.index(opt) + 1] = value
        for opt, value in (("--peak-tflops-per-device", args.peak_tflops_per_device),
                           ("--peak-tflops-source", args.peak_tflops_source)):
            normalized[normalized.index(opt) + 1] = str(value)
    if normalized != engine_args:
        raise ValueError("BW unified and legacy engine arguments differ")
    input_files = {}
    for old_path, expected in old["input_file_sha256"].items():
        path = Path(old_path)
        for opt in ("--config", "--corpus-manifest", "--init-checkpoint", "--stats-dir"):
            old_value = Path(reference[reference.index(opt) + 1])
            if path == old_value or old_value in path.parents:
                path = Path(engine_args[engine_args.index(opt) + 1]) / path.relative_to(old_value)
                break
        require_hash(path, expected)
        input_files[str(path)] = expected

    env = dict(old["environment"])
    env.update(contract["environment"])
    # This model-side operator policy is part of the frozen numerical runtime.
    require_hash(env["GRAPHCAST_FLAGGEMS_CONFIG"], digest(old["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"]))
    env["GRAPHCAST_FLAGGEMS_CONFIG"] = old["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"]
    engine_args[engine_args.index("--config") + 1] = reference[reference.index("--config") + 1]
    prefix = list(original[:boundary])
    for opt in ("--record", "--layernorm-report"):
        idx = prefix.index(opt) + 1
        prefix[idx] = str(out / Path(prefix[idx]).name)
    plan = dict(old, command=prefix + engine_args, output_dir=str(out), input_file_sha256=input_files, environment=env)
    if formal:
        # Pass only the bindings the continuous worker consumes. Keep sampling
        # metadata, diagnostic stop rules and forbidden checkpoint paths out.
        plan = {key: plan[key] for key in (
            "command", "environment", "model", "new_source", "output_dir", "expected_pci_bus",
            "expected_mm_sha", "expected_addmm_sha", "expected_ln_sha", "expected_pair_sha",
            "expected_clip_source_sha256", "cache_seed_copy", "timing_kind", "input_file_sha256",
        )}
        plan["schedule_digest"] = contract["schedule_digest"]
        plan["adapter_command"] = plan["command"][original.index("--nproc-per-node") + 2:]
    if "native_dw" in policy:
        route = policy["native_dw"]
        require_hash(bundle / route["file"], route["sha256"])
        plan["native_dw"] = route
        plan["native_dw_path"] = str(bundle / route["file"])
    receipt = dict(source_files=source_count, model_files=len(cfg["model_files"]), inputs_verified=True,
                   normalized_engine_argv_equal=True, source_manifest_sha256=policy["accepted_manifest_sha256"],
                   diagnostic_manifest_sha256=spec["manifest_sha256"])
    return bundle, plan, cfg, receipt


def verify_native_dw_receipt(receipt, policy):
    counts = receipt["native_calls_by_K"]
    if (receipt["adapter_sha256"] != policy["sha256"] or receipt["autograd_node"] != policy["autograd_node"]
            or receipt["higher_order"] is not False or receipt["restored"] is not True
            or set(counts) != {str(k) for k in policy["k"]}
            or not all(type(n) is int and n > 0 for n in counts.values())):
        raise ValueError("BW1101 native dW receipt does not confirm both pinned routes")


def execute(args, contract):
    bundle, plan, cfg, receipt = prepare(args, contract)
    if args.check_profile:
        print(json.dumps(receipt))
        return 0
    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "launch-plan.json").write_text(json.dumps(contract, indent=2))
    (output / "launch.json").write_text(json.dumps(plan, indent=2))
    (output / "source-preflight.json").write_text(json.dumps(receipt, indent=2))
    if args.mode in ("train", "short8"):
        import runpy
        seed = runpy.run_path(str(bundle / "cache_seed.py"))["seed_cache"]
        seed(cfg, plan, output)
    else:
        (output / "cache").mkdir()
    env = dict(os.environ)
    env.update(plan["environment"])
    env.pop("PYTHONPATH", None)
    env.update(WORLD_SIZE="1", LOCAL_WORLD_SIZE="1", RANK="0", LOCAL_RANK="0",
               MASTER_ADDR="127.0.0.1", MASTER_PORT=str(env.get("MASTER_PORT", cfg["master_port"])))
    rc = subprocess.call(contract["launch_command"], env=env, cwd=plan["model"])
    if rc == 0 and "native_dw" in plan:
        verify_native_dw_receipt(read(output / "native-dw.json"), plan["native_dw"])
    if rc == 0 and args.mode == "train":
        validate_course(output, plan["schedule_digest"])
    elif rc == 0:
        marker = "timing-complete.json" if args.mode == "short8" else "diagnostic-complete.json"
        count = read(output / marker)["actual_updates"]
        sampling = contract["sampling"]
        if not sampling["min_updates"] <= count <= sampling["max_updates"]:
            raise ValueError("BW diagnostic did not complete the configured updates")
    return rc
