"""Source and input binding for the measured S5000 and Ascend single-device courses."""
import inspect
import json
import os
from pathlib import Path
import runpy
import shutil
import sys

from training_profile import ROOT, digest, load_profile, profile_defaults, verify_course_inputs, verify_tree

ENGINE = ROOT / "scripts/training/run_official_epoch_training.py"


def configure_worker(args, plan, recipe, runtime):
    name = args.training_profile
    if args.profile_hotspots or args.max_updates != recipe["default_max_updates"]:
        raise ValueError(f"{name} requires the measured 38-update course with profiling disabled")
    if any(os.environ.get(key, expected) != expected for key, expected in
           (("WORLD_SIZE", "1"), ("LOCAL_WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0"))):
        raise ValueError(f"{name} requires one process on one device")
    out = Path(args.output_dir).resolve()
    env = plan["environment"]
    env.update(recipe["environment"])
    source = str(Path(args.flaggems_source_root).resolve()) if args.flaggems_source_root else ""
    env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] = source
    for key, leaf in (("FLAGGEMS_CACHE_DIR", "flaggems"), ("TRITON_CACHE_DIR", "triton"), ("XDG_CACHE_HOME", "xdg")):
        env[key] = str(out / "cache" / leaf)
    plan["training_profile"] = dict(name=name, adapters=recipe["adapters"],
        scoped_operators=runtime.get("scoped_operators", {}), operator_imports=runtime["operator_imports"],
        source_provenance=runtime["source_provenance"],
        accepted_source_manifest_sha256=runtime["accepted_manifest_sha256"],
        operator_config_sha256=runtime["operator_config_sha256"], hardware_validated=False,
        cache_seed=args.machine.get("cache_seed"), source_verification="not_run")
    command = plan["launch_command"]
    # 910C's archived argv spells out the inactive profiler defaults.
    tail = recipe.get("engine_tail", [])
    plan["engine_argv"].extend(tail)
    command.extend(tail)
    index = command.index(str(ENGINE))
    worker = [str(Path(__file__).resolve()), name, str(out)]
    if recipe.get("fixed_tile_autotuner"):
        # Keep the standard library ahead of the old container's auxiliary Python packages.
        python = [sys.executable, "-E", "-S", "-B", "-u"]
        if "-m" in command[:index]:
            command[1:1] = ["-E", "-s", "-B"]
            index += 3
            worker[:0] = ["--no-python", *python]
        else:
            command[:index] = python
            index = len(python)
    command[index:index + 1] = worker
    return plan


def verify_source(source, runtime):
    if not source:
        raise ValueError("the measured training recipe requires --flaggems-source-root or machine.json flaggems_source_root")
    root = Path(source).resolve()
    manifest = root / "retest-source-manifest.json"
    if digest(manifest) != runtime["accepted_manifest_sha256"]:
        raise ValueError(f"FlagGems source manifest SHA256 mismatch: {manifest}")
    files = json.loads(manifest.read_text())
    if len(files) != runtime["files"] or any(files.get(op["file"]) != op["sha256"]
                                             for op in runtime["operator_imports"].values()):
        raise ValueError("pinned operator files differ from their source manifest")
    return verify_tree(root, files)


def execute(args, plan, *, launch):
    recipe, runtime = load_profile(args.training_profile)
    source = plan["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"]
    files = verify_source(source, runtime)
    if "model_modules" in runtime:
        verify_tree(ROOT, runtime["model_sha256"], reject_unlisted=False)
        verify_tree(ROOT, {v["path"]: v["sha256"] for v in runtime["model_modules"].values()},
                    reject_unlisted=False)
    if not (args.corpus and args.stats and args.pretrained_checkpoint):
        raise ValueError("pinned training requires corpus, stats and initial checkpoint")
    inputs = verify_course_inputs(args, recipe["input_sha256"])
    receipt = dict(source_files_verified=files, source_manifest_sha256=runtime["accepted_manifest_sha256"],
                   input_files_verified=len(inputs))
    if args.check_profile:
        print(json.dumps(receipt))
        return 0

    out = Path(args.output_dir).resolve()
    seed = args.machine.get("cache_seed")
    protected = [Path(source), Path(args.stats), *inputs]
    if seed:
        if not Path(seed).is_dir():
            raise ValueError(f"cache seed directory missing: {seed}")
        protected.append(Path(seed))
    if any(out.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("output overlaps training inputs, FlagGems source or cache seed")
    out.mkdir(parents=True, exist_ok=False)
    if seed:
        shutil.copytree(seed, out / "cache")
    (out / "launch-plan.json").write_text(json.dumps(plan, indent=2))
    (out / "source-preflight.json").write_text(json.dumps(receipt, indent=2))
    return launch(args, plan)


def run_worker(name, out, engine_args):
    recipe, runtime = load_profile(name)
    expected = profile_defaults(recipe, runtime)
    env = os.environ
    if (env.get("GRAPHCAST_FLAGGEMS_OPS") != expected["flaggems_ops"]
            or env.get("GRAPHCAST_FLAGGEMS_CONFIG") != expected["flaggems_config"]
            or env.get("GRAPHCAST_FLAGOS_MODE") != "flaggems"
            or any(env.get(k) != v for k, v in recipe["environment"].items())):
        raise ValueError("pinned training worker operator policy mismatch")
    if sys.flags.no_site:
        import site
        # Python 3.10 with -S does not initialize the virtualenv prefix.
        sites = site.getsitepackages([str(Path(sys.executable).parent.parent), sys.base_prefix])
        for path in [*env.get("PYTHONPATH", "").split(os.pathsep), *sites]:
            if path and path not in sys.path and Path(path).is_dir():
                sys.path.append(path)
    sys.path.insert(0, str(ROOT / "src"))
    if "model_modules" in runtime:
        from c550_model_sources import bind_model_imports
        bind_model_imports(ROOT, runtime["model_modules"])
    from graphcast_compat.accelerator import accelerator_module
    from graphcast_compat.backend import _activate_flaggems_source_root

    kind = recipe["arguments"]["device_type"]
    device = accelerator_module(kind)
    if device.device_count() != 1 or device.get_device_name(0) != runtime["device_name"]:
        raise ValueError(f"expected one visible {runtime['device_name']}")
    if "triton_runtime_sha256" in runtime:
        import triton
        verify_tree(Path(triton.__file__).resolve().parent, runtime["triton_runtime_sha256"], reject_unlisted=False)
        if recipe.get("fixed_tile_autotuner") and (not sys.flags.no_site or env.get("FLAGTREE_AABS") is not None
                or env.get("DISABLE_LLVM_OPT") is not None or not triton.knobs.autotuning.adjust_block_size):
            raise ValueError("S5000 fixed-tile training requires the tested compiler settings")
    source = Path(env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"]).resolve()
    _activate_flaggems_source_root()
    import flag_gems
    if Path(flag_gems.__file__).resolve() != source / "src/flag_gems/__init__.py":
        raise ValueError("unexpected FlagGems import origin")
    for op, lock in runtime["operator_imports"].items():
        path = Path(inspect.getsourcefile(inspect.unwrap(getattr(flag_gems, op)))).resolve()
        if path != source / lock["file"] or digest(path) != lock["sha256"]:
            raise ValueError(f"unexpected {op} implementation: {path}")
    (out / "operator-imports.json").write_text(json.dumps(runtime["operator_imports"], indent=2))
    if "model_modules" in runtime and env.get("GRAPHCAST_OPERATOR_LOCK_FILE"):
        from graphcast_operator_guard import verify_loaded_modules
        verify_loaded_modules(env, sys.modules)
    if recipe["adapters"] in (["layernorm"], ["copy", "layernorm"]):
        adapter = ROOT / "src/graphcast_compat/training_adapters.py"
        copy_args = ["--copy-report", str(out / "copy-routing.json")] if "copy" in recipe["adapters"] else []
        sys.argv = [str(adapter), *copy_args,
                    "--layernorm-report", str(out / "layernorm-routing.json"), str(ENGINE), *engine_args]
        runpy.run_path(str(adapter), run_name="__main__")
    elif not recipe["adapters"]:
        sys.argv = [str(ENGINE), *engine_args]
        runpy.run_path(str(ENGINE), run_name="__main__")
    else:
        raise ValueError(f"unknown pinned adapters: {recipe['adapters']}")


if __name__ == "__main__":
    run_worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
