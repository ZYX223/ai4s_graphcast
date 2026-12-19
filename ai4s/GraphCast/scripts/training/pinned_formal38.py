"""Source and input binding for single-device training and matrix diagnostics."""

import json
import os
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from platforms import adapters
from platforms.common import configure_recipe_environment
from training.training_profile import (
    CORE_INSPECTED_OPS,
    ENGINE_PATH,
    ROOT,
    check_output_disjoint,
    import_verified_flaggems,
    load_profile,
    profile_defaults,
    verify_course_inputs,
    verify_single_device,
)

ENGINE = ROOT / ENGINE_PATH


def configure_worker(args, plan, recipe, runtime):
    name = args.training_profile
    if args.profile_hotspots or (
        args.mode == "train" and args.max_updates != recipe["default_max_updates"]
    ):
        raise ValueError(f"{name} requires the measured 38-update course with profiling disabled")
    if any(
        os.environ.get(key, expected) != expected
        for key, expected in (
            ("WORLD_SIZE", "1"),
            ("LOCAL_WORLD_SIZE", "1"),
            ("RANK", "0"),
            ("LOCAL_RANK", "0"),
        )
    ):
        raise ValueError(f"{name} requires one process on one device")
    backend = adapters.matrix_backend(recipe["arguments"]["platform"])
    if backend and (sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE")):
        raise ValueError("matrix adapters require Python assertions enabled")
    out = Path(args.output_dir).resolve()
    env = plan["environment"]
    configure_recipe_environment(env, recipe, args.flaggems_source_root, out)
    plan["training_profile"] = {
        "name": name,
        "adapters": recipe["adapters"],
        "scoped_operators": runtime.get("scoped_operators", {}),
        "hardware_validated": False,
        "cache_seed": args.machine.get("cache_seed"),
    }
    command = plan["launch_command"]
    # 910C's archived argv spells out the inactive profiler defaults.
    tail = recipe.get("engine_tail", []) if args.mode != "coverage" else []
    plan["engine_argv"].extend(tail)
    command.extend(tail)
    index = command.index(str(ENGINE))
    worker = [str(Path(__file__).resolve()), name, str(out)]
    if backend:
        backend.configure_matrix(args, plan, runtime, out)
    command[index : index + 1] = worker
    return plan


def verify_receipts(out, policy, backend):
    """Do not accept a silent fall back to the unoptimized training path."""

    def require(name, field, expected):
        report = json.loads((out / f"{name}-routing.json").read_text())
        counts = report[field]
        if any(type(counts.get(key)) is not int or counts[key] <= 0 for key in expected):
            raise ValueError(f"incomplete {name} route counts")
        return report

    backend.verify_routes(require, policy)


def execute(args, plan, *, launch):
    recipe, runtime = args.profile_data
    resolved_source = plan["operator_release"]["source_root"]
    inputs = verify_course_inputs(args, recipe["input_sha256"])
    receipt = {"source_root": resolved_source, "input_files_verified": len(inputs)}
    if args.check_profile:
        print(json.dumps(receipt))
        return 0

    out = Path(args.output_dir).resolve()
    seed = args.machine.get("cache_seed")
    protected = [Path(args.stats), Path(resolved_source), *inputs]
    if seed:
        if not Path(seed).is_dir():
            raise ValueError(f"cache seed directory missing: {seed}")
        protected.append(Path(seed))
    check_output_disjoint(
        out, protected, "output overlaps training inputs, FlagGems source or cache seed"
    )
    out.mkdir(parents=True, exist_ok=False)
    if seed:
        shutil.copytree(seed, out / "cache")
    (out / "launch-plan.json").write_text(json.dumps(plan, indent=2))
    (out / "source-preflight.json").write_text(json.dumps(receipt, indent=2))
    result = launch(args, plan)
    backend = adapters.matrix_backend(recipe["arguments"]["platform"])
    if result or not backend:
        return result
    verify_receipts(out, runtime, backend)
    return result


def run_worker(name, out, engine_args):
    recipe, runtime = load_profile(name)
    expected = profile_defaults(recipe, runtime)
    env = os.environ
    if (
        env.get("GRAPHCAST_FLAGGEMS_OPS") != expected["flaggems_ops"]
        or env.get("GRAPHCAST_FLAGGEMS_CONFIG") != expected["flaggems_config"]
        or env.get("GRAPHCAST_FLAGOS_MODE") != "flaggems"
        or any(env.get(k) != v for k, v in recipe["environment"].items())
    ):
        raise ValueError("pinned training worker operator policy mismatch")
    sys.path.insert(0, str(ROOT / "src"))
    verify_single_device(recipe["arguments"]["device_type"], runtime.get("device_name"))
    gems, imports = import_verified_flaggems(
        env.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT") or None,
        "unexpected FlagGems import origin",
        ops=CORE_INSPECTED_OPS,
        op_origin_error="unexpected operator origin",
    )
    (out / "operator-imports.json").write_text(json.dumps(imports, indent=2))
    from graphcast_compat.training_adapters import run_with_adapters

    backend = adapters.matrix_backend(recipe["arguments"]["platform"])
    with ExitStack() as stack:
        factories = {}
        if backend:
            import torch

            annotation = adapters.record_operator if "--profile-hotspots" in engine_args else None
            factories = backend.matrix_factories(runtime, torch, gems, stack, annotation)
            factories["clip"] = lambda: adapters.clip(
                torch,
                gems,
                annotation=annotation,
                device_type=recipe["arguments"]["device_type"],
            )
        # Register before the trainer enters flag_gems.only_enable.
        bound = adapters.pinned(recipe["adapters"], out, **factories)
        return run_with_adapters(ENGINE, engine_args, bound)


if __name__ == "__main__":
    run_worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
