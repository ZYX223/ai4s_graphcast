"""C550 training launch. The pinned worker stays at its original path."""
import os
from pathlib import Path

from .common import configure_recipe_environment


def configure_worker(args, contract, profile, runtime, *, short8=False):
    from training_profile import PROFILES, ROOT, digest

    output = Path(args.output_dir).resolve()
    if args.flaggems_source_root:
        source = Path(args.flaggems_source_root).resolve()
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("c550-c03e output overlaps FlagGems source")
    env = contract["environment"]
    configure_recipe_environment(env, profile, args.flaggems_source_root, output)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    engine = str(ROOT / "scripts/training/run_official_epoch_training.py")
    command = contract["launch_command"]
    index = command.index(engine)
    # The frozen worker installed ClipRouting around the LayerNorm scope.
    reports = {"clip": "clip-routes.json", "layernorm": "layernorm-routing.json"}
    if profile["adapters"] != list(reports):
        raise ValueError(f"{args.training_profile} requires clip then layernorm")
    worker = ROOT / "src/graphcast_compat/training_adapters.py"
    worker_args = [str(worker), "--training-profile", args.training_profile]
    if short8:
        worker_args[:0] = [str(ROOT / "scripts/training/short8.py"), str(output)]
    for name in profile["adapters"]:
        worker_args.extend([f"--{name}-report", str(output / reports[name])])
    command[index:index] = worker_args
    contract["training_profile"] = dict(name=args.training_profile,
        recipe_sha256=digest(PROFILES[args.training_profile]),
        operator_runtime_sha256=digest(ROOT / profile["operator_runtime"]),
        accepted_source_manifest_sha256=runtime["accepted_manifest_sha256"],
        source_verification="not_run", adapters=profile["adapters"],
        actual_coverage_requirement=profile["coverage_requirement"], hardware_validated=False)
    return contract
