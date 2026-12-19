"""C550 c03e launch configuration, preflight checks, and scoped worker adapters."""

import json
import os
import shutil
import sys
from pathlib import Path

from training.training_profile import (
    ENGINE_PATH,
    ROOT,
    check_output_disjoint,
    import_verified_flaggems,
    verify_course_inputs,
    verify_source_root,
)

from . import adapters
from .common import configure_recipe_environment


def configure_worker(args, contract, profile, runtime, *, short8=False):
    if short8:
        if args.peak_tflops_per_device or args.peak_tflops_source != "unavailable":
            raise ValueError("short8 requires the fixed C550/H100 reference used by the predictor")
        if os.environ.get("WORLD_SIZE", "1") != "1" or os.environ.get("RANK", "0") != "0":
            raise ValueError("short8 requires one training rank")
        if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
            raise ValueError("short8 requires Python assertions enabled")
    output = Path(args.output_dir).resolve()
    if args.flaggems_source_root:
        check_output_disjoint(
            output, [args.flaggems_source_root], "c550-c03e output overlaps FlagGems source"
        )
    env = contract["environment"]
    configure_recipe_environment(env, profile, args.flaggems_source_root, output)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])
    )
    engine = str(ROOT / ENGINE_PATH)
    command = contract["launch_command"]
    index = command.index(engine)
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
    contract["training_profile"] = {
        "name": args.training_profile,
        "adapters": profile["adapters"],
        "actual_coverage_requirement": profile["coverage_requirement"],
        "hardware_validated": False,
    }
    if short8 and args.machine.get("cache_seed"):
        seed = args.machine["cache_seed"]
        check_output_disjoint(output, [seed], "c550-c03e output overlaps cache seed")
        contract["training_profile"]["cache_seed"] = seed
    return contract


def verify_profile_sources(source_root):
    resolved = verify_source_root(source_root)
    return {
        "platform": "metax",
        "source_root": str(resolved) if resolved else None,
        "gpu_work": False,
        "hardware_validated": False,
        "actual_coverage": "unverified",
    }


def preflight_profile(args):
    receipt = verify_profile_sources(args.flaggems_source_root)
    profile, _ = args.profile_data
    receipt["input_file_sha256"] = verify_course_inputs(args, profile["input_sha256"])
    receipt["training_data_content_verified"] = False
    receipt["note"] = (
        "Corpus/stats/initial identity only; use the existing asset receipt for the large dataset."
    )
    if args.check_profile and args.resume_checkpoint:
        from .c550_resume import check_cp36_assets

        if check_cp36_assets(args.resume_checkpoint, args.config, args.corpus, args.stats):
            receipt.update(
                training_data_content_verified=True,
                note="Accepted CP36 and current config, corpus, stats and ERA5 shard matched SHA256.",
            )
    return receipt


def execute(args, plan, *, launch):
    receipt = preflight_profile(args)
    if args.check_profile:
        print(json.dumps(receipt, sort_keys=True))
        return 0
    if "sampling" in plan:
        output = Path(args.output_dir)
        seed = plan["training_profile"].get("cache_seed")
        if seed and not Path(seed).is_dir():
            raise ValueError(f"cache seed directory missing: {seed}")
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"{args.mode} requires a fresh output directory: {exc}") from exc
        if seed:
            shutil.copytree(seed, output / "cache")
        (output / "launch-plan.json").write_text(json.dumps(plan, indent=2))
    return launch(args, plan)


def c550_clip_adapter(annotation=None):
    """Bind scoped MetaX clip routing after verifying the FlagGems import origin."""
    source = os.environ.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", "")
    receipt = verify_profile_sources(source)
    if os.environ.get("GEMS_VENDOR") != "metax":
        raise ValueError("c550-c03e requires GEMS_VENDOR=metax")
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    flag_gems, imports = import_verified_flaggems(
        source or None,
        "c550-c03e imported an unexpected FlagGems package",
        ops=("mm", "addmm", "index_select", "layer_norm_backward"),
        op_origin_error="c550-c03e operator origin drift",
    )
    if torch.cuda.device_count() != 1:
        raise ValueError("c550-c03e requires exactly one visible device")

    return adapters.clip(
        torch,
        flag_gems,
        {
            "source_verification": receipt,
            "operator_imports": imports,
            "torch_version": torch.__version__,
            "actual_coverage": "unverified",
        },
        annotation=annotation,
    )


def worker_adapters(args, scope, parser):
    """Preserve the accepted clip, LayerNorm and checkpoint-loading scopes."""
    if args.clip_report is None or args.layernorm_report is None or args.copy_report is not None:
        parser.error(
            "c550-c03e requires clip and layernorm reports, without the Ascend copy adapter"
        )
    reports = (("clip", args.clip_report), ("layernorm", args.layernorm_report))
    annotation = adapters.record_operator if "--profile-hotspots" in args.training_args else None
    bound = adapters.bind(reports, clip=lambda: c550_clip_adapter(annotation))
    if any(arg.split("=", 1)[0] == "--resume-training-checkpoint" for arg in args.training_args):
        from .c550_resume import relocated_cp36

        scope.enter_context(relocated_cp36())
    return bound
