"""C550 c03e launch, source and input checks, and scoped worker adapters."""
import json
import os
from pathlib import Path
import sys

from training_profile import PROFILES, ROOT, digest, load_profile, verify_tree


def configure_worker(args, contract, profile, runtime, *, short8=False):
    output = Path(args.output_dir).resolve()
    if args.flaggems_source_root:
        source = Path(args.flaggems_source_root).resolve()
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("c550-c03e output overlaps FlagGems source")
    env = contract["environment"]
    env.update(profile["environment"])
    # Never inherit an arbitrary installed or ambient source for this recipe.
    env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] = str(Path(args.flaggems_source_root).resolve()) if args.flaggems_source_root else ""
    for name, leaf in (("FLAGGEMS_CACHE_DIR", "flaggems"), ("TRITON_CACHE_DIR", "triton"), ("XDG_CACHE_HOME", "xdg")):
        env[name] = str(output / "cache" / leaf)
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
        worker_args[:0] = [str(Path(__file__).with_name("short8.py")), str(output)]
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


def verify_profile_sources(name, source_root):
    _, runtime = load_profile(name)
    if not source_root:
        raise ValueError(f"{name} requires --flaggems-source-root")
    manifest = ROOT / runtime["accepted_manifest"]
    if digest(manifest) != runtime["accepted_manifest_sha256"]:
        raise ValueError("FlagGems accepted manifest drift")
    try:
        count = verify_tree(source_root, json.loads(manifest.read_text()))
    except (OSError, ValueError) as exc:
        raise ValueError("FlagGems " + str(exc)) from exc
    from c550_model_sources import pinned_modules

    reference_file = ROOT / runtime["model_reference"]
    if digest(reference_file) != runtime["model_reference_sha256"]:
        raise ValueError("c550-c03e model reference drift")
    reference = json.loads(reference_file.read_text())
    # Keep numerical model/trainer identity strict. Public CLI and deployment
    # wrappers are intentionally new integration, not the old 144-file snapshot.
    protected = {name: sha for section in ("frozen_source_sha256", "integration_source_sha256")
                 for name, sha in reference[section].items()
                 if name.startswith(("src/", "configs/")) or name in (
                     "scripts/training/run_official_epoch_training.py",
                     "scripts/training/training_support.py",
                     "scripts/training/official_epoch_training_file_validation.py")}
    # The numerical runner/model retain the historical lock. Only the two
    # checkpoint I/O modules use the public relocation implementation.
    for name in ("scripts/training/official_epoch_training_file_validation.py",
                 "scripts/training/c550_resume.py"):
        protected[name] = runtime["resume_io_sha256"][name]
    protected["src/graphcast_compat/training_clip_routing.py"] = runtime["clip_routing_sha256"]
    modules = pinned_modules(protected)
    for qualified, record in modules.items():
        logical_path = "src/" + qualified.replace(".", "/") + ".py"
        protected[record["path"]] = protected.pop(logical_path)
    verify_tree(ROOT, protected, reject_unlisted=False)
    return dict(platform="metax", source_root=str(Path(source_root).resolve()),
                flaggems_files=count, protected_model_files=len(protected),
                pinned_model_modules=modules,
                accepted_source_manifest_sha256=runtime["accepted_manifest_sha256"],
                gpu_work=False, hardware_validated=False, actual_coverage="unverified")


def preflight_profile(args):
    receipt = verify_profile_sources(args.training_profile, args.flaggems_source_root)
    if not args.corpus or not args.stats or not (args.pretrained_checkpoint or args.resume_checkpoint):
        raise ValueError("c550-c03e requires corpus, stats and pretrained-checkpoint or resume-checkpoint")
    template = json.loads((ROOT / "tools/c550_reproduction/templates/full38/candidate-template.json").read_text())
    profile, _ = load_profile(args.training_profile)
    bindings = {"${MODEL}/" + profile["model_config"]: args.config, "${INITIAL}": args.pretrained_checkpoint,
                "${TRAIN_DATA}/corpora/era5_2017-01-01_07_train.json": args.corpus,
                "${TRAIN_DATA}/stats": args.stats}
    checked = {}
    for name, expected in template["input_file_sha256"].items():
        if name == "${INITIAL}" and args.resume_checkpoint:
            continue  # The unchanged engine verifies checkpoint state/sidecar.
        path = name
        for prefix, value in bindings.items():
            if value is not None:
                path = path.replace(prefix, str(value))
        if digest(path) != expected:
            raise ValueError("c550-c03e input drift: " + path)
        checked[path] = expected
    receipt["input_file_sha256"] = checked
    receipt["training_data_content_verified"] = False
    receipt["note"] = "Corpus/stats/initial identity only; use the existing asset receipt for the large dataset."
    if args.check_profile and args.resume_checkpoint:
        from c550_resume import check_cp36_assets

        if check_cp36_assets(args.resume_checkpoint, args.config, args.corpus, args.stats):
            receipt.update(training_data_content_verified=True,
                           note="Accepted CP36 and current config, corpus, stats and ERA5 shard matched SHA256.")
    return receipt


def execute(args, plan, *, launch):
    receipt = preflight_profile(args)
    if args.check_profile:
        print(json.dumps(receipt, sort_keys=True))
        return 0
    if "sampling" in plan:
        output = Path(args.output_dir)
        try:
            output.mkdir(parents=True, exist_ok=False)
            (output / "launch-plan.json").write_text(json.dumps(plan, indent=2))
        except OSError as exc:
            raise ValueError(f"short8 requires a fresh output directory: {exc}") from exc
    return launch(args, plan)


def c550_clip_adapter():
    """Bind the accepted sources before importing Torch/FlagGems or the model."""
    source = os.environ.get("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", "")
    receipt = verify_profile_sources("c550-c03e", source)
    _, policy = load_profile("c550-c03e")
    if os.environ.get("GEMS_VENDOR") != "metax":
        raise ValueError("c550-c03e requires GEMS_VENDOR=metax")
    sys.path.insert(0, str(ROOT / "src"))
    from c550_model_sources import bind_model_imports
    bind_model_imports(ROOT, receipt["pinned_model_modules"])
    import inspect
    import torch
    from graphcast_compat import backend
    backend._activate_flaggems_source_root()
    import flag_gems
    if os.environ.get("GRAPHCAST_OPERATOR_LOCK_FILE"):
        from graphcast_operator_guard import verify_loaded_modules
        verify_loaded_modules(os.environ, sys.modules)
    source = Path(source).resolve()
    if Path(flag_gems.__file__).resolve() != source / "src/flag_gems/__init__.py":
        raise ValueError("c550-c03e imported an unexpected FlagGems package")
    if torch.cuda.device_count() != 1:
        raise ValueError("c550-c03e requires exactly one visible device")
    clip_file = inspect.getsourcefile(torch.nn.utils.clip_grad_norm_)
    if clip_file is None or digest(clip_file) != policy["torch_clip_sha256"]:
        raise ValueError("c550-c03e Torch gradient clipping implementation drift")
    imports = {}
    for name in ("mm", "addmm", "index_select", "layer_norm_backward"):
        path = Path(inspect.getsourcefile(inspect.unwrap(getattr(flag_gems, name)))).resolve()
        if not path.is_relative_to(source):
            raise ValueError("c550-c03e operator origin drift: " + name)
        relative = path.relative_to(source).as_posix()
        if relative not in policy["overlay"] or digest(path) != policy["overlay"][relative]:
            raise ValueError("c550-c03e operator implementation drift: " + name)
        imports[name] = dict(file=str(path), sha256=policy["overlay"][relative])
    from graphcast_compat.training_clip_routing import ClipRouting

    class Adapter:
        def __init__(self):
            self.routing = ClipRouting(torch, flag_gems)

        def __enter__(self):
            self.routing.install()
            return self

        def __exit__(self, *exc):
            self.routing.close()

        def metadata(self):
            return dict(self.routing.record(), source_verification=receipt,
                        operator_imports=imports, torch_version=torch.__version__,
                        actual_coverage="unverified")

    return Adapter()


def worker_adapters(args, scope, parser):
    """Preserve the accepted clip, LayerNorm and checkpoint-loading scopes."""
    if args.clip_report is None or args.layernorm_report is None or args.copy_report is not None:
        parser.error("c550-c03e requires clip and layernorm reports, without the Ascend copy adapter")
    clip = c550_clip_adapter()
    from graphcast_compat.training_layernorm_routing import ModelLayerNormRouting
    adapters = [(args.clip_report, clip), (args.layernorm_report, ModelLayerNormRouting())]
    if any(arg.split("=", 1)[0] == "--resume-training-checkpoint" for arg in args.training_args):
        from c550_resume import relocated_cp36
        scope.enter_context(relocated_cp36())
    return adapters
