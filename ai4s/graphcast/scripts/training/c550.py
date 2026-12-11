"""C550 c03e execution, source and input checks, and scoped worker adapters."""
import json
import os
from pathlib import Path
import sys

from training_source_catalog import training_manifest
from training_profile import ENGINE_PATH, ROOT, digest, load_profile, public_engine_sources, verify_tree


def verify_profile_sources(name, source_root):
    _, runtime = load_profile(name)
    if not source_root:
        raise ValueError(f"{name} requires --flaggems-source-root")
    manifest = ROOT / runtime["accepted_manifest"]
    records = json.loads(training_manifest(manifest.read_bytes(), runtime))
    try:
        count = verify_tree(source_root, records)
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
    protected.update(public_engine_sources(protected[ENGINE_PATH]))
    # The public checkpoint reader also supports relocation.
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
