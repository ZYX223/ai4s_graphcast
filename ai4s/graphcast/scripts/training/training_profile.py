"""Named training recipes and read-only source checks. Standard library only.

Hardware definitions live in scripts/platforms; numerical code stays in the shared
trainer/model and FlagGems. The archived C550 harness remains immutable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The standalone adapter worker imports this file outside the launcher package.
sys.path.insert(0, str(ROOT / "scripts"))
from platform_catalog import (
    CATALOG, RECIPES, automatic_training_policy, family_model, operator_backend, operators_from_file,
    resolve_hardware, task_settings,
    training_recipe_for_mode, training_recipes,
)
from launch_settings import machine_settings
from platforms import PLATFORMS
from training.training_platform import training_platform

FORMAL38 = json.loads((ROOT / RECIPES["training"]["standard"]["workload"]).read_text())
PROFILES = {name: ROOT / recipe["workload"] for name, recipe in training_recipes().items()}


ENGINE_PATH = "scripts/training/run_official_epoch_training.py"


def public_engine_sources(archived_digest):
    """Bind only the reviewed split of the archived engine. Never trust live hashes."""
    if archived_digest != "a827b1355eaff985ff032cd2a438dd52b1a09c5ea7c040c1fcee55cdc0a14365":
        raise ValueError("unrecognized archived training engine")
    return {
        ENGINE_PATH: "ee4aa505701bc778c8b2f04128e8194de6a931ae2d2072d9cf41407055a37174",
        "scripts/training/epoch_arguments.py": "5d6128c131c82f963e554ce1b570c420813a07b5b25757aa47e963dd6ec8ab8c",
        "scripts/training/epoch_reporting.py": "eea3bd4aa0d185dd822c5f8124d8242d137a534d55e4b2e38adf0d67be0f13ad",
    }


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def load_profile(name):
    profile = json.loads(PROFILES[name].read_text())
    if "common" in profile:
        common = json.loads((ROOT / profile["common"]).read_text())
        profile = {**common, **profile,
                   "arguments": {**common["arguments"], **profile.get("arguments", {})},
                   "environment": {**common["environment"], **profile.get("environment", {})}}
    if profile["name"] != name:
        raise ValueError(f"{name}: workload declares a different recipe")
    profile["operator_runtime"] = RECIPES["training"][name]["policy"]
    runtime = json.loads((ROOT / profile["operator_runtime"]).read_text())
    if "common" in runtime:
        runtime = {**json.loads((ROOT / runtime["common"]).read_text()), **runtime}
    return profile, runtime


def profile_defaults(profile, runtime):
    config = ROOT / runtime["operator_config"]
    vendor = PLATFORMS[profile["arguments"]["platform"]].vendor
    ops = operators_from_file(config, vendor, expected_sha256=runtime["operator_config_sha256"])
    for adapter, scoped in runtime.get("scoped_operators", {}).items():
        if adapter not in profile["adapters"] or not set(scoped).issubset(ops):
            raise ValueError(f"invalid scoped operator declaration for {adapter}")
        ops = [op for op in ops if op not in scoped]
    # Frozen workers and checkpoint contracts expect the expanded names in order.
    return dict(profile["arguments"], config=str(ROOT / profile["model_config"]),
                flaggems_config=str(config), flaggems_ops=",".join(ops))


class TrainingArgumentParser(argparse.ArgumentParser):
    """Resolve machine and recipe defaults for shell and in-process callers alike."""

    def parse_args(self, args=None, namespace=None):
        argv = sys.argv[1:] if args is None else args
        options = {token.split("=", 1)[0] for token in argv}
        if {"--micro-batch-size", "--micro-batch-size-per-rank"} <= options:
            self.error("argument --micro-batch-size: not allowed with argument --micro-batch-size-per-rank")
        parsed = super().parse_args(argv, namespace)
        try:
            settings = machine_settings(parsed)
            if not parsed.platform and parsed.training_profile is None:
                parsed.platform, parsed.hardware_model = resolve_hardware(os.environ.get("GRAPHCAST_PLATFORM"))
            platform, model = parsed.platform, parsed.hardware_model
            backend = operator_backend(model, parsed.backend)
            name = parsed.training_profile
            if name is None and backend == "flaggems":
                mode = "resume" if parsed.resume_checkpoint and parsed.mode == "train" else parsed.mode
                name = training_recipe_for_mode(model, mode)
            reference_execution = (not name and (parsed.mp, parsed.dp) == (1, 1)
                                   and task_settings("training", training_platform(parsed)).get("use_reference_execution", False))
            if name:
                profile, runtime = load_profile(name)
                family = profile["arguments"]["platform"]
                declared = training_recipes(family)[name]
                recipe_model = declared.get("model", family_model(family))
                if (platform and platform != family) or (model and model != recipe_model):
                    raise ValueError(f"recipe {name} targets {recipe_model} and conflicts with {model or platform}")
                # Reapply explicit CLI flags on top of the pinned recipe, including
                # flags equal to a generic default. Conflicts are checked in plan_training.
                defaults = profile_defaults(profile, runtime)
                if parsed.mode == "train":
                    defaults["max_updates"] = profile["default_max_updates"]
                parsed = super().parse_args(argv, argparse.Namespace(**defaults))
                parsed.flaggems_config = str(Path(parsed.flaggems_config).resolve())
                parsed.platform, parsed.hardware_model = family, recipe_model
                parsed.training_profile = name
            else:
                if reference_execution:
                    # The course and device backend are selected independently.
                    defaults = {k: v for k, v in FORMAL38["arguments"].items() if k != "backend"}
                    defaults["max_updates"] = FORMAL38["default_max_updates"]
                    parsed = super().parse_args(argv, argparse.Namespace(**defaults))
                    parsed.platform, parsed.hardware_model = platform, model
                parsed.backend = backend
            parsed.reference_execution = reference_execution
            parsed.machine = settings
            return parsed
        except (ValueError, OSError) as exc:
            self.error(str(exc))


def platform_operator_policies():
    return {platform: automatic_training_policy(platform) for platform in CATALOG["platforms"]
            if task_settings("training", platform).get("operator_policy")}


def configure_platform_operators(args, contract):
    """Select a device-tested single-card TF32 policy after explicit overrides."""
    if (args.backend != "flaggems" or args.flaggems_config is not None or args.flaggems_ops is not None
            or args.flaggems_variant != "installed" or (args.mp, args.dp) != (1, 1)
            or args.tensor_core != "enabled"):
        return contract
    env = contract["environment"]
    platform = env["GRAPHCAST_PLATFORM"]
    policy = automatic_training_policy(platform)
    if policy is None:
        return contract
    config = ROOT / policy["operator_config"]
    if digest(config) != policy["operator_config_sha256"]:
        raise ValueError(f"{platform} training operator list differs from the validated version")
    env.update(policy["environment"], GRAPHCAST_FLAGGEMS_CONFIG=str(config), PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))
    engine = str(ROOT / "scripts/training/run_official_epoch_training.py")
    command = contract["launch_command"]
    index = command.index(engine)
    command[index:index] = [str(ROOT / "src/graphcast_compat/training_adapters.py"),
                            "--platform-operators", platform,
                            "--operator-reports", str(Path(args.output_dir).resolve() / "operator-reports")]
    contract["operator_policy"] = dict(name=policy["name"], platform=platform, adapters=policy["adapters"],
                                       source_manifest_sha256=policy["source_manifest_sha256"],
                                       actual_coverage="unverified")
    return contract


def configure_standard_worker(args, contract):
    if args.check_profile:
        raise ValueError("--check-profile requires --training-profile")
    if args.reference_execution:
        env = contract["environment"]
        for key, value in FORMAL38["environment"].items():
            if key != "GRAPHCAST_TRAINING_FLAGGEMS_RUNTIME" or args.backend == "flaggems":
                env[key] = value
    if args.flaggems_source_root:
        contract["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] = str(Path(args.flaggems_source_root).resolve())
    return configure_platform_operators(args, contract)


def validate_profile_arguments(args):
    profile, runtime = load_profile(args.training_profile)
    for name, expected in profile_defaults(profile, runtime).items():
        actual = getattr(args, name)
        if name == "config" and args.resume_checkpoint and profile.get("resume_config_by_content") is True:
            continue  # Real preflight checks this caller-supplied file against the frozen digest.
        if name in ("config", "flaggems_config"):
            actual = str(Path(actual).resolve())
            expected = str(Path(expected).resolve())
        if actual != expected:
            raise ValueError(f"{args.training_profile} conflict: --{name.replace('_', '-')} must be {expected!r}")
    return profile, runtime


def verify_course_inputs(args, locks):
    if not args.corpus or not args.stats:
        raise ValueError("the 38-update course requires a corpus and stats directory")
    inputs = [(args.config, locks["config"]), (args.corpus, locks["corpus"])]
    if not args.resume_checkpoint:
        if not args.pretrained_checkpoint:
            raise ValueError("the 38-update course requires a pretrained checkpoint")
        inputs.append((args.pretrained_checkpoint, locks["initial"]))
    inputs.extend((Path(args.stats) / file, sha) for file, sha in locks["stats"].items())
    for path, sha in inputs:
        if digest(path) != sha:
            raise ValueError(f"training input SHA256 mismatch: {path}")
    return [Path(path) for path, _ in inputs]


def worker_source_status(profile, package):
    """Check the public auxiliary sources independently of devices and training inputs."""
    catalog_dir = ROOT / "configs/operators/provenance"
    pins = json.loads((ROOT / "configs/operators/sources.json").read_text())
    status = dict(repository=pins["repositories"]["graphcast"], commit=pins["graphcast"],
                  status="source_required")
    if package is None or not package.exists():
        return status
    key = "bw1101" if profile.startswith("bw1101-") else profile
    layers = json.loads((catalog_dir / "training_worker_sources.json").read_text())[key]
    records = {layer["destination_prefix"] + name: sha for layer in layers
               for name, sha in layer["files"].items()}
    _, policy = load_profile(profile)
    for spec in policy.get("diagnostics", {}).values():
        prefix = spec["directory"] + "/bundle/"
        name = prefix + "bundle-manifest.json"
        verify_tree(package, {name: spec["manifest_sha256"]}, reject_unlisted=False)
        records[name] = spec["manifest_sha256"]
        for member, sha in json.loads((package / name).read_bytes()).items():
            records[prefix + member] = sha
    count = verify_tree(package, records, reject_unlisted=False)
    return dict(status, status="verified", verified_files=count)


def verify_tree(root, records, *, reject_unlisted=True):
    root = Path(root).resolve()
    for name, expected in records.items():
        relative = Path(name)
        path = root / relative
        if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(root):
            raise ValueError("unsafe source path: " + name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError("source drift: " + name)
    if reject_unlisted:
        for path in (root / "src").rglob("*"):
            if path.is_file() and path.suffix in (".py", ".pyc", ".so", ".pyd") and path.relative_to(root).as_posix() not in records:
                raise ValueError("unlisted importable source: " + str(path))
    return len(records)
