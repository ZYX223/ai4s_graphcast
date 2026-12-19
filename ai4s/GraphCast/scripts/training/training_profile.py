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

from launch_settings import machine_settings, resolve_device
from operator_release import fingerprint
from platform_catalog import (
    CATALOG,
    RECIPES,
    automatic_training_policy,
    model_operators,
    operator_backend,
    operators_from_file,
    resolve_hardware,
    task_settings,
    training_recipe_for_mode,
    training_recipes,
)
from platforms import PLATFORMS
from training.training_platform import training_platform

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {name: ROOT / recipe["workload"] for name, recipe in training_recipes().items()}


ENGINE_PATH = "scripts/training/run_official_epoch_training.py"
CORE_INSPECTED_OPS = (
    "mm",
    "addmm",
    "index_select",
    "native_layer_norm",
    "layer_norm_backward",
    "_foreach_norm",
)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify_source_root(source_root):
    if not source_root:
        return None
    root = Path(source_root).resolve()
    if not (root / "src/flag_gems/__init__.py").is_file():
        raise ValueError(f"FlagGems source tree missing: {root / 'src/flag_gems/__init__.py'}")
    return root


def verify_single_device(device_type, expected_name=None, *, label=None):
    from graphcast_compat.accelerator import accelerator_module

    device = accelerator_module(device_type)
    if device.device_count() != 1 or (expected_name and device.get_device_name(0) != expected_name):
        target = expected_name or device_type
        prefix = f"{label} requires a single visible " if label else "expected one visible "
        raise ValueError(f"{prefix}{target}")
    return device


def check_output_disjoint(output, protected, message):
    out = Path(output).resolve()
    for item in protected:
        path = Path(item).resolve()
        if out == path or out in path.parents or path in out.parents:
            raise ValueError(message)


def import_verified_flaggems(
    source_root, package_error, *, ops=(), op_origin_error="operator origin drift"
):
    import inspect

    from graphcast_compat import backend

    source = Path(source_root).resolve() if source_root else None
    if source is not None:
        backend._activate_flaggems_source_root()
    import flag_gems

    if (
        source is not None
        and Path(flag_gems.__file__).resolve() != source / "src/flag_gems/__init__.py"
    ):
        raise ValueError(package_error)
    if source is not None and os.environ.get("GRAPHCAST_FLAGGEMS_PACKAGE_SHA256"):
        from graphcast_operator_config import verify_loaded_modules

        verify_loaded_modules(source / "src")
    imports = {}
    for op in tuple(ops):
        fn = getattr(flag_gems, op, None)
        if fn is None:
            continue
        path = Path(inspect.getsourcefile(inspect.unwrap(fn))).resolve()
        if source is not None and not path.is_relative_to(source):
            raise ValueError(f"{op_origin_error}: {op}")
        imports[op] = {"file": str(path)}
    return flag_gems, imports


FORMAL38 = json.loads((ROOT / RECIPES["training"]["standard"]["workload"]).read_text())


def load_profile(name, *, resume_checkpoint=None):
    recipe = RECIPES["training"][name]
    model = recipe["model"]
    family = CATALOG["models"][model]["platform"]
    hardware = PLATFORMS[family]
    workload = json.loads(PROFILES[name].read_text())
    if workload["name"] != name:
        raise ValueError(f"{name}: workload declares a different recipe")
    profile = {**FORMAL38, **workload}
    profile["arguments"] = dict(
        FORMAL38["arguments"],
        platform=family,
        device_type=hardware.device,
        **workload.get("arguments", {}),
    )
    profile["environment"] = {
        **FORMAL38["environment"],
        "GEMS_VENDOR": hardware.vendor,
        **workload["environment"],
    }
    if resume_checkpoint and profile.get("cp36_resume_sha256"):
        # The sidecar selects the original replay policy. The loader still verifies the bytes.
        path = Path(resume_checkpoint).expanduser().resolve()
        sidecar = path.with_suffix(path.suffix + ".sha256")
        if sidecar.is_file() and sidecar.read_text().split()[:1] == [profile["cp36_resume_sha256"]]:
            profile.pop("variant")
            profile["arguments"] = dict(
                profile["arguments"],
                single_step_rollout_checkpoint="enabled",
                mesh_edge_input_projection="concatenated",
            )
    profile["operator_runtime"] = recipe["runtime_policy"]
    runtime = model_operators(model, "training")
    profile["adapters"] = runtime.pop("adapters")
    profile["legacy_list"] = runtime.pop("legacy_list", None)
    # Source annotations do not change the execution policy or its fingerprint.
    for field in ("files", "native_routes", "upstream_functions", "delegates", "fusions"):
        runtime.pop(field, None)
    return profile, runtime


def training_ops(config, platform, runtime):
    ops = operators_from_file(config, PLATFORMS[platform].vendor)
    groups = RECIPES["training"]["standard"]["operators"]["groups"]
    for name in runtime.get("extra_groups", ()):
        if name not in groups:
            raise ValueError(f"{platform}: unknown training operator group {name}")
        ops.extend(groups[name])
    return list(dict.fromkeys(ops))


def profile_defaults(profile, runtime):
    config = ROOT / runtime["operator_config"]
    ops = training_ops(config, profile["arguments"]["platform"], runtime)
    for adapter, scoped in runtime.get("scoped_operators", {}).items():
        if adapter not in profile["adapters"] or not set(scoped).issubset(ops):
            raise ValueError(f"invalid scoped operator declaration for {adapter}")
        ops = [op for op in ops if op not in scoped]
    return dict(
        profile["arguments"],
        config=str(ROOT / profile["model_config"]),
        flaggems_config=str(config),
        flaggems_ops=",".join(ops),
    )


class TrainingArgumentParser(argparse.ArgumentParser):
    """Resolve machine and recipe defaults for shell and in-process callers alike."""

    def _parse_launch(self, argv, defaults):
        parsed = super().parse_args(argv, defaults)
        device = resolve_device(parsed)
        if device:
            if parsed.device_type and device != parsed.device_type:
                self.error("--device conflicts with --platform or --device-type")
            parsed.device_type = device
        return parsed

    def parse_args(self, args=None, namespace=None):
        argv = sys.argv[1:] if args is None else args
        options = {token.split("=", 1)[0] for token in argv}
        if {"--micro-batch-size", "--micro-batch-size-per-rank"} <= options:
            self.error(
                "argument --micro-batch-size: not allowed with argument --micro-batch-size-per-rank"
            )
        try:
            parsed = self._parse_launch(argv, namespace)
            settings = machine_settings(parsed)
            if not parsed.platform and parsed.training_profile is None:
                parsed.platform, parsed.hardware_model = resolve_hardware(
                    os.environ.get("GRAPHCAST_PLATFORM")
                )
            platform, model = parsed.platform, parsed.hardware_model
            backend = operator_backend(model, parsed.backend)
            name = parsed.training_profile
            if name is None and backend == "flaggems":
                mode = (
                    "resume" if parsed.resume_checkpoint and parsed.mode == "train" else parsed.mode
                )
                name = training_recipe_for_mode(model, mode)
            reference_execution = (
                not name
                and (parsed.mp, parsed.dp) == (1, 1)
                and task_settings("training", training_platform(parsed)).get(
                    "use_reference_execution", False
                )
            )
            if name:
                profile, runtime = load_profile(name, resume_checkpoint=parsed.resume_checkpoint)
                family = profile["arguments"]["platform"]
                recipe_model = RECIPES["training"][name]["model"]
                if (platform and platform != family) or (model and model != recipe_model):
                    raise ValueError(
                        f"recipe {name} targets {recipe_model} and conflicts with {model or platform}"
                    )
                # Reapply explicit CLI flags on top of the pinned recipe, including
                # flags equal to a generic default. Conflicts are checked in plan_training.
                defaults = profile_defaults(profile, runtime)
                preset = argparse.Namespace(**defaults)
                if parsed.mode == "train":
                    preset.max_updates = profile["default_max_updates"]
                parsed = self._parse_launch(argv, preset)
                parsed.profile_data = profile, runtime
                parsed.reference_defaults = defaults
                config = Path(parsed.flaggems_config).resolve()
                base = Path(defaults["flaggems_config"])
                # Accept the former bundled path only for its own recipe.
                if profile["legacy_list"] and config == base.with_name(profile["legacy_list"]):
                    config = base
                parsed.flaggems_config = str(config)
                parsed.platform, parsed.hardware_model = family, recipe_model
                parsed.training_profile = name
            else:
                if reference_execution:
                    # The course and device backend are selected independently.
                    defaults = {k: v for k, v in FORMAL38["arguments"].items() if k != "backend"}
                    reference = task_settings("training", platform).get(backend)
                    parsed.backend = backend
                    if backend == "flaggems" and not platform_operator_policy(parsed, platform):
                        reference = None
                    if reference:
                        defaults["single_step_rollout_checkpoint"] = "disabled"
                        if (
                            "mesh_edge_input_projection" in reference
                            and parsed.single_step_rollout_checkpoint != "enabled"
                        ):
                            defaults["mesh_edge_input_projection"] = (
                                parsed.mesh_edge_input_projection
                                or reference["mesh_edge_input_projection"]
                            )
                    if parsed.mode == "train":
                        defaults["max_updates"] = FORMAL38["default_max_updates"]
                    parsed = self._parse_launch(argv, argparse.Namespace(**defaults))
                    parsed.platform, parsed.hardware_model = platform, model
                    parsed.reference_defaults = defaults
                    if reference and all(
                        getattr(parsed, k) == v for k, v in defaults.items() if k != "max_updates"
                    ):
                        parsed.reference_variant = reference["variant"]
                        if backend == "native":
                            parsed.native_execution = reference
                parsed.backend = backend
            parsed.reference_execution = reference_execution
            parsed.machine = settings
            return parsed
        except (ValueError, OSError) as exc:
            self.error(str(exc))


def platform_operator_policy(args, platform):
    """Select a device-tested single-card TF32 policy after explicit overrides."""
    if (
        args.backend != "flaggems"
        or args.flaggems_ops is not None
        or args.flaggems_variant != "installed"
        or (args.mp, args.dp) != (1, 1)
        or args.tensor_core != "enabled"
    ):
        return None
    policy = automatic_training_policy(platform)
    if policy is None:
        return None
    config = ROOT / policy["operator_config"]
    # A family-only launch with a manual list is the generic comparison entry.
    if args.flaggems_config and (
        not args.hardware_model or Path(args.flaggems_config).resolve() != config.resolve()
    ):
        return None
    return policy


def platform_training_ops(platform, policy):
    if not policy.get("extra_groups"):
        return ""
    # The PPU clip adapter owns aten._foreach_norm.Scalar.
    ops = training_ops(ROOT / policy["operator_config"], platform, policy)
    return ",".join(op for op in ops if op != "foreach_norm")


def configure_platform_operators(args, contract):
    env = contract["environment"]
    platform = env["GRAPHCAST_PLATFORM"]
    policy = platform_operator_policy(args, platform)
    if policy is None:
        return contract
    config = ROOT / policy["operator_config"]
    env.update(
        policy.get("environment", {}),
        GRAPHCAST_FLAGGEMS_CONFIG=str(config),
        PYTHONDONTWRITEBYTECODE="1",
    )
    env["GRAPHCAST_FLAGGEMS_OPS"] = platform_training_ops(platform, policy)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
    )
    engine = str(ROOT / ENGINE_PATH)
    command = contract["launch_command"]
    index = command.index(engine)
    command[index:index] = [
        str(ROOT / "src/graphcast_compat/training_adapters.py"),
        "--platform-operators",
        platform,
        "--operator-reports",
        str(Path(args.output_dir).resolve() / "operator-reports"),
    ]
    contract["operator_policy_sha256"] = fingerprint(policy)
    contract["operator_policy"] = {
        "name": policy.get("name", platform),
        "platform": platform,
        "adapters": policy.get("adapters", []),
        "actual_coverage": "unverified",
    }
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
        contract["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] = str(
            Path(args.flaggems_source_root).resolve()
        )
    contract = configure_platform_operators(args, contract)
    if args.mode != "train" and args.backend == "flaggems" and "operator_policy" not in contract:
        raise ValueError(f"{args.mode} requires the registered training operator policy")
    return contract


def validate_profile_arguments(args):
    profile, runtime = args.profile_data
    for name, expected in args.reference_defaults.items():
        actual = getattr(args, name)
        if (
            name == "mesh_edge_input_projection"
            and profile.get("variant") == "mesh4"
            and actual == "concatenated"
        ):
            continue  # Explicit comparison or resume of a pre-fusion mesh4 checkpoint.
        if (
            name == "config"
            and args.resume_checkpoint
            and profile.get("resume_config_by_content") is True
        ):
            continue  # Real preflight checks this caller-supplied file against the frozen digest.
        if name in ("config", "flaggems_config"):
            actual = str(Path(actual).resolve())
            expected = str(Path(expected).resolve())
        if actual != expected:
            raise ValueError(
                f"{args.training_profile} conflict: --{name.replace('_', '-')} must be {expected!r}"
            )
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
    return {str(path): sha for path, sha in inputs}
