"""CPU-only options shared by the public GraphCast training and inference launchers."""

import json
from pathlib import Path

from platform_catalog import MODEL_NAMES, canonical_model, family_model, resolve_hardware
from platforms import PLATFORMS
from platforms.common import DEFAULT_FAMILY

MACHINE_PATH_ALIASES = {
    "inference_case": "inference_case_file",
    "stats": "stats_dir",
    "flaggems_root": "flaggems_source_root",
}


def launch_summary(plan):
    release = plan["operator_release"]
    backend = release["backend"]
    if release.get("public_sources"):
        backend += "@" + release["public_sources"]["commit"][:8]
    label = release["model"] or release["platform"]
    line = f"START {label} {release['mode']}  {release['recipe']}  {backend}"
    if release["task"] == "training":
        return f"{line}  batch={plan['global_batch_size']}  target={plan['stop_at_update']}"
    return f"{line}  precision={plan['requested_precision']}"


def add_launch_options(parser):
    parser.add_argument(
        "--settings", type=Path, help="Machine JSON; asset paths are relative to this file"
    )
    parser.add_argument(
        "--platform",
        type=str.lower,
        choices=sorted(PLATFORMS.keys() | MODEL_NAMES.keys()),
        help="Exact model for automatic defaults, or a platform family for generic settings",
    )
    parser.add_argument("--device", help="Device type, card number or both (e.g. npu, 2, npu:2)")
    parser.add_argument("--backend", choices=("native", "flaggems"), help="Operator implementation")
    parser.add_argument(
        "--physical-devices", help="Visible-device mask in the current container or shell"
    )
    parser.add_argument("--flaggems-source-root", help="Explicit FlagGems source tree")
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument(
        "--reuse-native",
        type=Path,
        help="Require this coverage baseline (default: search sibling runs)",
    )
    reuse.add_argument(
        "--fresh-native", action="store_true", help="Collect a new Native baseline in coverage mode"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the requested launch without starting a worker",
    )


def resolve_device(args):
    """Lower a single-card shorthand to the existing device type and visibility options."""
    if args.device is None:
        return None
    kind, sep, card = args.device.partition(":")
    if kind.isdecimal() and not sep:
        kind, sep, card = None, ":", kind
    elif kind not in DEFAULT_FAMILY:
        raise ValueError("--device expects cuda, npu, musa or a card number")
    if sep:
        if not card.isdecimal():
            raise ValueError("--device requires a numeric card after ':'")
        if args.physical_devices is not None:
            raise ValueError("select a card with either --device or --physical-devices")
        args.physical_devices = card
    if not args.platform and not args.settings:
        # CUDA identifies an API shared by four vendors, not a model recipe.
        if kind is None or kind == "cuda":
            raise ValueError("specify --platform or --settings to select a hardware model")
        args.platform = family_model(DEFAULT_FAMILY[kind])
    return kind


def read_path_config(file, path_fields, *, machine=False):
    file = Path(file).resolve()
    config = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{file}: expected a JSON object")
    unknown = config.keys() - set(path_fields) - ({"platform", "model"} if machine else set())
    if unknown:
        raise ValueError(f"{file}: unknown settings {sorted(unknown)}")
    for key, value in config.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{file}: {key} must be a non-empty string")
        if key in path_fields:
            config[key] = str((file.parent / Path(value).expanduser()).resolve())
    return config


def flaggems_source_root(args, backend):
    if args.flaggems_source_root or backend != "flaggems":
        return args.flaggems_source_root
    return args.machine.get("flaggems_source_root")


def machine_settings(args):
    values = {}
    if args.settings:
        paths = (
            "corpus",
            "cache_seed",
            "initial_checkpoint",
            "inference_weights",
            *MACHINE_PATH_ALIASES,
            *MACHINE_PATH_ALIASES.values(),
        )
        values = read_path_config(args.settings, paths, machine=True)
        for old, current in MACHINE_PATH_ALIASES.items():
            if old in values:
                value = values.pop(old)
                if current in values and values[current] != value:
                    raise ValueError(f"{args.settings}: conflicting paths for {old} and {current}")
                values[current] = value
    model = values.get("model")
    if model and canonical_model(model) is None:
        raise ValueError(f"{args.settings}: unknown model {model!r}")
    args.platform, args.hardware_model = resolve_hardware(
        args.platform, getattr(args, "hardware_model", None), values.get("platform"), model
    )
    return values
