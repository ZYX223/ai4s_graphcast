"""CPU-only options shared by the public GraphCast training and inference launchers."""
import json
from pathlib import Path

from platform_catalog import MODEL_NAMES, canonical_model, resolve_hardware
from platforms import PLATFORMS


MACHINE_PATH_ALIASES = {
    "inference_case": "inference_case_file",
    "stats": "stats_dir",
    "flaggems_root": "flaggems_source_root",
}


def add_launch_options(parser):
    parser.add_argument("--settings", type=Path, help="Machine JSON; asset paths are relative to this file")
    parser.add_argument("--platform", type=str.lower, choices=sorted(PLATFORMS.keys() | MODEL_NAMES.keys()),
                        help="Exact model for automatic defaults, or a platform family for generic settings")
    parser.add_argument("--backend", choices=("native", "flaggems"), help="Operator implementation")
    parser.add_argument("--physical-devices", help="Visible-device mask in the current container or shell")
    parser.add_argument("--flaggems-source-root", help="Explicit FlagGems source tree")
    locks = parser.add_mutually_exclusive_group()
    locks.add_argument("--operator-lock", type=Path, help="Check an exported operator release before launch")
    locks.add_argument("--write-operator-lock", type=Path, help="Verify and export this release without launching")
    parser.add_argument("--dry-run", action="store_true", help="Print the requested launch without starting a worker")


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


def machine_settings(args):
    values = {}
    if args.settings:
        paths = ("training_flaggems_source_root", "inference_flaggems_source_root",
                 "training_operator_lock", "inference_operator_lock", "corpus", "cache_seed", "diagnostic_runtime", "initial_checkpoint", "inference_weights",
                 *MACHINE_PATH_ALIASES, *MACHINE_PATH_ALIASES.values())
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
    args.platform, args.hardware_model = resolve_hardware(args.platform, getattr(args, "hardware_model", None),
                                                         values.get("platform"), model)
    return values
