"""Resolve public commands to an explicit hardware-platform adapter."""

import argparse
import importlib


def platform_main(entry: str, argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=f"GenCast {entry.replace('_', ' ')} on H100 or BW1100",
        add_help=False,
    )
    parser.add_argument("--platform", choices=("h100", "bw1100"))
    parser.add_argument("-h", "--help", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    if args.help and not args.platform:
        parser.print_help()
        return 0
    if not args.platform:
        parser.error("--platform is required: choose h100 or bw1100")
    module_name = (
        "infer_runner"
        if entry == "infer_pipeline" and args.platform == "h100"
        else entry
    )
    module = importlib.import_module(
        f"gencast_pipeline.platforms.{args.platform}.{module_name}"
    )
    if entry == "infer_qualification" and args.platform == "h100":
        remaining.append("--qualify-only")
    return module.main(remaining)
