"""Automatic and explicit reuse of a paired capture's Native side, shared by train and infer."""

import hashlib
import os
from pathlib import Path


def configure_reuse(args, plan, side):
    if "native_control" not in plan:
        if args.reuse_native or args.fresh_native:
            raise ValueError("--reuse-native and --fresh-native require paired --mode coverage")
        return
    control = plan["native_control"]
    if args.reuse_native is None:
        control["reuse_policy"] = "fresh" if args.fresh_native else "auto"
        return
    previous = args.reuse_native.resolve()
    if args.output_dir and previous == Path(args.output_dir).resolve():
        raise ValueError("--reuse-native needs a new output directory")
    control.update(reuse_policy="explicit", reuse_from=str(previous / side))


def native_candidates(control, target, manifest):
    """Only original captures in the same run group, newest first."""
    if control["reuse_policy"] != "auto":
        return []
    output = target.parent.resolve()
    candidates = []
    for side in output.parent.glob(f"*/{target.name}"):
        if side.parent == output or side.parent.is_symlink() or side.is_symlink():
            continue
        try:
            candidates.append(((side.parent / manifest).stat().st_mtime_ns, side))
        except OSError:
            continue
    return [side for _, side in sorted(candidates, reverse=True)]


def find_native(candidates, verify):
    for side in candidates:
        try:
            if evidence := verify(side):
                return side, evidence
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"SKIP Native  {side}  {error}", flush=True)
    return None, None


def device_identity(mask):
    # Containers can expose different physical cards as the same logical device 0.
    boot = Path("/proc/sys/kernel/random/boot_id")
    nodes = [
        p
        for pattern in (
            "dri/renderD*",
            "alixpu_ppu*",
            "davinci[0-9]*",
            "musa[0-9]*",
            "nvidia[0-9]*",
        )
        for p in Path("/dev").glob(pattern)
    ]
    # Some runtimes remap their selected card to visible ordinal 0.
    physical = ("MTHREADS_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")
    outer = {key: os.environ[key] for key in physical if key in os.environ}
    return dict(
        mask=mask,
        nodes=sorted(p.name for p in nodes),
        **outer,
        host=hashlib.sha256(boot.read_bytes()).hexdigest() if boot.exists() else None,
    )


def link_native(source, target):
    # Keep the standard offline layout without duplicating multi-GB traces.
    source = Path(source).resolve(strict=True)
    target.symlink_to(os.path.relpath(source, target.parent.resolve()), target_is_directory=True)
    print(f"REUSE Native  {source}", flush=True)
