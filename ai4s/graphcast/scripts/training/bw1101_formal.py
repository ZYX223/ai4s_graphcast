"""Continuous BW1101 training with the numerical adapters from the writeback bundle."""
import argparse
import ctypes
import hashlib
import inspect
import json
import math
from pathlib import Path
import runpy
import sys


def check_hash(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"unexpected BW runtime file: {path}")


def verify_device(torch, pci):
    library = Path("/opt/dtk/hip/lib/libgalaxyhip.so.5.2.26113.2065-6699a1f0")
    loaded = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
              if "/libgalaxyhip.so" in line}
    if not torch.version.hip or loaded != {str(library)}:
        raise ValueError("unexpected HIP runtime")
    check_hash(library, "b125b6b4153f5d25dd8e445b43b2f57b0eab9b6305eb765430a82a4359e1870b")
    hip = ctypes.CDLL(str(library))
    count, bus = ctypes.c_int(), ctypes.create_string_buffer(64)
    hip.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    hip.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    if (hip.hipGetDeviceCount(ctypes.byref(count)) or count.value != 1
            or hip.hipDeviceGetPCIBusId(bus, len(bus), 0) or bus.value.decode() != pci):
        raise ValueError(f"expected one visible BW1101 at {pci}")


def install_native_dw(plan, mm):
    if "native_dw" not in plan:
        return None
    path = Path(plan["native_dw_path"])
    check_hash(path, plan["native_dw"]["sha256"])
    adapter = runpy.run_path(str(path))
    return adapter["NativeDW"](inspect.getmodule(mm)).install()


def run(plan):
    # The verified -S bootstrap exposes the pinned model, source and bundle.
    import torch
    verify_device(torch, plan["expected_pci_bus"])
    from graphcast_compat import backend
    backend._activate_flaggems_source_root()
    import flag_gems
    import fusion_routing
    from coverage_extension import ClipRouting
    from exit_capture import install_exit_capture

    source, out = Path(plan["new_source"]).resolve(), Path(plan["output_dir"])
    if Path(flag_gems.__file__).resolve() != source / "src/flag_gems/__init__.py":
        raise ValueError("FlagGems import origin differs from the writeback source")
    imports = {}
    for op, key in (("mm", "expected_mm_sha"), ("addmm", "expected_addmm_sha"),
                    ("layer_norm_backward", "expected_ln_sha")):
        file = Path(inspect.getsourcefile(inspect.unwrap(getattr(flag_gems, op)))).resolve()
        if not file.is_relative_to(source):
            raise ValueError(f"operator {op} is outside the pinned source")
        check_hash(file, plan[key])
        imports[op] = dict(path=str(file), sha256=plan[key])
    check_hash(inspect.getsourcefile(torch.nn.utils.clip_grad_norm_), plan["expected_clip_source_sha256"])
    fusion = fusion_routing.install()
    check_hash(inspect.getsourcefile(fusion.provider), plan["expected_pair_sha"])
    native = install_native_dw(plan, flag_gems.mm)
    clip = ClipRouting(torch, flag_gems).install()
    (out / "import-receipt.json").write_text(json.dumps(dict(operators=imports, pci=plan["expected_pci_bus"])))
    captured = False

    def capture(phase):
        nonlocal captured
        if captured:
            return
        record = dict(phase=phase, fusion=fusion.record(), clip=clip.record(),
                      matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                      convolution_tf32=torch.backends.cudnn.allow_tf32)
        (out / "exit-routing.json").write_text(json.dumps(record))
        if native is not None:
            report = native.close()
            report["adapter_sha256"] = plan["native_dw"]["sha256"]
            (out / "native-dw.json").write_text(json.dumps(report))
        clip.close()
        fusion.close()
        captured = True

    install_exit_capture(capture)
    sys.argv = plan["adapter_command"]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        capture("worker_exit")


def validate_course(out, schedule_digest):
    run_dir = out / "run"
    summary = json.loads((run_dir / "summary.json").read_text())
    rows = summary["metrics"]
    checkpoint = run_dir / "final_checkpoint.pt"
    if (summary["status"] != "OK" or summary["completed_optimizer_steps"] != 38
            or summary["target_optimizer_updates"] != 38 or summary["schedule_digest"] != schedule_digest
            or [r["step"] for r in rows] != list(range(1, 39))
            or [r["rollout_steps"] for r in rows] != [1] * 16 + [r for r in range(2, 13) for _ in range(2)]
            or not all(r["grad_ok"] and math.isfinite(r["loss"]) and math.isfinite(r["end_to_end_step_seconds"])
                       and r["end_to_end_step_seconds"] > 0 for r in rows)
            or Path(summary["saved_checkpoint"]) != checkpoint or not checkpoint.is_file()
            or not (run_dir / "COMPLETED").is_file()):
        raise ValueError("incomplete BW1101 continuous course or checkpoint")
    routes = json.loads((out / "exit-routing.json").read_text())
    if not (routes["matmul_tf32"] and routes["convolution_tf32"] and any(routes["fusion"]["counts"].values())
            and any(routes["clip"]["calls"].values())):
        raise ValueError("missing BW1101 writeback runtime routing or precision evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    run(json.loads(parser.parse_args().plan.read_text()))
