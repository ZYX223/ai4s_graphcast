"""Select a platform before importing either accelerator stack."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

RELEASE = Path(__file__).resolve().parents[1]
BW_PYTHON = RELEASE.parents[1] / "environments/bw1100/wheel-20261109-v1/conda-env/bin/python"

WORKLOADS = {"infer-short3": "short3", "infer-full30": "full30",
             "train-smoke6": "smoke6", "train-official200": "official200"}


def use_bw_python():
    if Path(sys.executable).absolute() != BW_PYTHON:
        os.execv(str(BW_PYTHON), [str(BW_PYTHON), "-B", __file__, *sys.argv[1:]])


def main():
    if len(sys.argv) > 1 and sys.argv[1] in (*WORKLOADS.values(), "check"):
        # A bare legacy command must remain a preview, including in unattended jobs.
        use_bw_python()
        os.execv(sys.executable, [sys.executable, "-B", str(RELEASE / "scripts/run.py"), *sys.argv[1:]])
    parser = argparse.ArgumentParser(description="GenCast delivery launcher")
    parser.add_argument("--platform", choices=["bw1100", "h100"], default="bw1100")
    parser.add_argument("--case", choices=["gencast-025deg-13l-b1"], default="gencast-025deg-13l-b1")
    parser.add_argument("--workload", choices=WORKLOADS)
    parser.add_argument("--qk", choices=["r8", "rocblas", "flagtree"],
                        help="BW1100 only. Inference: r8 or rocblas. Training: see --list.")
    parser.add_argument("--devices", type=int, metavar="CARD", help="One physical accelerator index")
    parser.add_argument("--work", type=Path, default=Path.home() / "gencast-work")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--plan", action="store_true", help="Print JSON without starting a run")
    args = parser.parse_args()
    if args.platform == "h100":
        from h100_inference import dispatch
        return dispatch(args, parser)
    use_bw_python()
    from run import INFERENCE, ROUTES, d, model_command, verify
    from run_output import monitor
    steps = {**INFERENCE, "smoke6": 6, "official200": 200}
    if args.list:
        print(f"{args.case} | bw1100 | 1 GPU")
        for workload, recipe in WORKLOADS.items():
            print(f"{workload} | --qk {'|'.join(ROUTES[recipe])}")
        return 0
    if args.check:
        verify()
        print("Material SHA, H100 references and training sources verified.")
        return 0
    if not args.workload:
        parser.error("Choose --workload (see --list).")
    action = WORKLOADS[args.workload]
    if args.devices is None and not args.plan:
        parser.error("Execution requires --devices CARD.")
    qk = args.qk or ROUTES[action][0]
    work = args.work.expanduser().resolve()
    if work == d.DELIVERY or work in d.DELIVERY.parents or d.DELIVERY in work.parents:
        parser.error("--work must be separate from the delivery bundle.")
    run_id = "<run-id>" if args.plan else f"{action}-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(4)}"
    session = work / "runs" / d.RELEASE.name / run_id
    try:
        native = model_command(action, args.devices, run_id, qk)
    except ValueError as exc:
        parser.error(str(exc))
    inference = action in INFERENCE
    if args.plan:
        print(json.dumps({
            "status": "PLAN_ONLY", "platform": args.platform, "case": args.case,
            "workload": args.workload, "qk": qk, "devices": [] if args.devices is None else [args.devices],
            "forecast_steps" if inference else "optimizer_updates": steps[action],
            "materials": {role: str(host) for role, (host, _) in d.MATERIAL_MOUNTS.items()},
            "reference": str(d.REFERENCE / d.REFERENCE_PATHS[action]) if action in d.REFERENCE_PATHS else None,
            "work": str(work), "results": str(session), "session_log": str(session / "host.log"),
            "progress": (["weather_step", "lead_hours", "rollout_step_seconds"] if inference else
                         ["update", "loss", "seconds"]),
            "timing": "mean_gpu_active_s (HIP trace)" if inference else "mean_update_seconds (synchronized)",
            "native_command": native if inference else [*native, "--execute"],
        }, indent=2))
        return 0
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    if work.stat().st_uid != os.getuid() or not os.access(work, os.W_OK):
        raise ValueError("--work must be owned and writable by the current user.")
    session.mkdir(parents=True, exist_ok=False)
    worker = [sys.executable, "-B", str(d.RELEASE / "scripts/run.py"), action, "--card",
              str(args.devices), "--qk", qk, "--tag", run_id, "--execute"]
    return monitor(worker, session, args.workload, qk, args.devices, steps[action], inference)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
