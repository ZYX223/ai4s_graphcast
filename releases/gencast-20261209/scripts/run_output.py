"""Report native GenCast progress without adding synchronization to a GPU step."""
from datetime import datetime
import json
import os
import subprocess


def progress(path, offset, total, log):
    """Read complete lines once. A partial last line is retried on the next poll."""
    if path is None or not path.is_file():
        return offset
    with path.open("rb") as stream:
        stream.seek(offset)
        for line in stream:
            if not line.endswith(b"\n"):
                break
            offset += len(line)
            if not line.startswith(b"{"):
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(row, dict):
                continue
            event = row.get("event")
            if event == "weather_step_complete":
                log("Inference", f"step {row['weather_step']}/{total} | +{row['lead_hours']}h | "
                    f"rollout {row['rollout_step_seconds']:.3f} s")
            elif event == "training_update":
                log("Training", f"update {row['update']}/{total} | loss {row['loss']:.8g} | "
                    f"synchronized update {row['seconds']:.3f} s")
            elif event in ("tracing_update", "backend_compilation", "compiled", "saving_checkpoint"):
                log("Training", event)
            elif row.get("phase") in ("fp32_control_gate", "original_qk_gate", "rollout"):
                log("Inference", row["phase"])
    return offset


def report_results(run, inference, workload, qk, log):
    if inference:
        path = run / "verified-gpu-active.json"
        result = json.loads(path.read_text())
        if result["qk"] != qk or not result["accuracy_passed"]:
            raise ValueError(f"Expected verified QK {qk}; check {path}")
        log("Results", f"QK {result['qk']} | mean GPU active {result['mean_gpu_active_s']:.3f} s "
            f"({len(result['measured_steps'])} profiled steps) | {path}")
        for lead in result["leads"]:
            log("Accuracy", f"+{lead['lead_hours']}h vs H100 | overall {lead['overall_mean_percent']:.6g}% "
                f"| Z500 {lead['z500_percent']:.6g}%")
    else:
        path = run / "output/summary.json"
        result = json.loads(path.read_text())
        log("Results", f"{result['steps']} updates | mean synchronized update "
            f"{result['mean_update_seconds']:.3f} s | {path}")
        if workload == "train-official200":
            comparison = json.loads((run / "vs-h100-loss.json").read_text())
            log("Accuracy", f"interval loss error vs H100 {comparison['interval_loss_error_pct']:.6g}% "
                f"| limit {comparison['threshold_pct']}%")


def last_message(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 4096))
        lines = stream.read().decode(errors="replace").strip().splitlines()
    return lines[-1] if lines else ""


def monitor(command, session, workload, qk, card, total, inference):
    tag = session.name
    worker_log = session / "worker.log"
    with (session / "host.log").open("x", buffering=1) as host:
        def emit(text):
            print(text, flush=True)
            print(text, file=host)

        def log(stage, text, level="INFO"):
            stamp = datetime.now().astimezone().isoformat(timespec="seconds")
            emit(f"[{stamp}] [{level}] [{stage}] {text}")

        emit(f"Results: {session}")
        emit(f"Session log: {host.name}")
        log("Run", f"bw1100 | {workload} | physical card {card} | QK {qk}")
        log("Check", f"Checking materials and device availability | worker log: {worker_log}")
        env = dict(os.environ, GENCAST_WORK=str(session), PYTHONUNBUFFERED="1")
        run = session / tag if inference else None
        offset = 0
        with worker_log.open("xb") as raw, subprocess.Popen(
                command, env=env, stdout=raw, stderr=subprocess.STDOUT) as child:
            while True:
                try:
                    code = child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    code = None
                if run is None:
                    run = next(session.glob(f"train_bw1100_QK_*/runs/{tag}"), None)
                if run is not None:
                    events = run / ("run.log" if inference else "output/metrics.jsonl")
                    offset = progress(events, offset, total, log)
                if code is not None:
                    break
        if code:
            reason = last_message(worker_log)
            log("Failure", f"exit {code} | {reason} | details: {worker_log}", "ERROR")
            if inference and (run / "run.log").is_file():
                log("Failure", f"model log: {run / 'run.log'}", "ERROR")
            return code if code > 0 else 128 - code
        try:
            if run is None:
                raise ValueError(f"Training output missing under {session}")
            report_results(run, inference, workload, qk, log)
        except (OSError, ValueError, KeyError) as exc:
            log("Failure", f"Could not verify run results: {exc}", "ERROR")
            return 1
        log("Run", f"Completed | Results: {session}")
    return 0
