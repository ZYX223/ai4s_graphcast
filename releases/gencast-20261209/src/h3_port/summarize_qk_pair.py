"""Read the HIPPROF physical-kernel DB and recover each marked weather step."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import statistics


def read(path):
    return json.loads(path.read_text())


def profile(run, kind, steps, launches, records, implementation):
    symbols = read(Path(__file__).with_name("qk_profile_symbols.json"))
    db = sqlite3.connect("file:" + str((run / "trace.db").resolve()) + "?mode=ro", uri=True)
    with db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("HIPPROF database integrity check failed")
        config_key, pid = db.execute("SELECT KEY, PID FROM CONFIG").fetchall()[0]
        model_pid = read(run / "candidate/output/heartbeat.json")["pid"]
        if pid != model_pid:
            raise ValueError("Unexpected process in trace")
        table = "HIPOPS_" + config_key
        matches = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'HIPOPS_*'").fetchall()
        if matches != [(table,)] or not table.replace("_", "").isalnum():
            raise ValueError("Unexpected physical-kernel tables")
        names = dict(db.execute("SELECT STR_ID, STR_NAME FROM STR_TABLE WHERE PID=? AND CONFIG_KEY=? AND TYPE=6", (pid, config_key)))
        markers = len(steps) > 1
        active = not markers
        seen_devices = set()
        result = []
        counts = Counter()
        duration = 0
        last_end = 0

        def finish_step():
            step = steps[len(result)]
            qk = sum(counts[name] for name in symbols[implementation])
            if any(counts[name] != len(widths) * (launches[step-1] // 4) for name,widths in symbols[implementation].items()):
                raise ValueError(("QK bucket count", step, {n:counts[n] for n in symbols[implementation]}))
            other = 'rocblas' if implementation == 'r8' else 'r8'
            if counts['gencast_qk_flagtree'] or any(counts[name] for name in symbols[other]):
                raise ValueError(("Unexpected QK implementation", step))
            av = sum(counts[name] for name in symbols['av'])
            if av != qk:
                raise ValueError(("AV kernel count", step, av, qk))
            if qk != launches[step-1] or qk not in (2496, 2560):
                raise ValueError(("QK coverage", step, qk))
            if counts["gencast_masked_softmax"]:
                raise ValueError("Found an unfused softmax or standalone rounding kernel")
            softmax = counts["gencast_masked_softmax_rne"]
            if softmax != (qk if kind == "candidate" else 0):
                raise ValueError(("softmax coverage", step, softmax))
            if sum(c for n,c in counts.items() if n.startswith("C") and "_A" in n) < qk//4:
                raise ValueError(("Missing native GEMM", step))
            result.append(dict(step=step, gpu_active_s=duration/1e9, sync_s=records[step-1]["compute_seconds"],
                               kernels=sum(counts.values()), qk=qk, av=av, fused_softmax=softmax))

        for begin,end,process,device,name_id in db.execute(
                'SELECT BeginNs, EndNs, pid, dev_id, Name FROM "'+table+'" ORDER BY BeginNs,EndNs'):
            if process != pid or end<begin:
                raise ValueError("Foreign process or invalid interval")
            seen_devices.add(device)
            name = names[int(name_id)]
            if "np104_timing_marker" in name:
                if not markers or begin < last_end:
                    raise ValueError("Invalid profiling boundary")
                if active:
                    finish_step()
                active = not active
                duration = 0
                counts.clear()
                last_end = end
            else:
                if not active:
                    raise ValueError("Kernel outside profiled step")
                duration += max(0, end - max(last_end,begin))
                counts[name] += 1
                last_end = max(last_end,end)
        if not markers:
            finish_step()
        if len(seen_devices)!=1 or len(result)!=len(steps) or (markers and active):
            raise ValueError("Incomplete trace coverage")
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("ref",type=Path)
    parser.add_argument("kind",choices=("candidate","baseline"))
    args=parser.parse_args()
    r,ref,kind=args.run,args.ref,args.kind
    base=r/"candidate/output"
    child_exit=int((r/"child-exit-code.txt").read_text().strip())
    launch_file=r/"exit-code.txt"
    launcher_exit=int(launch_file.read_text().strip()) if launch_file.exists() else None
    if child_exit!=0 or launcher_exit not in (None,0) or (kind=="candidate" and launcher_exit is None):
        raise ValueError(("Exit status",child_exit,launcher_exit))
    if not all((root/"COMPLETED").is_file() for root in (base,ref)):
        raise ValueError("Completion marker missing")
    audit, summary, trace, contract = [read(base/n) for n in ("precision-audit.json","summary.json","aligned-trace.json","run_contract.json")]
    refaudit,refcontract=read(ref/"precision-audit.json"),read(ref/"run_contract.json")
    if (not audit["passed"] or summary["status"]!=audit["status"] or summary["status"]!="COMPLETED"
            or audit["source_manifest_sha256"]!=refaudit["source_manifest_sha256"] or trace["softmax_variant"]!=kind
            or any(contract[k]!=refcontract[k] for k in ("model","rollout","upstream"))
            or any(Path(contract["assets"][k]).name != Path(refcontract["assets"][k]).name for k in ("dataset","checkpoint"))):
        raise ValueError("Model or reference identity mismatch")
    n=summary["steps"]
    steps=[2] if n==3 else list(range(2,n+1))
    records=summary["step_records"]
    if not (n in (3,30) and [r["lead_hours"] for r in records]==list(range(12,12*n+1,12)) and audit["gpu_profile_steps"]==steps):
        raise ValueError("Missing forecast or profiling step")
    accuracy=read(r/"vs-h100/summary.json")
    if accuracy["lead_hours"]!=([12,24,36] if n==3 else [360]) or accuracy["detail_records"]!=len(accuracy["leads"])*78:
        raise ValueError("Incomplete accuracy comparison")
    implementation = audit['qk_backend']
    meta = audit['rectangular_qk_artifacts']
    if (meta['algorithm'] != implementation + '_xf32' or not meta['Bilateral_RNE'] or not meta['FP32_accumulation']
        or sum(trace['av_stablehlo_calls_by_key_width'].values()) != 128
        or trace['rectangular_qk_stablehlo_calls'] != 128 or trace['fused_softmax_stablehlo_calls'] != 128
        or not audit['av_explicit_rne'] or audit['av_p_rne_location'] != 'masked softmax output store'
        or len(audit['rectangular_qk_launches_per_step']) != n):
        raise ValueError("Unexpected compiled QK or AV path")
    measurements=profile(r,kind,steps,audit["rectangular_qk_launches_per_step"],records,implementation)
    times=[row["gpu_active_s"] for row in measurements]
    mean=statistics.mean(times)
    peak=170.3936
    s=dict(qk=implementation,mode=kind, weather_steps=n, measured_steps=steps, gpu_active_sum_s=sum(times), mean_gpu_active_s=mean,
           min_gpu_active_s=min(times), max_gpu_active_s=max(times), stdev_gpu_active_s=statistics.pstdev(times),
           median_gpu_active_s=statistics.median(times), mean_sync_s=statistics.mean(r["sync_s"] for r in measurements),
           peak_tflops=peak, h3_ref_tflops_per_step=2508.432, actual_gemm_tflops_per_step=1100.6883375103998,
           h3_equiv_mfu_pct=100*2508.432/(mean*peak), shape_gemm_mfu_pct=100*1100.6883375103998/(mean*peak),
           model_exit_code=child_exit, launcher_exit_code=launcher_exit, accuracy_passed=accuracy["acceptance_passed"],
           leads=[{k:row[k] for k in ("lead_hours","overall_mean_percent","z500_percent")} for row in accuracy["leads"]],
           trace_source="HIPPROF trace.db",steady=measurements)
    print(json.dumps({k:v for k,v in s.items() if k not in ("steady","measured_steps")}))
    path=r/"verified-gpu-active.json"
    with path.open("w") as out:json.dump(s,out,indent=2)

if __name__=="__main__":
    main()
