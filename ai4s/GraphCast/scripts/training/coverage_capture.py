"""Bind paired training profiles to their workload and compiled FlagGems sources."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def kernel_sources(source, triton, gems):
    # A reused cache can contain older builds. Never pick the first of conflicting origins.
    entries = defaultdict(dict)
    package = source / "src/flag_gems"
    generated = gems / "code_cache"
    for ir in triton.rglob("*.ttir"):
        text = ir.read_text(errors="replace")
        location = re.search(r'loc\("([^"]+\.py)":', text)
        if not location:
            continue
        path = Path(location[1]).resolve()
        # Cached IR may refer to a module removed from the verified checkout.
        # Its old Python launcher cannot be imported by this release.
        if path.is_relative_to(package) and not path.exists():
            continue
        owned = path.is_relative_to(package) or path.is_relative_to(generated)
        proof = None
        if owned and path.is_file():
            proof = {"source_sha256": digest(path), "ir_sha256": digest(ir)}
        for name in {ir.stem, *re.findall(r"tt.func\s+public\s+@([\w.$]+)", text)}:
            entries[name][str(path)] = proof
    return {key: value for key, value in entries.items() if all(value.values())}


def capture_manifest(plan, root):
    release = plan["operator_release"]
    env = {**os.environ, **plan["environment"]}
    if (
        plan["mode"] != "coverage"
        or release["source_verification"] != "verified"
        or plan["native_control"]["environment"]["GRAPHCAST_FLAGOS_MODE"] != "off"
    ):
        raise ValueError("expected a verified FlagGems plan with a Native control")
    source = Path(release["source_root"]).resolve()
    triton = Path(env.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache")).resolve()
    gems = Path(env.get("FLAGGEMS_CACHE_DIR", Path.home() / ".flaggems")).resolve()
    symbols = kernel_sources(source, triton, gems)
    if not symbols:
        raise ValueError("no verified FlagGems TTIR sources in the training cache")
    return {
        "schema": "graphcast.training_coverage_capture.v1",
        "platform": plan["hardware_model"],
        "release": release,
        "sampling": plan["sampling"],
        "symbols": symbols,
        "summaries": {
            side: digest(root / side / "summary.json") for side in ("run", "native-control/run")
        },
    }


def save_capture(plan, root):
    manifest = capture_manifest(plan, root)
    if "native_identity" in plan:
        check_runtime(root, root / "native-control")
        workload(root, manifest)
        manifest["native_identity"] = plan["native_identity"]
        manifest["native_files"] = plan.get("native_files") or native_files(root / "native-control")
        manifest["reused_from"] = plan["native_control"].get("reuse_from")
    with (root / "capture.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)


def workload(root, manifest):
    if manifest["schema"] != "graphcast.training_coverage_capture.v1":
        raise ValueError("unsupported training coverage capture")
    if manifest["release"]["source_verification"] != "verified" or not manifest["symbols"]:
        raise ValueError("missing verified FlagGems source evidence")
    for side in ("run", "native-control/run"):
        if digest(root / side / "summary.json") != manifest["summaries"][side]:
            raise ValueError(f"changed training summary: {side}")
    return check_samples(root, root / "native-control", manifest["sampling"])


def check_samples(root, native, sampling):
    budget = sampling["rollout_budget"]
    steps = list(range(2, len(budget) + 1))
    if not steps or sampling["profiled_steps"] != steps or budget[0] != 1:
        raise ValueError("expected one warm-up followed by a profile per update")
    series = []
    for side, mode in ((root, "flaggems"), (native, "torch_native")):
        summary = json.loads((side / "run/summary.json").read_bytes())
        if summary["status"] != "DIAGNOSTIC" or summary["profiled_steps"] != steps:
            raise ValueError(f"incomplete profiling schedule: {side}")
        rows = summary["metrics"]
        if [row["rollout_steps"] for row in rows] != budget or any(
            row["operator_mode"] != mode or not row["grad_ok"] for row in rows
        ):
            raise ValueError(f"invalid paired workload: {side}")
        series.append(rows)
    keys = (
        "step",
        "origins_by_rank",
        "learning_rate",
        "gradient_accumulation_steps",
        "global_batch_size",
    )
    for left, right in zip(*series, strict=True):
        if any(left[k] != right[k] for k in keys):
            raise ValueError("FlagGems and Native training samples differ")
    return budget[1:]


# An ATen child can disappear when its only parent is replaced. Credit it only
# when all baseline launches and the corresponding kernel count agree.
REPLACEMENTS = (
    ("gather", "index_select", "index_select_feature_rows_kernel"),
    ("abs", "isinf", "isinf_func_kernel_rank_1"),
    ("abs", "isinf", "abs_func_kernel_rank_1"),
    ("eq", "isinf", "isinf_func_kernel_rank_1"),
    ("div_", "_index_put_impl_", "_index_put_jit_function"),
    ("arange", "_index_put_impl_", "_index_put_jit_function"),
    ("remainder", "_index_put_impl_", "_index_put_jit_function"),
)


def compare_window(r, candidate, native, sources):
    if candidate["device"] != native["device"]:
        raise ValueError(f"R{r} devices differ")
    baseline = dict(native["calls"])
    outside = baseline.pop("", {})
    native_kernels = {kernel for calls in baseline.values() for kernel in calls}
    hits, mixed = {}, {}
    for op, calls in candidate["calls"].items():
        kernels = {k: n for k, n in calls.items() if k in sources and k not in native_kernels}
        if op and kernels:
            hits[op] = kernels
            if len(kernels) < len(calls):
                mixed[op] = [sum(kernels.values()), sum(calls.values())]
    direct = hits.keys() & baseline.keys()
    matched = {}
    lineage = {
        op: {p: n for p, n in parents.items() if p != op}
        for op, parents in native["parents"].items()
    }
    for child, parent, kernel in REPLACEMENTS:
        if child in direct or child in matched or child not in baseline:
            continue
        mid = "divide_" if child == "div_" else parent
        count = sum(baseline[child].values())
        if (
            lineage.get(child) == {mid: count}
            and (mid == parent or lineage.get(mid) == {parent: count})
            and hits.get(parent, {}).get(kernel) == count
        ):
            matched[child] = [parent, kernel, count]
    return {
        "r": r,
        "covered": len(direct) + len(matched),
        "total": len(baseline),
        "direct": sorted(direct),
        "matched": matched,
        "missing": sorted(baseline.keys() - direct - matched.keys()),
        "hits": hits,
        "mixed": mixed,
        "observed": {op: sum(v.values()) for op, v in candidate["calls"].items()},
        "native_unattributed": native["unknown"],
        "native_outside": outside,
        "candidate_unattributed": candidate["unknown"],
        "candidate_outside": candidate["calls"].get("", {}),
        "native_hash": native["sha"],
        "candidate_hash": candidate["sha"],
        "native_kernels": native["kernels"],
        "candidate_kernels": candidate["kernels"],
    }


def audit(root, manifest):
    from training_trace import read_trace

    if (
        "native_files" in manifest
        and native_files(root / "native-control") != manifest["native_files"]
    ):
        raise ValueError("Native coverage files changed")
    relative = Path("processes/from_00000001/rank_0/hotspot_profile")
    records = []
    for sequence, r in enumerate(workload(root, manifest), 1):
        candidate = read_trace(root / "run" / relative, sequence)
        native = read_trace(root / "native-control/run" / relative, sequence)
        record = compare_window(r, candidate, native, manifest["symbols"])
        records.append(record)
        print(f"R{r}  {record['covered']}/{record['total']}", file=sys.stderr, flush=True)
    return records


def native_files(directory):
    run = directory / "run"
    traces = run / "processes/from_00000001/rank_0/hotspot_profile"
    files = [run / name for name in ("summary.json", "run_config.json", "environment.json")]
    files.extend(p for p in traces.rglob("*") if p.is_file())
    return {str(p.relative_to(directory)): digest(p) for p in files}


def prepare_native(plan):
    from coverage_reuse import device_identity
    from operator_release import fingerprint
    from training.training_profile import FORMAL38, ROOT

    control = plan["native_control"]
    command = list(control["launch_command"])
    for flag in ("--run-dir", "--save-checkpoint"):
        command[command.index(flag) + 1] = "<output>"
    # The course preflight verifies checkpoint, manifest, stats and config hashes.
    # Bind the large ERA5 shards too, since the manifest only contains paths.
    if not plan["inputs"]["corpus"]:
        raise ValueError("coverage requires --corpus")
    corpus = Path(plan["inputs"]["corpus"])
    shards = json.loads(corpus.read_bytes())["shards"]
    # Offline report code and inference collectors do not execute in the Native worker.
    engine = ROOT / "scripts/training"
    sources = [
        engine / name
        for name in (
            "run_official_epoch_training.py",
            "matrix_diagnostics.py",
            "official_epoch_training_file_validation.py",
            "training_support.py",
        )
    ]
    sources.extend(engine.glob("epoch_*.py"))
    sources.extend(
        p
        for p in (ROOT / "src/graphcast_compat").glob("*.py")
        if "inference" not in p.name and not p.name.endswith("_coverage.py")
    )
    sources.append(ROOT / "src/graphcast_compat/assets/google_mesh6_vertices.npy")
    identity = {
        "platform": plan["hardware_model"],
        "sampling": plan["sampling"],
        "device": device_identity(plan["device_mask"]),
        "precision": plan["requested_precision"],
        "inputs": FORMAL38["input_sha256"],
        "engine": fingerprint(command),
        "schedule": plan["schedule_digest"],
        "source": fingerprint({str(p.relative_to(ROOT)): digest(p) for p in sources}),
        "shards": [digest(corpus.parent / item["path"]) for item in shards],
    }
    plan["native_identity"] = identity
    if source := control.get("reuse_from"):
        plan["native_files"] = verify_native(Path(source), identity)


def verify_native(source, identity, current=None):
    manifest = json.loads((source.parent / "capture.json").read_bytes())
    if not isinstance(manifest, dict) or manifest.get("native_identity") != identity:
        raise ValueError("Native coverage platform, device, source, inputs or schedule differ")
    files = native_files(source)
    if files != manifest["native_files"]:
        raise ValueError("Native coverage files changed")
    if current is not None:
        check_runtime(current, source)
        check_samples(current, source, identity["sampling"])
    return files


def check_runtime(root, native):
    for name, ignored in (
        ("environment.json", "hostname"),
        ("run_config.json", "operator_replacement"),
    ):
        sides = []
        for folder in (root, native):
            data = json.loads((folder / "run" / name).read_bytes())
            data.get("resume_contract", data).pop(ignored)
            sides.append(data)
        if sides[0] != sides[1]:
            raise ValueError(f"Native and FlagGems training differ in {name}")
