"""Audit each V16 coverage capture against its own Native control on Ascend."""
import argparse
import ast
from bisect import bisect_right
from collections import Counter, defaultdict
import contextlib
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from ascend_v16 import read, require_hash
from ascend_v16_short8_audit import read_declared_segments


def scopes(connection, prefix):
    """Index same-thread enclosing intervals without guessing by time proximity."""
    events = defaultdict(list)
    query = ("select p.globalTid,p.startNs,p.endNs,s.value from PYTORCH_API p "
             "join STRING_IDS s on s.id=p.name where s.value like ?")
    for tid, start, end, name in connection.execute(query, (prefix + "%",)):
        kind = name[len(prefix):].split(".", 1)[0]
        if kind:
            events[tid].append((int(start), int(end), kind))
    result = {}
    for tid, entries in events.items():
        entries.sort()
        starts, maximum = [], []
        for start, end, _ in entries:
            starts.append(start)
            maximum.append(max(end, maximum[-1] if maximum else end))
        result[tid] = starts, maximum, entries
    return result


def enclosing(index, tid, start, end):
    if tid not in index:
        return None
    starts, maximum, entries = index[tid]
    i = bisect_right(starts, start) - 1
    best, names = None, set()
    while i >= 0 and maximum[i] >= end:
        left, right, name = entries[i]
        span = right - left
        if right >= end and (best is None or span <= best):
            if span != best:
                names.clear()
            best = span
            names.add(name)
        i -= 1
    return names.pop() if len(names) == 1 else None


def attribute(database):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        markers = scopes(db, "GC_OP/aten.")
        framework = scopes(db, "aten::")
        if not markers or not framework:
            raise ValueError(f"missing ATen scopes: {database}")
        raw = {task: (pid, stream, ident, typ, int(start), int(end))
               for task, pid, stream, ident, typ, start, end in db.execute(
            "select t.rowid,t.globalPid,t.streamId,t.taskId,s.value,t.startNs,t.endNs "
            "from TASK t left join STRING_IDS s on s.id=t.taskType")}
        evidence = defaultdict(set)
        for task, tid, start, end, name in db.execute(
                "select t.rowid,p.globalTid,p.startNs,p.endNs,s.value from PYTORCH_API p "
                "join STRING_IDS s on s.id=p.name join CONNECTION_IDS c on c.id=p.connectionId "
                "join TASK t on t.connectionId=c.connectionId"):
            start, end = int(start), int(end)
            op = enclosing(markers, tid, start, end) or enclosing(framework, tid, start, end)
            evidence[task].add((op, name))
    parents = defaultdict(list)
    for task, (pid, stream, ident, typ, start, end) in raw.items():
        if typ == "KERNEL_MIX_AIC" and len(evidence.get(task, ())) == 1:
            parents[pid, stream, ident].append((task, start, end))
    operations = defaultdict(Counter)
    unknown, excluded = Counter(), Counter()
    for task, (pid, stream, ident, typ, start, end) in raw.items():
        if typ in ("MEMCPY_ASYNC", "PLACE_HOLDER_SQE"):
            excluded[typ] += 1
            continue
        rows = evidence.get(task, set())
        if not rows and typ in ("MIX_AIC", "MIX_AIV", "KERNEL_MIX_AIV"):
            possible = [t for t, a, b in parents[pid, stream, ident] if min(b, end) > max(a, start)]
            if len(possible) == 1:
                rows = evidence[possible[0]]
        if len(rows) == 1:
            op, kernel = next(iter(rows))
            if op:
                operations[op][kernel] += 1
                continue
        unknown[str(typ)] += 1
    return dict(database=str(database), raw_tasks=len(raw), excluded=excluded, unknown=unknown,
                operations=dict(operations))


def sources(output, plan):
    root = Path(plan["new_source"])
    manifest = read(root / "retest-source-manifest.json")
    require_hash(root / "retest-source-manifest.json", read(output / "preflight.json")["source_manifest"])
    kernels = defaultdict(list)
    for name, sha in read(output / "imported-flaggems.json").items():
        if manifest.get(name) != sha or not name.startswith("src/flag_gems/"):
            raise ValueError(f"unlocked FlagGems module: {name}")
        require_hash(root / name, sha)
        for node in ast.walk(ast.parse((root / name).read_bytes())):
            if isinstance(node, ast.FunctionDef):
                kernels[node.name].append(name)
    generated = generated_index(output, root, read(output / "imported-flaggems.json"))
    if generated:
        kernels["_index_adjacent_kernel"].extend(generated)
    return kernels


def generated_index(output, source, imported):
    """Reproduce generated kernels using the same locked pure-Python emitter."""
    producer = "src/flag_gems/runtime/backend/_ascend/ops/index.py"
    utility = "src/flag_gems/utils/code_utils.py"
    files = sorted((output / "cache/flaggems/code_cache").glob("ascend_index_adjacent_*.py"))
    pins = {producer: "c96a7975f8e72d0534d63736107b3622d6c204bc4d47de62ff4fc32e3e349301",
            utility: "940e8e18a15272553b516ac3c80eed678c612e57d2c17bb1e00f8b099e30174b"}
    if not files or any(imported.get(name) != sha for name, sha in pins.items()):
        return []
    namespace = dict(contextlib=contextlib, StringIO=StringIO, _LAYOUT_2D_TILE=0, _LAYOUT_SUFFIX_LOOP=1)
    for name, methods in [(utility, {"IndentedBuffer"}), (producer, {"_shape_product",
                          "_write_adjacent_index_configs", "_write_adjacent_index_code"})]:
        path = source / name
        require_hash(path, pins[name])
        nodes = [n for n in ast.parse(path.read_bytes()).body if getattr(n, "name", None) in methods]
        if len(nodes) != len(methods):
            return []
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    origins = []
    for file in files:
        match = re.fullmatch(r"ascend_index_adjacent_shape_(\d+(?:_\d+)*)_start_(\d+)_indices_(\d+)_dtype_.+\.py", file.name)
        if not match:
            return []
        raw = file.read_bytes()
        kernel, = [f for f in ast.parse(raw).body if getattr(f, "name", None) == "_index_adjacent_kernel"]
        tuner, = [d for d in kernel.decorator_list if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "libtuner"]
        values, = [k.value for k in tuner.keywords if k.arg == "configs"]
        configs = [SimpleNamespace(kwargs=ast.literal_eval(call.args[0]),
                                   **{k.arg: ast.literal_eval(k.value) for k in call.keywords}) for call in values.elts]
        shape = tuple(map(int, match[1].split("_")))
        emitted = namespace["_write_adjacent_index_code"](shape, int(match[2]), int(match[3]), configs,
                                                          "_index_adjacent_wrapper", "_index_adjacent_kernel")
        if emitted.getvalue().encode() != raw:
            return []
        origins.append(dict(source=producer, producer_sha256=pins[producer],
                            generated=str(file.relative_to(output)), sha256=hashlib.sha256(raw).hexdigest()))
    return origins


def compare(native, candidate, kernels):
    denominator = set(native["operations"])
    if not denominator:
        raise ValueError("empty Native device operator inventory")
    proved = {}
    for op in sorted(denominator):
        matches = {}
        for name in candidate["operations"].get(op, {}):
            # The locked model's graph_index_fusion_v10 and FlagGems nonmatrix_v13
            # both launch a JIT kernel named _copy_contiguous. The trace contains
            # only the symbol, so it cannot establish which implementation ran.
            if name == "_copy_contiguous":
                continue
            if name.startswith("aclnn") or (name == "_index_adjacent_kernel" and op != "index"):
                continue
            origins = kernels.get(name) or kernels.get(name.split("_kernel_rank_", 1)[0])
            if origins:
                matches[name] = origins
        if matches:
            proved[op] = matches
    fraction = len(proved) / len(denominator)
    return dict(covered=len(proved), native_kinds=len(denominator), fraction=fraction, evidence=proved,
                uncovered=sorted(denominator - proved.keys()), strictly_above_80=fraction > .8,
                complete_native_attribution=not native["unknown"],
                passed=fraction > .8 and not native["unknown"])


def captures(arm):
    schedule = [1, *range(1, 13)]
    rows = read_declared_segments(arm / "run", list(range(1, 14)), schedule)
    record, = (arm / "run").rglob("npu_raw_profiles.json")
    entries = read(record)["captures"]
    if ([e["capture_index"] for e in entries] != list(range(1, 13))
            or [e["local_step"] for e in entries] != list(range(2, 14))
            or len(set(e["path"] for e in entries)) != 12):
        raise ValueError(f"incomplete update-to-capture binding: {record}")
    paths = [Path(e["path"]).resolve() for e in entries]
    if not all(p.is_relative_to(arm.resolve()) for p in paths):
        raise ValueError(f"escaped arm output: {record}")
    return rows, paths


def database(path, export):
    matches = list(path.rglob("ascend_pytorch_profiler_0.db"))
    if not matches and export:
        device_db, = path.glob("PROF_*/msprof_*.db")
        destination = path / "framework-correlations" / "ascend_pytorch_profiler_0.db"
        destination.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            partial = Path(temp) / "merged.db"
            subprocess.run([sys.executable, str(Path(__file__).with_name("ascend_v16_merge_profile.py")),
                            str(path), str(device_db), str(partial)], check=True)
            partial.replace(destination)
        matches = list(path.rglob("ascend_pytorch_profiler_0.db"))
    if len(matches) != 1:
        raise ValueError(f"expected one merged device database under {path}, got {matches}")
    return matches[0]


def audit(output, export):
    native = output / "native-control"
    control = read(native / "native-control.json")
    if control != dict(flaggems_loaded=False, matmul_hf32=True, conv_hf32=True):
        raise ValueError("invalid Native HF32 control")
    plan = read(output / "launch.json")
    if plan["mode"] != "coverage" or plan["matrix_policy"] != "hybrid":
        raise ValueError("wrong candidate mode or matrix policy")
    route = read(output / "hybrid-matrix-routing.json")
    if set(route["native_cases"]) != set(plan["native_cases"]) or min(route["native_cases"].values()) <= 0:
        raise ValueError("five native routes not all exercised")
    cand_rows, cand_paths = captures(output)
    nat_rows, nat_paths = captures(native)
    for a,b in zip(cand_rows,nat_rows):
        for key in ("origins_by_rank", "epoch_plan_digest", "training_flops", "learning_rate"):
            if a[key] != b[key]:
                raise ValueError(f"unmatched coverage workload: {key} at update {a['step']}")
    kernels = sources(output, plan)
    results = []
    for rollout, (cand_path, native_path) in enumerate(zip(cand_paths, nat_paths), 1):
        cand = attribute(database(cand_path, export))
        nat = attribute(database(native_path, export))
        row = dict(rollout=rollout, candidate=cand, native=nat, **compare(nat,cand,kernels))
        results.append(row)
        print(f"R{rollout}: {row['covered']}/{row['native_kinds']}, pass={row['passed']}", flush=True)
    return dict(results=results, all_r_above_80=all(row["passed"] for row in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--export-db", action="store_true", help="export missing merged DBs using the original torch_npu build")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.output, args.export_db)
    with args.report.open("x") as handle:
        json.dump(result, handle, indent=2)
