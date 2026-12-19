"""Join CANN tasks to PyTorch API scopes offline. Keep the captured database intact."""

import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path


def ascend_trace(manifest, sequence):
    from ascend_profile import ensure_msprof_database

    item = json.loads(manifest.read_bytes())["captures"][sequence - 1]
    if item["capture_index"] != sequence or item["local_step"] != sequence + 1:
        raise ValueError("Ascend profile does not match the measured update")
    capture = manifest.parent / "raw" / Path(item["path"]).name
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Both msprof export and torch_npu's framework parser write into the profile.
        scratch = shutil.copytree(capture, root / capture.name)
        log = root / "export.log"
        try:
            database = ensure_msprof_database(scratch, export_log=log)
        except RuntimeError as exc:
            if log.exists():
                raise RuntimeError(
                    f"CANN export failed for {capture}: {log.read_text()[-800:]}"
                ) from exc
            raise
        # torch_npu keeps process-wide profiler state. Never link a second
        # window with the first window's cached framework identifiers.
        subprocess.run([sys.executable, __file__, str(scratch), str(database)], check=True)
        return attribute(database)


def merge(capture, database):
    import torch_npu
    from torch_npu.profiler.analysis._profiler_config import ProfilerConfig
    from torch_npu.profiler.analysis.prof_common_func._constant import Constant
    from torch_npu.profiler.analysis.prof_common_func._db_manager import TorchDb
    from torch_npu.profiler.analysis.prof_view.prepare_parse._fwk_pre_parser import (
        DbPreParser,
        TaskQueueParser,
        TorchOpParser,
    )
    from torch_npu.profiler.analysis.prof_view.prof_db_parse._fwk_api_db_parser import (
        FwkApiDbParser,
    )

    if torch_npu.__version__.split("+")[0] != "2.10.0":
        raise ValueError("requires the capture's torch_npu 2.10.0 parser")
    totals = "select count(*),sum(endNs-startNs) from TASK"
    with sqlite3.connect(database) as db:
        inventory = db.execute(totals).fetchone()
    params = {"profiler_path": str(capture), "output_path": str(database.parent)}
    ProfilerConfig().load_info(str(capture))
    TorchDb().init(str(database))
    try:
        dependencies = {}
        for label, parser in [
            (Constant.TORCH_OP_PARSER, TorchOpParser),
            (Constant.TASK_QUEUE_PARSER, TaskQueueParser),
            (Constant.DB_PRE_PARSER, DbPreParser),
            (Constant.FWK_API_DB_PARSER, FwkApiDbParser),
        ]:
            status, data = parser(label, params).run(dependencies)
            if status != Constant.SUCCESS:
                raise ValueError(f"original torch_npu parser failed: {label}")
            dependencies[label] = data
    finally:
        TorchDb().close()
    with sqlite3.connect(database) as after:
        if inventory != after.execute(totals).fetchone():
            raise ValueError("device TASK inventory changed during framework merge")
        if not after.execute(
            "select 1 from PYTORCH_API p join CONNECTION_IDS c on p.connectionId=c.id "
            "join TASK t on c.connectionId=t.connectionId limit 1"
        ).fetchone():
            raise ValueError("merged database has no framework-to-device correlations")


def scopes(connection, prefix):
    """Index same-thread enclosing intervals without guessing by time proximity."""
    events = defaultdict(list)
    query = (
        "select p.globalTid,p.startNs,p.endNs,s.value from PYTORCH_API p "
        "join STRING_IDS s on s.id=p.name where s.value like ?"
    )
    for tid, start, end, name in connection.execute(query, (prefix + "%",)):
        kind = name[len(prefix) :].split(".", 1)[0]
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
    from operator_coverage import sha256

    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        devices = db.execute("select distinct deviceId from TASK").fetchall()
        if len(devices) != 1:
            raise ValueError(f"expected one device in {database}")
        markers = scopes(db, "GC_OP/aten.")
        framework = scopes(db, "aten::")
        if not markers or not framework:
            raise ValueError(f"missing ATen scopes: {database}")
        raw = {
            task: (pid, stream, ident, typ, int(start), int(end))
            for task, pid, stream, ident, typ, start, end in db.execute(
                "select t.rowid,t.globalPid,t.streamId,t.taskId,s.value,t.startNs,t.endNs "
                "from TASK t left join STRING_IDS s on s.id=t.taskType"
            )
        }
        evidence = defaultdict(set)
        for task, tid, start, end, name in db.execute(
            "select t.rowid,p.globalTid,p.startNs,p.endNs,s.value from PYTORCH_API p "
            "join STRING_IDS s on s.id=p.name join CONNECTION_IDS c on c.id=p.connectionId "
            "join TASK t on t.connectionId=c.connectionId"
        ):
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
    total = len(raw) - sum(excluded.values())
    if not total or not operations:
        raise ValueError("empty Ascend device profile")
    return {
        "sha": sha256(database),
        "kernels": total,
        "calls": operations,
        "parents": {},
        "unknown": unknown,
        "device": devices[0][0],
    }


if __name__ == "__main__":
    merge(Path(sys.argv[1]), Path(sys.argv[2]))
