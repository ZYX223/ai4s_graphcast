"""Recover Ascend mixed-task launches from the same capture's CANN export."""

import sqlite3
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from decimal import Decimal

ADDMM = "addmm_grouped_kernel"
INPLACE = "aclnnIndexAdd_InplaceIndexAddAiCore_InplaceIndexAdd"


def _span(event):
    # CANN timestamps in microseconds exceed float precision at the nanosecond scale.
    start = int(Decimal(str(event["ts"])) * 1000)
    return start, start + int(Decimal(str(event["dur"])) * 1000)


def grouped_launches(events, parents, database, marker):
    """Map MIX_AIC children to CPU enqueues, without counting their CANN parents again."""
    tasks, dequeues, enqueues = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, event in enumerate(events):
        if event.get("ph") != "X":
            continue
        name, args = event.get("name"), event.get("args", {})
        if name == "Enqueue@" + ADDMM and event.get("cat") == "enqueue":
            enqueues[args["correlation_id"]].append(i)
        elif name == "Dequeue@" + ADDMM and event.get("cat") == "dequeue":
            dequeues[event["pid"], event["tid"]].append((*_span(event), args["correlation_id"]))
        elif (
            name == "MIX_AIC"
            and event.get("cat") == "unrecognized_npu_task"
            and args.get("Task Type") == name
            and args.get("Physic Stream Id") == event["tid"]
        ):
            key = args["device"], event["tid"], args["Task Id"], args["Model Id"]
            tasks[key].append((*_span(event), i))
    if not tasks:
        return {}
    for queue in dequeues.values():
        queue.sort()
        if any(left[1] > right[0] for left, right in zip(queue, queue[1:], strict=False)):
            raise ValueError("ambiguous CANN dequeue ranges")

    sql = """
        SELECT t.startNs, t.endNs, t.deviceId, t.streamId, t.taskId, t.modelId,
               t.connectionId, a.startNs, a.endNs, a.globalTid
        FROM TASK t JOIN COMPUTE_TASK_INFO i USING(globalTaskId)
        JOIN STRING_IDS n ON i.name=n.id JOIN STRING_IDS k ON t.taskType=k.id
        JOIN CANN_API a ON a.connectionId=t.connectionId
        WHERE n.value=? AND k.value='KERNEL_MIX_AIC'
    """
    links, used = {}, set()
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for start, end, device, stream, task, model, conn, begin, finish, tid in db.execute(
                sql, (ADDMM,)
            ):
                children = tasks.get((f"NPU {device}", stream, task, model), ())
                matches = [i for left, right, i in children if start <= left <= right <= end]
                queue = dequeues.get((tid >> 32, tid & 0xFFFFFFFF), ())
                pos = bisect_right(queue, begin, key=lambda item: item[0]) - 1
                if len(matches) != 1 or pos < 0 or finish > queue[pos][1]:
                    continue
                corr = queue[pos][2]
                if len(enqueues[corr]) != 1:
                    continue
                launch = enqueues[corr][0]
                op = parents.get(launch)
                jit = parents.get(op)
                if (
                    jit is None
                    or events[op]["name"] != ADDMM
                    or not events[jit]["name"].startswith(marker)
                ):
                    continue
                ids = {("task", matches[0]), ("connection", conn), ("queue", corr), ("jit", jit)}
                if used & ids:
                    raise ValueError("ambiguous CANN AddMM launch")
                used.update(ids)
                links[matches[0]] = launch
    except sqlite3.Error as exc:
        raise ValueError(f"invalid CANN profiling database: {exc}") from exc
    return links


def align_index_add(native, flagos):
    # CANN sometimes drops the trailing underscore on the inline ATen call.
    baseline = [r for r in native if r["operator_id"] == "aten::index_add"]
    candidate = [r for r in flagos if r["operator_id"] == "aten::index_add_"]
    if (
        not baseline
        or len(baseline) != len(candidate)
        or any(r["kernel_name"] != INPLACE for r in baseline)
        or any(r["operator_id"] == "aten::index_add_" for r in native)
        or any(r["operator_id"] == "aten::index_add" for r in flagos)
        or any(r["provider"] != "flaggems" for r in candidate)
    ):
        return
    for row in baseline:
        row.update(operator_id="aten::index_add_", normalization_basis="cann_inplace_index_add")
