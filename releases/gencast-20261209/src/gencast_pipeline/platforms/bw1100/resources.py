"""Read-only HCU resource gates shared by qualification and inference."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess


def _output(args: list[str]) -> str:
    return subprocess.check_output(args, text=True)


def snapshot(hcu: int, policy: str = "standard") -> dict:
    """Take one resource sample; ``idle`` reproduces the B9 memory policy."""
    data = json.loads(
        _output(
            ["/opt/hyhal/bin/hy-smi", "--showuse", "--showmeminfo", "vram", "--json"]
        )
    )["card" + str(hcu)]
    processes = _output(["/opt/hyhal/bin/hy-smi", "--showpids"])
    unknown, on_target = [], []
    for block in re.split(r"\n(?=PID:)", processes):
        match = re.search(r"PID:\s*(\d+)", block)
        if not match:
            continue
        pid = int(match.group(1))
        index = re.search(r"HCU Index:\s*([^\n]*)", block)
        value = index.group(1).strip() if index else ""
        if value:
            if hcu in [int(item) for item in re.findall(r"\d+", value)]:
                on_target.append(pid)
        else:
            kfd = Path("/sys/class/kfd/kfd/proc") / str(pid)
            files = list(kfd.glob("vram_*"))
            occupancy = list(kfd.glob("stats_*/cu_occupancy"))
            empty = bool(files and occupancy) and all(
                int(path.read_text()) == 0 for path in files + occupancy
            )
            unknown.append(
                {
                    "pid": pid,
                    "all_devices_vram_and_CU_zero": empty,
                    "queue_entries": len(list(kfd.glob("queues/*"))),
                }
            )
    used = int(data["vram Total Used Memory (MiB)"])
    utilization = float(data["HCU use (%)"])
    ram = (
        int(
            re.search(
                r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()
            ).group(1)
        )
        * 1024
    )
    result = {
        "physical_hcu": hcu,
        "used_MiB": used,
        "util": utilization,
        "target_compute_pids": on_target,
        "unmapped_contexts": unknown,
        "MemAvailable_bytes": ram,
        "resource_policy": policy,
        "at_utc": datetime.now(timezone.utc).isoformat(),
    }
    no_compute = not on_target and all(
        item["all_devices_vram_and_CU_zero"] and not item["queue_entries"]
        for item in unknown
    )
    result["passed"] = bool(
        used <= 32 and utilization == 0 and no_compute and ram > 16 * 1024**3
    )
    if policy == "standard":
        return result
    if policy != "idle":
        raise ValueError("Resource policy must be standard or idle")
    return _apply_idle_policy(result, hcu, used, utilization, no_compute, ram)


def _apply_idle_policy(result, hcu, used, utilization, no_compute, ram):
    result["original_32MiB_idle_passed"] = result["passed"]
    result["idle_used_MiB_limit"] = 512
    if hcu not in (2, 3, 4, 5):
        result.update(
            passed=False, resource_error="Idle policy is restricted to HCU 2–5"
        )
        return result
    try:
        bus = json.loads(_output(["/opt/hyhal/bin/hy-smi", "--showbus", "--json"]))[
            "card" + str(hcu)
        ]["PCI Bus"].split()[0]
        domain, bus_number, device_function = bus.split(":")
        device, function = device_function.split(".")
        location = (
            (int(bus_number, 16) << 8) | (int(device, 16) << 3) | int(function, 16)
        )
        nodes = []
        for path in Path("/sys/class/kfd/kfd/topology/nodes").glob("*"):
            properties = dict(
                line.split(None, 1)
                for line in (path / "properties").read_text().splitlines()
            )
            gpu = int((path / "gpu_id").read_text())
            if (
                gpu
                and int(properties["domain"]) == int(domain, 16)
                and int(properties["location_id"]) == location
            ):
                nodes.append(gpu)
        if len(nodes) != 1:
            raise RuntimeError("Target PCI to KFD GPU identity not unique")
        process_vram = []
        for path in Path("/sys/class/kfd/kfd/proc").glob("*"):
            try:
                value = int((path / ("vram_" + str(nodes[0]))).read_text())
            except FileNotFoundError:
                if path.exists():
                    raise RuntimeError("Live KFD process has unreadable target VRAM")
                continue
            process_vram.append({"pid": int(path.name), "target_vram_bytes": value})
        result.update(
            target_PCI_bus=bus,
            target_KFD_GPUID=nodes[0],
            target_per_process_vram=process_vram,
        )
    except BaseException as error:
        result.update(passed=False, resource_error=repr(error))
        return result
    result["passed"] = bool(
        used <= 512
        and utilization == 0
        and no_compute
        and all(item["target_vram_bytes"] == 0 for item in process_vram)
        and ram > 16 * 1024**3
    )
    return result
