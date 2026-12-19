"""Select one visible 810E before the inference worker starts."""

import ctypes
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

# visible_pci starts this file directly in a fresh interpreter.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from platforms.common import PLATFORMS
else:
    from .common import PLATFORMS

MASK = PLATFORMS["thead"].visibility
DEVICE_ID = re.compile(r"(?:0|[1-9][0-9]*|GPU-[a-fA-F0-9]+(?:-[a-fA-F0-9]+)*)")


def selection_policy(requested, inherited):
    allowed = None if inherited is None else [item.strip() for item in inherited.split(",")]
    if allowed is not None and (
        len(allowed) != len(set(allowed)) or not all(DEVICE_ID.fullmatch(item) for item in allowed)
    ):
        raise ValueError(f"empty or invalid 810E allocation: {MASK}={inherited!r}")
    if requested is not None:
        if not DEVICE_ID.fullmatch(requested):
            raise ValueError("--physical-devices requires one 810E device identifier")
        if allowed is not None and requested not in allowed:
            raise ValueError(
                f"810E device {requested} is outside the allocation {MASK}={inherited}"
            )
        return "explicit"
    if allowed is not None and len(allowed) == 1:
        return "assigned"
    return "auto_idle"


def pci_address(value):
    match = re.fullmatch(r"([\da-f]{4,8})(:[\da-f]{2}:[\da-f]{2}\.[0-7])", value.lower())
    if not match:
        raise ValueError(f"invalid PPU PCI address: {value!r}")
    return f"{int(match[1], 16):04x}{match[2]}"


def runtime_pci():
    """Enumerate the CUDA-compatible PPU runtime in a short-lived probe process."""
    try:
        lib = ctypes.CDLL("libcudart.so")
    except OSError:
        lib = ctypes.CDLL("/usr/local/PPU_SDK/CUDA_SDK/lib64/libcudart.so")
    count = ctypes.c_int()
    if lib.cudaGetDeviceCount(ctypes.byref(count)):
        raise ValueError("810E runtime failed to enumerate visible devices")
    result = []
    for index in range(count.value):
        buf = ctypes.create_string_buffer(32)
        if lib.cudaDeviceGetPCIBusId(buf, len(buf), index):
            raise ValueError(f"810E runtime failed to read PCI for logical device {index}")
        result.append(pci_address(buf.value.decode("ascii")))
    return result


def command_output(command, env=None):
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"810E device check timed out: {command[0]}") from error
    if result.returncode:
        raise ValueError(f"810E device check failed: {command[0]}: {result.stderr.strip()}")
    return result.stdout


def visible_pci(env):
    # Changing CUDA_VISIBLE_DEVICES after CUDA initialization cannot narrow this process.
    return json.loads(command_output([sys.executable, __file__], env))


def parse_idle_devices(raw):
    if raw.count("Processes:") != 1:
        raise ValueError("ppu-smi: missing or ambiguous process table")
    devices, processes = raw.split("Processes:")
    if not re.search(r"^\+[-+]+\+\s*\Z", processes, re.M):
        raise ValueError("ppu-smi: truncated process table")
    rows = re.findall(
        r"^\|\s*(\d+)\s+(PPU-\S+)\s+N/A\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*\n([^\n]+)", devices, re.M
    )
    seen = {}
    idle = {}
    for index, model, bus, ecc, detail in rows:
        bus = pci_address(bus)
        if index in seen or bus in seen.values():
            raise ValueError("ppu-smi: duplicate device identity")
        seen[index] = bus
        m = re.search(
            r"(\d+)C\s+N/A\s+(\d+)W\s*/\s*(\d+)W\s*\|\s*(\d+)MiB\s*/\s*(\d+)MiB\s*\|\s*(\d+)%\s+Default",
            detail,
        )
        if model == "PPU-ZW810E" and ecc == "0" and m:
            temp, watts, cap, used, total, util = map(int, m.groups())
            if 0 < temp < 80 and 0 < watts <= cap and used <= 2 < total and util == 0:
                idle[index] = bus
    occupied = set()
    empty = False
    for line in processes.splitlines():
        text = line.strip().strip("| ").strip()
        if not text or set(text) <= set("+-= ") or text.startswith(("PPU ", "ID ", "Usage")):
            continue
        if text == "No running processes found":
            empty = True
            continue
        m = re.fullmatch(
            r"(\d+)\s+(?:N/A|\d+)\s+(?:N/A|\d+)\s+([1-9]\d*)\s+\S+\s+.+\s+(?:\d+\s*MiB|N/A)", text
        )
        if not m or m[1] not in seen:
            raise ValueError(f"ppu-smi: unrecognized process entry: {text}")
        occupied.add(m[1])
    if not seen or empty == bool(occupied):
        raise ValueError("ppu-smi: incomplete inventory or inconsistent process table")
    return {bus for index, bus in idle.items() if index not in occupied}


def require_host_pid_view():
    # Linux PROC_PID_INIT_INO identifies the initial (host) PID namespace.
    if not sys.platform.startswith("linux") or os.stat("/proc/self/ns/pid").st_ino != 0xEFFFFFFC:
        raise ValueError(
            "810E multi-card auto-selection needs host PID visibility for ppu-smi; "
            "use --pid=host or pass an assigned single card"
        )


def idle_devices():
    cmd = shutil.which("ppu-smi") or "/usr/local/bin/ppu-smi"
    return parse_idle_devices(command_output([cmd]))


def shared_lock_dir(env):
    if "GRAPHCAST_810E_LOCK_DIR" in env:
        directory = Path(env["GRAPHCAST_810E_LOCK_DIR"])
        if not directory.is_absolute():
            raise ValueError("GRAPHCAST_810E_LOCK_DIR must name an absolute host-shared directory")
        return directory
    directory = Path("/run/lock")
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        try:
            shared = directory.samefile("/proc/1/root/run/lock")
        except OSError:
            shared = False
        if not shared:
            raise ValueError(
                "bind-mount a host lock directory shared by all 810E launchers and "
                "set GRAPHCAST_810E_LOCK_DIR to its container path"
            )
    return directory


@contextmanager
def select_for_worker(policy, env):
    if policy != "auto_idle":
        print(f"810E {policy}: {MASK}={env[MASK]}", flush=True)
        yield
        return

    visible = visible_pci(env)
    if not visible or len(set(visible)) != len(visible):
        raise ValueError("810E runtime returned no visible devices or ambiguous PCI addresses")
    mask = env.get(MASK)
    tokens = (
        [s.strip() for s in mask.split(",")]
        if mask is not None
        else [str(i) for i in range(len(visible))]
    )
    if len(tokens) != len(visible):
        raise ValueError(f"810E runtime device count differs from {MASK}={mask}")
    if len(visible) == 1:
        print(f"810E single visible device: logical 0, PCI {visible[0]}", flush=True)
        yield
        return

    require_host_pid_view()
    available = idle_devices()
    import fcntl

    lock_dir = shared_lock_dir(env)
    for token, bus in zip(tokens, visible, strict=False):
        if bus not in available:
            continue
        # Keep one persistent inode per PCI, shared by cooperating launchers. Do not unlink.
        path = lock_dir / f"graphcast-810e-{bus}.lock"
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            fd = os.open(path, flags)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"invalid 810E reservation file: {path}")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if visible_pci({**env, MASK: token}) != [bus]:
                raise ValueError(f"810E mask {token} does not expose PCI {bus} as logical device 0")
            if bus not in idle_devices():
                continue
            env[MASK] = token
            os.set_inheritable(fd, True)  # keep the reservation across exec, until the worker exits
            print(f"810E auto-selected: {MASK}={token}, logical 0, PCI {bus}", flush=True)
            yield
            return
        finally:
            os.close(fd)
    raise ValueError("no idle, healthy and unlocked 810E in the visible allocation")


if __name__ == "__main__":
    print(json.dumps(runtime_pci()))
