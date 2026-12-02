"""CPU-only checks for 810E selection from the public inference launcher."""
import fcntl
import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inference import launch_inference as launcher

BUSES = ["0001:c9:00.0", "0001:c8:00.0"]


def report(*, busy=(), memory=(1, 1), util=(0, 0), temp=(34, 34), ecc=(0, 0)):
    rows = []
    for i, bus in enumerate(BUSES):
        rows.extend([f"| {i}  PPU-ZW810E   N/A | 0000{bus.upper()} | {ecc[i]} |",
                     f"| N/A {temp[i]}C N/A 95W / 400W | {memory[i]}MiB / 98304MiB | {util[i]}% Default |"])
    processes = [f"| {i} N/A N/A 1234 C python 1MiB |" for i in busy]
    return "\n".join([*rows, "| Processes: |", "| PPU GI CI PID Type Process name PPU Memory |",
                      *(processes or ["| No running processes found |"]), "+------------------+"])


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    from inference import ppu_devices
    for key in ("CUDA_VISIBLE_DEVICES", "DEVICE", "GRAPHCAST_BACKEND", "GRAPHCAST_FLAGGEMS_SOURCE_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GRAPHCAST_810E_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(ppu_devices, "require_host_pid_view", lambda: None)
    monkeypatch.chdir(tmp_path)
    # launch_inference changes cwd before exec. pytest restores cwd after each test.
    case = tmp_path / "case.json"
    case.write_text(json.dumps(dict(inputs="in.nc", target_template="t.nc", rollout_forcings="f.nc")))
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps(dict(platform="810e", inference_case_file="case.json")))
    state = dict(smi=report(busy=(0,)), probes=[], reads=0, workers=[])

    def visible(env):
        mask = env.get("CUDA_VISIBLE_DEVICES")
        state["probes"].append(mask)
        return BUSES if mask is None else [BUSES[int(token)] for token in mask.split(",")]

    def inventory():
        state["reads"] += 1
        return ppu_devices.parse_idle_devices(state["smi"])

    def worker(executable, argv, env):
        state["workers"].append(env.get("CUDA_VISIBLE_DEVICES"))

    monkeypatch.setattr(ppu_devices, "visible_pci", visible)
    monkeypatch.setattr(ppu_devices, "idle_devices", inventory)
    monkeypatch.setattr(os, "execvpe", worker)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["infer", "--settings", str(machine), *args])
        launcher.main()

    return state, run


def test_busy_zero_selects_one_at_exec(invoke, tmp_path, monkeypatch):
    state, run = invoke
    def worker(_, argv, env):
        assert argv[1].endswith("run_operational_40step_inference.py")
        assert env["CUDA_VISIBLE_DEVICES"] == "1"
        with next(tmp_path.glob("*.lock")).open() as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state["workers"].append("1")
    monkeypatch.setattr(os, "execvpe", worker)
    run()
    assert state["workers"] == ["1"]
    assert state["probes"] == [None, "1"] and state["reads"] == 2


@pytest.mark.parametrize("mask,flags,expected", [
    (None, ["--physical-devices", "0"], "0"), ("1", [], "1"),
    ("1,0", ["--physical-devices", "0"], "0"),
])
def test_explicit_and_single_assignment(invoke, monkeypatch, mask, flags, expected):
    state, run = invoke
    if mask is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    run(*flags)
    assert state["workers"] == [expected] and not state["probes"] and not state["reads"]


@pytest.mark.parametrize("mask,flags", [("1", ["--physical-devices", "0"]), ("", []), ("-1", []),
                                          ("0,0", []), ("1,", [])])
def test_cannot_expand_or_misread_allocation(invoke, monkeypatch, mask, flags):
    state, run = invoke
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(SystemExit):
        run(*flags)
    assert not state["workers"]


def test_respects_reordered_assignment(invoke, monkeypatch):
    state, run = invoke
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    state["smi"] = report()
    run()
    assert state["probes"] == ["1,0", "1"] and state["workers"] == ["1"]


@pytest.mark.parametrize("smi", [report(busy=(0,1)), report(memory=(3,4)),
                                 report(ecc=(1,0), temp=(34,80)), report(util=(5,8)),
                                 report().replace("No running processes found", "Unreadable")])
def test_no_verified_idle_card_exits_before_worker(invoke, smi):
    state, run = invoke
    state["smi"] = smi
    with pytest.raises(SystemExit):
        run()
    assert not state["workers"]


def test_dry_run_is_offline(invoke, capsys):
    state, run = invoke
    run("--dry-run")
    assert json.loads(capsys.readouterr().out)["device_selection"] == "auto_idle"
    assert not state["probes"] and not state["reads"] and not state["workers"]


def test_older_810e_capacity_and_truncated_process_table(invoke):
    from inference import ppu_devices
    raw = report(busy=(0,)).replace("98304MiB", "97920MiB")
    assert ppu_devices.parse_idle_devices(raw) == {BUSES[1]}
    with pytest.raises(ValueError, match="truncated"):
        ppu_devices.parse_idle_devices(raw.rsplit("\n", 1)[0])


def test_locked_card_and_changed_occupancy(invoke, monkeypatch, tmp_path):
    from inference import ppu_devices
    state, run = invoke
    both = set(BUSES)
    snapshots = iter([both, {BUSES[1]}, both])
    monkeypatch.setattr(ppu_devices, "idle_devices", lambda: next(snapshots))
    run()
    assert state["workers"] == ["1"]
    # An existing launcher already owns card 0. Card 1 is still available.
    with (tmp_path / f"graphcast-810e-{BUSES[0]}.lock").open() as occupied:
        fcntl.flock(occupied, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr(ppu_devices, "idle_devices", lambda: both)
        run()
    assert state["workers"] == ["1", "1"]


def test_private_pid_view_cannot_mark_a_card_free(invoke, monkeypatch):
    from inference import ppu_devices
    state, run = invoke
    def private_namespace():
        raise ValueError("no host PID view")
    monkeypatch.setattr(ppu_devices, "require_host_pid_view", private_namespace)
    with pytest.raises(SystemExit):
        run()
    assert not state["workers"] and not state["reads"]


def test_uses_pci_when_smi_and_runtime_numbering_differ(invoke, monkeypatch):
    from inference import ppu_devices
    state, run = invoke
    def reversed_runtime(env):
        mask = env.get("CUDA_VISIBLE_DEVICES")
        return list(reversed(BUSES)) if mask is None else [BUSES[1 - int(mask)]]
    monkeypatch.setattr(ppu_devices, "visible_pci", reversed_runtime)
    run()
    # SMI 0 is busy. SMI 1 maps to runtime token 0.
    assert state["workers"] == ["0"]


def test_rejects_unexpected_pci_after_masking(invoke, monkeypatch):
    from inference import ppu_devices
    state, run = invoke
    monkeypatch.setattr(ppu_devices, "visible_pci",
                        lambda env: BUSES if "CUDA_VISIBLE_DEVICES" not in env else [BUSES[0]])
    with pytest.raises(SystemExit):
        run()
    assert not state["workers"]


def test_single_device_container_keeps_implicit_mapping(invoke, monkeypatch):
    from inference import ppu_devices
    state, run = invoke
    monkeypatch.setattr(ppu_devices, "visible_pci", lambda env: [BUSES[1]])
    run()
    assert state["workers"] == [None] and not state["reads"]


def test_reservation_survives_exec_and_releases_on_exit(tmp_path):
    import subprocess
    worker = tmp_path / "capture"
    worker.write_text(f"#!{sys.executable}\n" + """
import fcntl, os
from pathlib import Path
assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
with next(Path(os.environ["GRAPHCAST_810E_LOCK_DIR"]).glob("*.lock")).open() as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("worker inherited reservation")
    else:
        raise RuntimeError("reservation lost at exec")
""")
    worker.chmod(0o755)
    fixture = """
import os, sys
from inference import ppu_devices
from inference.launch_inference import main
buses = ["0001:c9:00.0", "0001:c8:00.0"]
ppu_devices.require_host_pid_view = lambda: None
ppu_devices.visible_pci = lambda env: [buses[1]] if env.get("CUDA_VISIBLE_DEVICES") == "1" else buses
ppu_devices.idle_devices = lambda: set(buses[1:])
main()
"""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts"), "PYTHON_BIN": str(worker),
           "GRAPHCAST_810E_LOCK_DIR": str(tmp_path)}
    for key in ("CUDA_VISIBLE_DEVICES", "DEVICE", "GRAPHCAST_FLAGGEMS_SOURCE_ROOT"):
        env.pop(key, None)
    run = subprocess.run([sys.executable, "-c", fixture, "--platform", "810e", "--backend", "native", "--smoke"],
                         env=env, text=True, capture_output=True, cwd=tmp_path, timeout=10)
    assert run.returncode == 0, run.stderr
    assert "worker inherited reservation" in run.stdout
    with next(tmp_path.glob("*.lock")).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
