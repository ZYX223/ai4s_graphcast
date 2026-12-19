"""Exercise the real adapter wrapper lifecycle with CPU-only boundary doubles."""

import importlib.util
import json
import runpy
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_wrapper():
    spec = importlib.util.spec_from_file_location(
        "adapter_entry", ROOT / "src/graphcast_compat/training_adapters.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_cannot_silently_omit_clip_or_layernorm(tmp_path, monkeypatch):
    wrapper = load_wrapper()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wrapper",
            "--training-profile",
            "c550-c03e",
            "--layernorm-report",
            str(tmp_path / "ln.json"),
            str(ROOT / "scripts/training/run_official_epoch_training.py"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        wrapper.main()
    assert error.value.code == 2


@pytest.mark.parametrize("fail", [False, True])
def test_adapters_enclose_engine_and_restore_on_success_or_failure(tmp_path, monkeypatch, fail):
    wrapper = load_wrapper()
    events = []

    class Adapter:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            events.append("enter:" + self.name)
            return self

        def __exit__(self, *exc):
            events.append("exit:" + self.name)

        def metadata(self):
            return {"adapter": self.name}

    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from platforms import c550

    monkeypatch.setattr(c550, "c550_clip_adapter", lambda annotation: Adapter("clip"))
    package = types.ModuleType("graphcast_compat")
    ln = types.ModuleType("graphcast_compat.training_layernorm_routing")
    ln.ModelLayerNormRouting = lambda: Adapter("ln")
    monkeypatch.setitem(sys.modules, "graphcast_compat", package)
    monkeypatch.setitem(sys.modules, ln.__name__, ln)

    def engine(*args, **kwargs):
        assert events == ["enter:clip", "enter:ln"]
        events.append("engine")
        if fail:
            raise RuntimeError("engine failure")

    monkeypatch.setattr(wrapper.runpy, "run_path", engine)
    argv = [
        "wrapper",
        "--training-profile",
        "c550-c03e",
        "--layernorm-report",
        str(tmp_path / "ln.json"),
        "--clip-report",
        str(tmp_path / "clip.json"),
        str(ROOT / "scripts/training/run_official_epoch_training.py"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    original_exit = wrapper.os._exit
    if fail:
        with pytest.raises(RuntimeError, match="engine failure"):
            wrapper.main()
    else:
        wrapper.main()
    assert events[-2:] == ["exit:ln", "exit:clip"]
    assert wrapper.os._exit is original_exit
    assert sys.argv is argv
    assert (tmp_path / "ln.json").is_file() and (tmp_path / "clip.json").is_file()


def test_c550_adapter_rejects_invalid_explicit_source_before_torch_import(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from platforms import c550

    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="FlagGems source tree missing"):
        c550.c550_clip_adapter()


@pytest.mark.parametrize("fault", [None, "package", "devices", "vendor"])
def test_actual_import_binding_and_clip_lifecycle(tmp_path, monkeypatch, fault):
    """Verify FlagGems import origin anti-shadowing and ClipRouting lifecycle."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from platforms import c550

    source = tmp_path / "gems"
    package = source / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# fixture\n")
    gems = types.ModuleType("flag_gems")
    gems.__file__ = str(package / "__init__.py")
    for name in ("mm", "addmm", "index_select", "layer_norm_backward"):
        path = package / (name + ".py")
        path.write_text(f"def {name}(*args, **kwargs): return None\n")
        space = {}
        exec(compile(path.read_text(), str(path), "exec"), space)
        setattr(gems, name, space[name])
    clip_path = tmp_path / "clip.py"
    clip_path.write_text("def clip(*args, **kwargs): return 7\n")
    space = {}
    exec(compile(clip_path.read_text(), str(clip_path), "exec"), space)
    original = space["clip"]
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(device_count=lambda: 2 if fault == "devices" else 1)
    torch.nn = types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=original))
    torch.__version__ = "CPU-test-double"
    dispatch = types.ModuleType("torch.utils._python_dispatch")

    class Mode:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    dispatch.TorchDispatchMode = Mode
    compat = types.ModuleType("graphcast_compat")
    compat.backend = types.SimpleNamespace(_activate_flaggems_source_root=lambda: None)
    clip_spec = importlib.util.spec_from_file_location(
        "graphcast_compat.training_clip_routing",
        ROOT / "src/graphcast_compat/training_clip_routing.py",
    )
    clip_module = importlib.util.module_from_spec(clip_spec)
    clip_spec.loader.exec_module(clip_module)
    for name, module in (
        ("torch", torch),
        ("torch.utils._python_dispatch", dispatch),
        ("flag_gems", gems),
        ("graphcast_compat", compat),
        ("graphcast_compat.training_clip_routing", clip_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(c550, "verify_profile_sources", lambda *args: {"gpu_work": False})
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", str(source))
    monkeypatch.setenv("GEMS_VENDOR", "nvidia" if fault == "vendor" else "metax")
    if fault == "package":
        gems.__file__ = str(tmp_path / "installed/__init__.py")
    if fault:
        with pytest.raises(ValueError):
            c550.c550_clip_adapter()
        assert torch.nn.utils.clip_grad_norm_ is original
    else:
        adapter = c550.c550_clip_adapter()
        with adapter:
            assert torch.nn.utils.clip_grad_norm_ is not original
            assert torch.nn.utils.clip_grad_norm_() == 7
        assert torch.nn.utils.clip_grad_norm_ is original
        assert len(adapter.metadata()["operator_imports"]) == 4
        assert adapter.metadata()["actual_coverage"] == "unverified"


@pytest.mark.parametrize(
    "entry",
    [
        "src/graphcast_compat/training_adapters.py",
        "scripts/validation/run_training_with_native_io.py",
    ],
)
def test_worker_rejects_unapproved_target_before_loading_model(entry, tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-IS",
            str(ROOT / entry),
            "--layernorm-report",
            str(tmp_path / "ln.json"),
            str(tmp_path / "other.py"),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=15,
    )
    assert result.returncode == 2
    assert "only the canonical trainer or its call observer" in result.stderr
    assert not (tmp_path / "ln.json").exists()


def test_validation_entry_forwards_copy_then_layernorm_and_engine_args(tmp_path, monkeypatch):
    """Use both real worker entry paths, stopping at the trainer boundary."""
    events = []

    class Adapter:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            events.append(("enter", self.name))
            return self

        def __exit__(self, *exc):
            events.append(("exit", self.name))

        def metadata(self):
            return {"name": self.name}

    for module_name, factory, label in [
        ("training_copy_routing", "from_environment", "copy"),
        ("training_layernorm_routing", "ModelLayerNormRouting", "layernorm"),
    ]:
        name = f"graphcast_compat.{module_name}"
        module = types.ModuleType(name)
        setattr(module, factory, lambda label=label: Adapter(label))
        monkeypatch.setitem(sys.modules, name, module)

    actual_run_path = runpy.run_path
    engine = str(ROOT / "scripts/training/run_official_epoch_training.py")

    def run_path(path, *, run_name):
        if path == engine:
            events.append(("trainer", tuple(sys.argv)))
            return {}
        return actual_run_path(path, run_name=run_name)

    monkeypatch.setattr(runpy, "run_path", run_path)
    for worker in [
        ROOT / "src/graphcast_compat/training_adapters.py",
        ROOT / "scripts/validation/run_training_with_native_io.py",
    ]:
        events.clear()
        copy = tmp_path / worker.stem / "copy.json"
        ln = copy.with_name("ln.json")
        argv = [
            str(worker),
            "--layernorm-report",
            str(ln),
            "--copy-report",
            str(copy),
            engine,
            "--seed",
            "27",
        ]
        monkeypatch.setattr(sys, "argv", argv)
        actual_run_path(str(worker), run_name="__main__")
        assert sys.argv is argv
        assert events == [
            ("enter", "copy"),
            ("enter", "layernorm"),
            ("trainer", (engine, "--seed", "27")),
            ("exit", "layernorm"),
            ("exit", "copy"),
        ]
        for path, label in ((copy, "copy"), (ln, "layernorm")):
            assert json.loads(path.read_text()) == {
                "name": label,
                "exit_method": "return",
                "exit_code": 0,
            }


def test_hard_exit_flushes_adapter_report_and_preserves_status(tmp_path):
    engine = tmp_path / "engine.py"
    engine.write_text("import os\nos._exit(7)\n")
    report = tmp_path / "routing.json"
    worker = ROOT / "src/graphcast_compat/training_adapters.py"
    probe = """
from contextlib import nullcontext
from pathlib import Path
import runpy
import sys

class Adapter(nullcontext):
    def metadata(self):
        return {"adapter": "probe"}

run = runpy.run_path(sys.argv[1])["run_with_adapters"]
run(Path(sys.argv[2]), [], [(Path(sys.argv[3]), Adapter())])
"""
    result = subprocess.run(
        [sys.executable, "-IS", "-c", probe, str(worker), str(engine), str(report)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 7, result.stderr
    assert json.loads(report.read_text()) == {
        "adapter": "probe",
        "exit_method": "os._exit",
        "exit_code": 7,
    }
