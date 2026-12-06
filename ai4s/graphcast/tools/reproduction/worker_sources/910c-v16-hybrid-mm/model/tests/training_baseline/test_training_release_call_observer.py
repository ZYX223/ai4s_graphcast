"""Release export aliases extend logging, never dispatch or Native execution."""
import functools
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/validation/trace_training_release.py"


def load():
    spec = importlib.util.spec_from_file_location("training_release_observer", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def function(path, module_name):
    path.parent.mkdir(parents=True, exist_ok=True)
    source = "import logging\ndef mm(input):\n    logging.getLogger(__name__).debug('GEMS MM')\n    return input\n"
    path.write_text(source)
    namespace = dict(__name__=module_name)
    exec(compile(source, str(path), "exec"), namespace)
    return namespace["mm"]


@pytest.fixture
def observer_case(tmp_path, monkeypatch):
    module = load()
    package = tmp_path / "official/src/flag_gems"
    package.mkdir(parents=True)
    gems = SimpleNamespace(mm=function(package / "runtime/backend/ops/mm.py", "_architecture.ops.mm"))
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", "flaggems")
    monkeypatch.setenv("GRAPHCAST_BACKEND", "nvidia")
    monkeypatch.setenv("GEMS_VENDOR", "generic")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "mm")
    monkeypatch.setattr(module, "selected_module", lambda: (gems, package))
    return module, gems, package


def test_export_logger_alias_is_observed_and_restored_without_dispatch_changes(observer_case, tmp_path):
    module, gems, _ = observer_case
    logger = logging.getLogger("_architecture")
    before = logger.level, logger.propagate, list(logger.handlers)
    logger.setLevel(logging.WARNING)
    logger.propagate = True
    original_hooks = torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step
    original_function = gems.mm
    try:
        with module.ReleaseCallObserver(tmp_path / "calls") as observer:
            assert logger.level == logging.DEBUG and logger.propagate is False
            assert logger.handlers.count(observer) == 1
            input = torch.tensor(1.0)
            assert gems.mm(input) is input
            assert gems.mm is original_function
            assert sum(observer.counts.values()) == 1
            assert next(iter(observer.counts))[0] == "_architecture.ops.mm"
        assert logger.level == logging.WARNING and logger.propagate is True
        assert observer not in logger.handlers
        assert original_hooks == (torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step)
    finally:
        logger.setLevel(before[0])
        logger.propagate = before[1]
        logger.handlers[:] = before[2]


def test_existing_root_is_not_added_twice(observer_case, tmp_path):
    module, gems, package = observer_case
    gems.mm = function(package / "ops/mm.py", "flag_gems.ops.mm")
    with module.ReleaseCallObserver(tmp_path / "calls") as observer:
        logger = logging.getLogger("flag_gems")
        assert logger.handlers.count(observer) == 1
        assert [entry[0].name for entry in observer.logger_states].count("flag_gems") == 1
        gems.mm(torch.tensor(1.0))
        assert sum(observer.counts.values()) == 1


def test_actual_hopper_export_logger_root_is_discovered(observer_case, tmp_path):
    module, gems, package = observer_case
    gems.mm = function(package / "runtime/backend/_nvidia/hopper/ops/mm.py", "hopper.ops.mm")
    logger = logging.getLogger("hopper")
    snapshot = logger.level, logger.propagate, list(logger.handlers)
    with module.ReleaseCallObserver(tmp_path / "calls") as observer:
        assert [entry[0].name for entry in observer.logger_states].count("hopper") == 1
        gems.mm(torch.tensor(1.0))
        assert sum(observer.counts.values()) == 1
        assert next(iter(observer.counts))[0] == "hopper.ops.mm"
    assert snapshot == (logger.level, logger.propagate, list(logger.handlers))


def test_alias_logger_and_training_hooks_restore_after_training_error(observer_case, tmp_path):
    module, gems, _ = observer_case
    logger = logging.getLogger("_architecture")
    snapshot = logger.level, logger.propagate, list(logger.handlers)
    hooks = torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step
    with pytest.raises(RuntimeError, match="training failure"):
        with module.ReleaseCallObserver(tmp_path / "calls"):
            gems.mm(torch.tensor(1.0))
            raise RuntimeError("training failure")
    assert snapshot == (logger.level, logger.propagate, list(logger.handlers))
    assert hooks == (torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step)


def test_decorated_export_is_unwrapped_for_logger_discovery(observer_case, tmp_path):
    module, gems, _ = observer_case
    original = gems.mm

    @functools.wraps(original)
    def wrapped(*args):
        return original(*args)

    wrapped.__module__ = "unrelated_decorator"
    gems.mm = wrapped
    with module.ReleaseCallObserver(tmp_path / "calls") as observer:
        assert "_architecture" in {entry[0].name for entry in observer.logger_states}
        assert "unrelated_decorator" not in {entry[0].name for entry in observer.logger_states}
        gems.mm(torch.tensor(1.0))
        assert sum(observer.counts.values()) == 1


@pytest.mark.parametrize("mode", ["off", "native", ""])
def test_native_path_refuses_observer_before_imports_or_global_hooks(observer_case, tmp_path, monkeypatch, mode):
    module, _, _ = observer_case
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", mode)
    monkeypatch.setattr(module, "selected_module", lambda: pytest.fail("must not import FlagGems"))
    original = torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step
    with pytest.raises(RuntimeError, match="Native"):
        with module.ReleaseCallObserver(tmp_path / "calls"):
            pass
    assert original == (torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step)
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize("kind", ["outside", "missing_export", "import_error", "empty_config", "null_function_source"])
def test_bad_selected_export_restores_all_observer_hooks(observer_case, tmp_path, monkeypatch, kind):
    module, gems, _ = observer_case
    if kind == "outside":
        gems.mm = function(tmp_path / "outside/mm.py", "_outside.ops.mm")
    elif kind == "missing_export":
        del gems.mm
    elif kind == "empty_config":
        monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "")
        config = tmp_path / "empty-training.yaml"
        config.write_text("version: 2\nops: []\n")
        monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", str(config))
    elif kind == "null_function_source":
        original = module.inspect.getsourcefile
        monkeypatch.setattr(module.inspect, "getsourcefile", lambda obj: None if obj is gems.mm else original(obj))
    else:
        def fail():
            raise RuntimeError("selected import failed")
        monkeypatch.setattr(module, "selected_module", fail)
    original = torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step
    loggers = [logging.getLogger(name) for name in ("flag_gems", "_generic", "_outside")]
    snapshots = [(logger.level, logger.propagate, list(logger.handlers)) for logger in loggers]
    with pytest.raises((RuntimeError, ValueError)):
        with module.ReleaseCallObserver(tmp_path / "calls"):
            pass
    assert original == (torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step)
    assert snapshots == [(logger.level, logger.propagate, list(logger.handlers)) for logger in loggers]


def test_main_reuses_frozen_entry_scoped_class_and_restores_on_error(monkeypatch):
    module = load()
    original = module.frozen.CallObserver

    def main(argv):
        assert module.frozen.CallObserver is module.ReleaseCallObserver
        assert argv == ["--trace-dir", "calls"]
        raise RuntimeError("test entry exit")

    monkeypatch.setattr(module.frozen, "main", main)
    with pytest.raises(RuntimeError, match="test entry"):
        module.main(["--trace-dir", "calls"])
    assert module.frozen.CallObserver is original


def test_operator_selection_uses_explicit_value_or_training_profile(monkeypatch, tmp_path):
    module = load()
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", "flaggems")
    monkeypatch.setenv("GRAPHCAST_BACKEND", "nvidia")
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_OPS", raising=False)
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_CONFIG", raising=False)
    assert "mm" in module.selected_ops()
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "mm, addmm,mm")
    assert module.selected_ops() == ("mm", "addmm")
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_OPS")
    profile = tmp_path / "configs/flaggems/graphcast_training_full.yaml"
    profile.parent.mkdir(parents=True)
    profile.write_text("version: 2\nops: [test_export]\n")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", str(profile))
    assert module.selected_ops() == ("test_export",)


def test_real_public_launch_environment_resolves_empty_ops_through_training_yaml(monkeypatch, tmp_path):
    module = load()
    entry = module.load_script("real_public_training_entry", ROOT / "scripts/validation/run_flaggems_training.py")
    args = entry.parser().parse_args(["--platform", "h100", "--backend", "flaggems",
        "--gpu", "0", "--corpus", "/data/corpus.json", "--stats", "/data/stats",
        "--weights", "/data/weights.pt", "--flaggems-source", "/runtime/official-v540",
        "--output-dir", str(tmp_path / "run"), "--observe"])
    plan, env = entry.build_plan(args, {})
    assert env["GRAPHCAST_FLAGGEMS_OPS"] == ""
    assert env["GRAPHCAST_BACKEND"] == "nvidia"
    assert env["GRAPHCAST_FLAGGEMS_CONFIG"] == str(ROOT / "configs/flaggems/graphcast_training_full.yaml")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert any(value.endswith("trace_training_release.py") for value in plan["command"])
    ops = module.selected_ops()
    assert len(ops) == 36
    assert {"mm", "addmm", "layer_norm_backward"} <= set(ops)


@pytest.mark.parametrize("config_env", [None, "", "   "])
def test_no_config_never_falls_back_to_inference_seven_ops(monkeypatch, config_env):
    module = load()
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", "flaggems")
    monkeypatch.setenv("GRAPHCAST_BACKEND", "nvidia")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "")
    if config_env is None:
        monkeypatch.delenv("GRAPHCAST_FLAGGEMS_CONFIG", raising=False)
    else:
        monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", config_env)
    assert len(module.selected_ops()) == 36
    assert module.os.environ["GRAPHCAST_FLAGGEMS_CONFIG"] == str(ROOT / "configs/flaggems/graphcast_training_full.yaml")


@pytest.mark.parametrize("ops_env", [None, "", "  ", " , , "])
def test_empty_ops_uses_configured_yaml_and_canonical_platform_exclusions(monkeypatch, tmp_path, ops_env):
    module = load()
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", "flaggems")
    monkeypatch.setenv("GRAPHCAST_BACKEND", "nvidia")
    if ops_env is None:
        monkeypatch.delenv("GRAPHCAST_FLAGGEMS_OPS", raising=False)
    else:
        monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", ops_env)
    config = tmp_path / "configured-other-location.yaml"
    config.write_text("version: 2\nops: [mm, addmm]\nexclude_ops_by_backend:\n  nvidia: [addmm]\n")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", str(config))
    assert module.selected_ops() == ("mm",)
    monkeypatch.setenv("GRAPHCAST_BACKEND", "mthreads")
    assert module.selected_ops() == ("mm", "addmm")
    monkeypatch.setenv("GRAPHCAST_BACKEND", "cuda")  # canonical alias, not an observer alias table
    assert module.selected_ops() == ("mm",)


@pytest.mark.parametrize("kind", ["empty_config", "excluded_all", "missing_config"])
def test_truly_invalid_training_profiles_are_rejected(monkeypatch, tmp_path, kind):
    module = load()
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", "flaggems")
    monkeypatch.setenv("GRAPHCAST_BACKEND", "nvidia")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "")
    config = tmp_path / "invalid.yaml"
    if kind != "missing_config":
        config.write_text("version: 2\nops: []\n" if kind == "empty_config" else
            "version: 2\nops: [mm]\nexclude_ops_by_backend:\n  nvidia: [mm]\n")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_CONFIG", str(config))
    with pytest.raises((RuntimeError, ValueError)):
        module.selected_ops()


@pytest.mark.parametrize("name", [None, "", "auto", "unknown_platform"])
def test_unknown_or_unresolved_backend_is_not_guessed(monkeypatch, name):
    module = load()
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", "flaggems")
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "mm")
    if name is None:
        monkeypatch.delenv("GRAPHCAST_BACKEND", raising=False)
    else:
        monkeypatch.setenv("GRAPHCAST_BACKEND", name)
    with pytest.raises((RuntimeError, ValueError)):
        module.selected_ops()


def test_early_import_uses_pinned_source_and_canonical_explicit_finder(monkeypatch, tmp_path):
    from graphcast_compat import backend

    module = load()
    root = tmp_path / "official"
    root.mkdir()
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", str(root))
    events = []
    monkeypatch.setattr(module, "load_script", lambda *args: SimpleNamespace(
        verify_runtime=lambda source: events.append(("pin", source))))
    monkeypatch.setattr(backend, "_activate_flaggems_source_root", lambda: (
        events.append(("finder", root / "src")) or root / "src"))
    gems = SimpleNamespace(__file__=str(root / "src/flag_gems/__init__.py"), __version__="5.4.0")
    monkeypatch.setattr(module.importlib, "import_module", lambda name: (
        events.append(("import", name)) or gems))
    assert module.selected_module() == (gems, root / "src/flag_gems")
    assert events == [("pin", root), ("finder", root / "src"), ("import", "flag_gems")]


@pytest.mark.parametrize("kind", ["missing_root", "wrong_finder", "wrong_origin", "wrong_version", "pin_failure", "null_origin", "empty_origin"])
def test_early_import_refuses_unpinned_or_wrong_release(monkeypatch, tmp_path, kind):
    from graphcast_compat import backend

    module = load()
    root = tmp_path / "official"
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", str(root))
    if kind == "missing_root":
        monkeypatch.delenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT")
    def verify(source):
        if kind == "pin_failure":
            raise ValueError("unmodified official source required")
    monkeypatch.setattr(module, "load_script", lambda *args: SimpleNamespace(verify_runtime=verify))
    monkeypatch.setattr(backend, "_activate_flaggems_source_root", lambda: (
        tmp_path / "wrong" if kind == "wrong_finder" else root / "src"))
    gems = SimpleNamespace(__file__=str((tmp_path / "outside" if kind == "wrong_origin"
        else root / "src/flag_gems") / "__init__.py"),
        __version__="5.3.5" if kind == "wrong_version" else "5.4.0")
    if kind == "null_origin":
        gems.__file__ = None
    elif kind == "empty_origin":
        gems.__file__ = ""
    monkeypatch.setattr(module.importlib, "import_module", lambda name: gems)
    with pytest.raises((RuntimeError, ValueError)):
        module.selected_module()


@pytest.mark.parametrize("kind", ["import_error", "null_origin", "wrong_origin"])
def test_real_early_import_failure_restores_observer_hooks(observer_case, tmp_path, monkeypatch, kind):
    from graphcast_compat import backend

    module, gems, package = observer_case
    # Unlike the alias fixture, exercise selected_module itself through enter.
    real = load()
    root = package.parents[1]
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_SOURCE_ROOT", str(root))
    monkeypatch.setattr(real, "load_script", lambda *args: SimpleNamespace(verify_runtime=lambda source: None))
    monkeypatch.setattr(backend, "_activate_flaggems_source_root", lambda: root / "src")
    def imported(name):
        if kind == "import_error":
            raise ImportError("fake selected release import failed")
        return SimpleNamespace(__version__="5.4.0", __file__=None if kind == "null_origin"
                               else str(tmp_path / "wrong/flag_gems/__init__.py"))
    monkeypatch.setattr(real.importlib, "import_module", imported)
    original = torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step
    loggers = [logging.getLogger(name) for name in ("flag_gems", "_generic", "hopper")]
    snapshots = [(logger.level, logger.propagate, list(logger.handlers)) for logger in loggers]
    with pytest.raises((RuntimeError, ImportError)):
        with real.ReleaseCallObserver(tmp_path / "calls"):
            pass
    assert original == (torch.nn.Module._call_impl, torch.autograd.backward, torch.optim.AdamW.step)
    assert snapshots == [(logger.level, logger.propagate, list(logger.handlers)) for logger in loggers]
