"""Verify adapter reports survive the canonical MUSA hard-exit policy."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "scripts/validation/run_training_with_native_io.py"
TRAINER = ROOT / "scripts/training/run_official_epoch_training.py"


class FakeAdapter:
    def __init__(self):
        self.active = False
        self.enters = self.exits = self.snapshots = 0

    def __enter__(self):
        self.active = True
        self.enters += 1
        return self

    def __exit__(self, *exc):
        self.active = False
        self.exits += 1

    def metadata(self):
        self.snapshots += 1
        return dict(route="test_adapter", active_at_snapshot=self.active, calls=3)


def load_wrapper():
    spec = importlib.util.spec_from_file_location("training_adapter_wrapper", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure(monkeypatch, tmp_path):
    from graphcast_compat import training_layernorm_routing

    wrapper = load_wrapper()
    adapter = FakeAdapter()
    monkeypatch.setattr(training_layernorm_routing, "ModelLayerNormRouting", lambda: adapter)
    report = tmp_path / "nested/report.json"
    monkeypatch.setattr(sys, "argv", [str(ENTRY), "--layernorm-report", str(report),
                                     str(TRAINER), "--max-updates", "3"])
    return wrapper, adapter, report


@pytest.mark.parametrize("status", [0, 7])
def test_hard_exit_flushes_before_original_exit_and_writes_once(monkeypatch, tmp_path, status):
    wrapper, adapter, report = configure(monkeypatch, tmp_path)
    original_argv = sys.argv
    exits = []

    def original_exit(code):
        assert adapter.active
        payload = json.loads(report.read_text())
        assert payload["exit_method"] == "os._exit"
        assert payload["exit_code"] == status
        assert payload["active_at_snapshot"] is True
        exits.append(code)

    monkeypatch.setattr(os, "_exit", original_exit)

    def run(path, run_name):
        assert Path(path) == TRAINER and run_name == "__main__"
        assert os._exit is not original_exit
        assert sys.argv[-2:] == ["--max-updates", "3"]
        # The fake exit returns so this test can inspect cleanup. The real
        # MUSA exit never returns and must not unwind static destructors.
        os._exit(status)

    monkeypatch.setattr(wrapper.runpy, "run_path", run)
    wrapper.main()
    assert exits == [status]
    assert adapter.snapshots == 1
    assert adapter.enters == adapter.exits == 1
    assert os._exit is original_exit and sys.argv is original_argv
    assert json.loads(report.read_text())["exit_method"] == "os._exit"


@pytest.mark.parametrize("exception", [None, RuntimeError("training failed"), SystemExit(0)])
def test_normal_and_exception_paths_restore_exit_and_report_once(monkeypatch, tmp_path, exception):
    wrapper, adapter, report = configure(monkeypatch, tmp_path)
    original_argv, original_exit = sys.argv, os._exit

    def run(*args, **kwargs):
        if exception is not None:
            raise exception

    monkeypatch.setattr(wrapper.runpy, "run_path", run)
    if exception is None:
        wrapper.main()
        method = "return"
    else:
        with pytest.raises(type(exception)) as failure:
            wrapper.main()
        assert failure.value is exception
        method = "sys.exit" if isinstance(exception, SystemExit) else "exception"
    assert os._exit is original_exit and sys.argv is original_argv
    assert adapter.snapshots == 1 and adapter.exits == 1
    payload = json.loads(report.read_text())
    assert payload["exit_method"] == method
    assert payload["active_at_snapshot"] is False


def test_existing_report_is_rejected_without_training_or_overwrite(monkeypatch, tmp_path):
    wrapper, adapter, report = configure(monkeypatch, tmp_path)
    report.parent.mkdir()
    report.write_text("existing evidence")
    monkeypatch.setattr(wrapper.runpy, "run_path", lambda *a, **k: pytest.fail("must not train"))
    with pytest.raises(SystemExit) as failure:
        wrapper.main()
    assert failure.value.code == 2
    assert report.read_text() == "existing evidence"
    assert adapter.enters == adapter.snapshots == 0


def test_duplicate_report_paths_are_rejected_before_training(monkeypatch, tmp_path):
    wrapper, adapter, report = configure(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", [str(ENTRY), "--layernorm-report", str(report),
                                     "--copy-report", str(report), str(TRAINER)])
    monkeypatch.setattr(wrapper.runpy, "run_path", lambda *a, **k: pytest.fail("must not train"))
    with pytest.raises(SystemExit) as failure:
        wrapper.main()
    assert failure.value.code == 2
    assert adapter.enters == 0 and not report.exists()


@pytest.mark.parametrize("arguments", [[str(TRAINER)],
                                     ["--layernorm-report", "report.json", "/tmp/other.py"]])
def test_missing_report_and_invalid_entry_still_fail(monkeypatch, arguments):
    wrapper = load_wrapper()
    original_exit = os._exit
    monkeypatch.setattr(sys, "argv", [str(ENTRY), *arguments])
    with pytest.raises(SystemExit) as failure:
        wrapper.main()
    assert failure.value.code == 2
    assert os._exit is original_exit


def test_hard_exit_report_failure_preserves_bypass_with_failure_status(monkeypatch, tmp_path):
    wrapper, adapter, report = configure(monkeypatch, tmp_path)
    exits = []
    monkeypatch.setattr(os, "_exit", lambda code: exits.append(code))

    def metadata():
        adapter.snapshots += 1
        raise RuntimeError("cannot snapshot")

    monkeypatch.setattr(adapter, "metadata", metadata)
    monkeypatch.setattr(wrapper.runpy, "run_path", lambda *a, **k: os._exit(0))
    wrapper.main()
    assert exits == [1]
    assert adapter.snapshots == 1
    assert not report.exists()


def test_copy_and_layernorm_reports_are_both_flushed_before_hard_exit(monkeypatch, tmp_path):
    from graphcast_compat import training_copy_routing

    wrapper, layernorm, layernorm_report = configure(monkeypatch, tmp_path)
    copy = FakeAdapter()
    copy_report = tmp_path / "copy.json"
    monkeypatch.setattr(training_copy_routing, "from_environment", lambda: copy)
    monkeypatch.setattr(sys, "argv", [str(ENTRY), "--layernorm-report", str(layernorm_report),
                                     "--copy-report", str(copy_report), str(TRAINER)])

    def original_exit(code):
        assert code == 0
        for report in (copy_report, layernorm_report):
            assert json.loads(report.read_text())["exit_method"] == "os._exit"

    monkeypatch.setattr(os, "_exit", original_exit)
    monkeypatch.setattr(wrapper.runpy, "run_path", lambda *a, **k: os._exit(0))
    wrapper.main()
    assert copy.snapshots == layernorm.snapshots == 1


def test_release_observer_is_an_exact_allowed_wrapper_entry(monkeypatch, tmp_path):
    wrapper, adapter, report = configure(monkeypatch, tmp_path)
    observer = ROOT / "scripts/validation/trace_training_release.py"
    monkeypatch.setattr(sys, "argv", [str(ENTRY), "--layernorm-report", str(report),
                                     str(observer), "--trace-dir", "calls", "--", "--max-updates", "3"])
    paths = []
    monkeypatch.setattr(wrapper.runpy, "run_path", lambda path, **kwargs: paths.append(path))
    wrapper.main()
    assert paths == [str(observer)]
    assert adapter.snapshots == 1
