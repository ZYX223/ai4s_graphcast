"""CPU contracts against the frozen accepted commands, not a second recipe."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "scripts/training/run_training.py"
HISTORY = ROOT / "tools/c550_reproduction"


def preview(*args, dry=True, env=None):
    return subprocess.run(
        [sys.executable, str(ENTRY), "--training-profile", "c550-c03e",
         *(["--dry-run"] if dry else []), *args],
        capture_output=True, text=True, env=env, timeout=20,
    )


def flags(argv):
    result = {}
    i = 0
    while i < len(argv):
        key = argv[i]
        assert key.startswith("--"), key
        value = True
        if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            i += 1
            value = argv[i]
        result[key] = value
        i += 1
    return result


def test_profile_reproduces_accepted_engine_arguments_and_operator_policy():
    result = preview("--pretrained-checkpoint", "/initial.pt", "--corpus", "/train.json",
                     "--stats", "/stats", "--flaggems-source-root", "/gems", "--output-dir", "/new-run")
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    template = json.loads((HISTORY / "templates/full38/candidate-template.json").read_text())
    command = template["command"]
    old = flags(command[command.index("--config"):])
    new = flags(row["engine_argv"])
    path_keys = {"--config", "--stats-dir", "--corpus-manifest", "--run-dir", "--save-checkpoint", "--init-checkpoint"}
    for key, value in old.items():
        if key in path_keys or key.startswith("--profile-"):
            continue
        # The frozen full38 launcher changes its three-step template to 38.
        assert new[key] == ("38" if key == "--stop-after-global-step" else value), key
    assert row["environment"]["GRAPHCAST_FLAGGEMS_OPS"] == template["environment"]["GRAPHCAST_FLAGGEMS_OPS"]
    assert row["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == "/gems"
    assert row["environment"]["FLAGGEMS_CACHE_DIR"] == "/new-run/cache/flaggems"
    assert row["environment"]["GEMS_VENDOR"] == "metax"
    assert row["environment"]["OMP_NUM_THREADS"] == "8"
    assert row["rank_device_groups"] == [[0]]
    assert row["stop_at_update"] == 38
    assert row["training_mfu"] is None
    assert row["forward_backward_coverage"] == "unverified"
    worker = str(ROOT / "src/graphcast_compat/training_adapters.py")
    assert worker in row["launch_command"]
    assert not any("/scripts/validation/" in token for token in row["launch_command"])
    assert row["training_profile"]["adapters"] == ["clip", "layernorm"]
    assert "--layernorm-report" in row["launch_command"]
    assert "--clip-report" in row["launch_command"]


@pytest.mark.parametrize("override", [
    ["--platform", "h100"], ["--backend", "native"], ["--mp", "2"],
    ["--global-batch-size", "16"], ["--micro-batch-size", "2"],
    ["--seed", "0"], ["--tensor-core", "disabled"], ["--edge-chunk-size", "8192"],
    ["--flaggems-ops", "mm"], ["--flaggems-config", "/other.yaml"],
    ["--flaggems-variant", "official"], ["--curriculum-updates", "11"],
])
def test_profile_rejects_silent_recipe_or_operator_changes(override):
    result = preview(*override)
    assert result.returncode != 0
    assert "c550-c03e" in result.stderr
    assert "conflict" in result.stderr.lower()


def test_prefix_stop_does_not_replace_course_or_claim_short8():
    result = preview("--max-updates", "3")
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    assert row["stop_at_update"] == 3
    assert row["schedule"]["phases"][-1]["updates"] == 22
    assert row["training_mfu"] is None


def test_profile_preview_never_suggests_random_initialization():
    result = preview()
    assert result.returncode == 0, result.stderr
    values = flags(json.loads(result.stdout)["engine_argv"])
    assert values["--init-mode"] == "checkpoint"
    assert values["--init-checkpoint"] == "<initial-checkpoint>"


def test_explicit_profile_overrides_ambient_platform_but_not_explicit_cli():
    env = dict(os.environ, GRAPHCAST_PLATFORM="h100", GRAPHCAST_FLAGGEMS_OPS="silu",
               GEMS_VENDOR="nvidia", FLAGGEMS_CACHE_DIR="/shared")
    result = preview(env=env)
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    assert row["environment"]["GRAPHCAST_PLATFORM"] == "metax"
    assert row["environment"]["GEMS_VENDOR"] == "metax"
    assert row["environment"]["FLAGGEMS_CACHE_DIR"] != "/shared"


def test_real_profile_without_source_fails_before_importing_torch():
    result = preview(dry=False)
    assert result.returncode != 0
    assert "flaggems-source-root" in result.stderr
    assert "No module named" not in result.stderr


def test_core_and_scoped_clip_math_remain_byte_identical(monkeypatch):
    monkeypatch.syspath_prepend(str(ENTRY.parent))
    from training_profile import ENGINE_PATH, public_engine_sources, verify_tree

    ref = json.loads((HISTORY / "locks/reference.json").read_text())
    protected = {**ref["frozen_source_sha256"], **ref["integration_source_sha256"]}
    io_locks = json.loads((ROOT / "configs/flaggems/training/c550_c03e.json").read_text())["resume_io_sha256"]
    assert set(io_locks) == {"scripts/training/official_epoch_training_file_validation.py",
                             "scripts/training/c550_resume.py"}
    for name, sha in io_locks.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
    verify_tree(ROOT, public_engine_sources(protected.pop(ENGINE_PATH)), reject_unlisted=False)
    for name, sha in protected.items():
        if name.startswith("src/") or name == "scripts/training/training_support.py":
            path = ROOT / name
            if name in {"src/graphcast_compat/" + f for f in
                        ("backend.py", "autoregressive_inference.py", "operator_profile.py")}:
                path = ROOT / "src/c550_c03e" / path.name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
    assert (ROOT / "src/graphcast_compat/training_clip_routing.py").read_bytes() == (
        HISTORY / "harness/full38/coverage_extension.py").read_bytes()


@pytest.mark.parametrize("scenario", ["pinned", "shared", "preloaded", "tampered"])
def test_c550_worker_imports_in_a_fresh_process(scenario, tmp_path):
    # Use a miniature package so even the negative cases run without Torch.
    shared = tmp_path / "src/graphcast_compat"
    pinned = tmp_path / "src/c550_c03e"
    shared.mkdir(parents=True)
    pinned.mkdir()
    (shared / "__init__.py").write_text("from .backend import origin\n")
    names = ("backend", "autoregressive_inference", "operator_profile")
    hashes = {}
    for name in names:
        (shared / (name + ".py")).write_text("origin = 'shared'\n")
        path = pinned / (name + ".py")
        path.write_text("origin = 'c03e'\n")
        hashes[f"src/graphcast_compat/{name}.py"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if scenario == "tampered":
        (pinned / "operator_profile.py").write_text("raise AssertionError('unverified source executed')\n")
    probe = """
import importlib, json, sys
from pathlib import Path
root, helper, scenario, hashes = sys.argv[1:]
root = Path(root)
sys.path[:0] = [helper, str(root / 'src')]
from c550_model_sources import bind_model_imports, pinned_modules
records = pinned_modules(json.loads(hashes))
if scenario == 'preloaded':
    import graphcast_compat
if scenario != 'shared':
    before = sys.meta_path.copy()
    try:
        bind_model_imports(root, records)
    finally:
        assert sys.meta_path == before
import graphcast_compat
expected = 'c03e' if scenario == 'pinned' else 'shared'
assert graphcast_compat.origin == expected
for name in records:
    module = importlib.import_module(name)
    assert module.origin == expected
    assert Path(module.__file__).parent.name == ('c550_c03e' if scenario == 'pinned' else 'graphcast_compat')
"""
    result = subprocess.run(
        [sys.executable, "-IS", "-c", probe, str(tmp_path), str(ROOT / "scripts/training"), scenario,
         json.dumps(hashes)], capture_output=True, text=True, timeout=10,
    )
    if scenario in ("pinned", "shared"):
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert ("model source drift" if scenario == "tampered" else "requires a fresh worker") in result.stderr


def test_existing_short8_uses_same_operator_policy_and_execution_recipe():
    result = preview()
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    old = json.loads((HISTORY / "templates/short8/plan-template.json").read_text())
    assert row["environment"]["GRAPHCAST_FLAGGEMS_OPS"] == old["environment"]["GRAPHCAST_FLAGGEMS_OPS"]
    old_flags = flags(old["command"][old["command"].index("--config"):])
    for name, value in row["execution"].items():
        assert old_flags["--" + name.replace("_", "-")] == str(value), name


def test_short8_public_entry_matches_sparse_engine_command(tmp_path):
    output = tmp_path / "new experiment"
    result = preview("--mode", "short8", "--output-dir", str(output),
                     "--corpus", "/data/corpora/era5_2017-01-01_07_train.json",
                     "--stats", "/data/stats", "--pretrained-checkpoint", "/initial.pt")
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert not output.exists()
    assert plan["mode"] == "short8" and plan["formal_mfu_eligible"] is False
    assert plan["training_mfu"] is None and plan["forward_backward_coverage"] == "unverified"
    assert plan["sampling"]["rollout_budget"] == [1, 1, 1, 6, 6, 6, 12, 12, 12]
    assert plan["stop_at_update"] == 9
    old = (HISTORY / "templates/short8/plan-template.json").read_text()
    for tag, value in {"MODEL": ROOT, "TRAIN_DATA": "/data", "OUTPUT": output,
                       "INITIAL": "/initial.pt"}.items():
        old = old.replace("${" + tag + "}", str(value))
    expected = json.loads(old)
    original = flags(expected["command"][expected["command"].index("--config"):])
    # The old template spelled out inactive profiler defaults.
    assert flags(plan["engine_argv"]) == {k: v for k, v in original.items() if not k.startswith("--profile-")}
    assert plan["environment"]["GRAPHCAST_FLAGGEMS_OPS"] == expected["environment"]["GRAPHCAST_FLAGGEMS_OPS"]
    command = plan["launch_command"]
    assert command.index(str(ROOT / "scripts/training/short8.py")) < command.index(
        str(ROOT / "src/graphcast_compat/training_adapters.py"))


@pytest.mark.parametrize("extra", [
    ["--resume-checkpoint", "/cp36.pt"], ["--max-updates", "8"],
    ["--profile-hotspots"], ["--peak-tflops-per-device", "500", "--peak-tflops-source", "test"],
])
def test_short8_rejects_conflicting_measurements(extra):
    result = preview("--mode", "short8", *extra)
    assert result.returncode != 0 and "short8 requires" in result.stderr


def test_short8_requires_explicit_recipe(tmp_path):
    result = subprocess.run([sys.executable, str(ENTRY), "--mode", "short8", "--dry-run"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "short8 requires --recipe c550-c03e" in result.stderr


def test_short8_reserves_output_only_for_a_real_attempt(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ENTRY.parent))
    import run_training

    calls = []
    monkeypatch.setattr("c550.preflight_profile", lambda args: {"gpu_work": False})
    monkeypatch.setattr(subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    # main publishes its environment before calling the child. Isolate the test.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    output = tmp_path / "once"
    argv = ["--recipe", "c550-c03e", "--mode", "short8", "--output-dir", str(output),
            "--stats", "/stats", "--corpus", "/corpus", "--pretrained-checkpoint", "/weights"]
    assert run_training.main([*argv, "--check-profile"]) == 0 and not output.exists()
    assert run_training.main(argv) == 0
    saved = (output / "launch-plan.json").read_bytes()
    assert calls == [json.loads(saved)["launch_command"]]
    with pytest.raises(SystemExit):
        run_training.main(argv)
    assert len(calls) == 1 and (output / "launch-plan.json").read_bytes() == saved


@pytest.mark.parametrize("exit_stmt,expected", [
    ("raise SystemExit(0)", 0), ("os._exit(0)", 0), ("os._exit(42)", 42),
    ("raise SystemExit(17)", 17), ("pass", 0),
])
def test_short8_worker_preserves_exit_status(tmp_path, exit_stmt, expected):
    # A CPU stand-in exercises the actual worker's normal and hard-exit paths.
    adapter = tmp_path / "adapter.py"
    adapter.write_text("import os, sys\nassert sys.argv[1:] == ['--fixture']\n" + exit_stmt)
    script = """
import json, sys, types
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import short8
output = Path(sys.argv[2])
short8.ADAPTER = output / 'adapter.py'
def bind(plan):
    assert plan['model'] == str(short8.ROOT) and plan['output_dir'] == str(output)
    import hashlib
    engine = short8.ROOT / 'scripts/training/run_official_epoch_training.py'
    assert plan['runner_sha256'] == hashlib.sha256(engine.read_bytes()).hexdigest()
    assert plan['checkpoint_sha256']
def finalize():
    with (output / 'prediction.json').open('x') as f:
        json.dump({'test_only': True}, f)
sys.modules['sampling_runtime'] = types.SimpleNamespace(bind=bind, finalize=finalize)
short8.run_worker(output, [str(short8.ADAPTER), '--fixture'])
"""
    result = subprocess.run([sys.executable, "-c", script, str(ENTRY.parent), str(tmp_path)],
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == expected, result.stderr
    assert (tmp_path / "prediction.json").is_file() == (expected == 0)


@pytest.mark.parametrize("name", ["c550-c03e", "bw1101-mm-full-store"])
def test_named_recipe_uses_one_pinned_operator_list(name, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ENTRY.parent))
    from training_profile import load_profile, profile_defaults

    profile, runtime = load_profile(name)
    assert "operators" not in runtime
    config = ROOT / runtime["operator_config"]
    assert hashlib.sha256(config.read_bytes()).hexdigest() == runtime["operator_config_sha256"]
    changed = tmp_path / "changed.yaml"
    changed.write_bytes(config.read_bytes().replace(b"  - mm\n", b""))
    with pytest.raises(ValueError, match="operator config.*SHA256"):
        profile_defaults(profile, dict(runtime, operator_config=str(changed)))


def test_source_check_reads_bytes_and_rejects_unlisted_importable_code(tmp_path):
    spec = importlib.util.spec_from_file_location("profile_checks", ROOT / "scripts/training/training_profile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "src/flag_gems/__init__.py"
    path.parent.mkdir(parents=True)
    path.write_text("VALUE = 1\n")
    records = {"src/flag_gems/__init__.py": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert module.verify_tree(tmp_path, records) == 1
    path.write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="drift"):
        module.verify_tree(tmp_path, records)
    path.write_text("VALUE = 1\n")
    (path.parent / "extra.py").write_text("raise RuntimeError()")
    with pytest.raises(ValueError, match="unlisted"):
        module.verify_tree(tmp_path, records)


def test_profile_check_is_cpu_only_and_rejects_bad_source_before_assets(tmp_path):
    result = preview("--check-profile", "--flaggems-source-root", str(tmp_path), dry=False)
    assert result.returncode != 0
    assert "FlagGems" in result.stderr
    assert "No module named" not in result.stderr


@pytest.mark.parametrize("script", ["scripts/train.sh", "scripts/training/train_pipeline.sh", "scripts/training/train_official.sh"])
def test_existing_shell_entries_select_the_same_named_profile(script):
    result = subprocess.run(["bash", str(ROOT / script), "--training-profile", "c550-c03e", "--dry-run"],
        capture_output=True, text=True, env=dict(os.environ, PYTHON_BIN=sys.executable), timeout=20)
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    assert row["global_batch_size"] == 2
    assert row["training_profile"]["name"] == "c550-c03e"
    assert row["environment"]["GRAPHCAST_FLAGGEMS_OPS"].startswith("addmm,cat,native_layer_norm,")


def test_resume_preview_uses_checkpoint_mode_and_accepts_relocated_model_config(tmp_path):
    config = tmp_path / "moved.yaml"
    config.write_bytes((ROOT / "configs/inference/google_graphcast_operational_25km.yaml").read_bytes())
    result = preview("--resume-checkpoint", "/cp36.pt", "--config", str(config))
    assert result.returncode == 0, result.stderr
    argv = flags(json.loads(result.stdout)["engine_argv"])
    assert argv["--init-mode"] == "checkpoint"
    assert argv["--config"] == str(config) and argv["--resume-training-checkpoint"] == "/cp36.pt"
    assert "--init-checkpoint" not in argv and "--allow-pretrained-era5-init" not in argv


def test_resume_does_not_accept_model_only_initialization_at_the_same_time():
    result = preview("--resume-checkpoint", "/cp36.pt", "--pretrained-checkpoint", "/weights.pt")
    assert result.returncode != 0 and "not allowed with argument --resume-checkpoint" in result.stderr
