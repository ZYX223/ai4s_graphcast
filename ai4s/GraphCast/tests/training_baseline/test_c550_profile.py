"""CPU contracts against the frozen accepted commands, not a second recipe."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "scripts/training/run_training.py"


def preview(*args, dry=True, env=None):
    return subprocess.run(
        [
            sys.executable,
            str(ENTRY),
            "--training-profile",
            "c550-c03e",
            *(["--dry-run"] if dry else []),
            *args,
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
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
    result = preview(
        "--pretrained-checkpoint",
        "/initial.pt",
        "--corpus",
        "/train.json",
        "--stats",
        "/stats",
        "--flaggems-source-root",
        "/gems",
        "--output-dir",
        "/new-run",
    )
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    new = flags(row["engine_argv"])
    assert new["--global-batch-size"] == "2" and new["--global-micro-batch-size"] == "1"
    assert new["--stop-after-global-step"] == "38" and new["--checkpoint-every-steps"] == "3"
    assert (
        new["--seed"] == "27" and new["--precision"] == "fp32" and new["--tensor-core"] == "enabled"
    )
    assert new["--schedule-recipe"] == "official_2_to_12"
    assert (
        new["--warmup-updates"] == "6"
        and new["--training-updates"] == "10"
        and new["--updates"] == "22"
    )
    assert new["--edge-chunk-size"] == "131072" and new["--grid-node-chunk-size"] == "16384"
    assert new["--mesh-edge-chunk-size"] == "524288" and new["--loss-grid-chunk-size"] == "65536"
    assert (
        new["--mesh-split-step"] == "16"
        and new["--rollout-checkpoint-implementation"] == "reentrant"
    )
    assert len(row["environment"]["GRAPHCAST_FLAGGEMS_OPS"].split(",")) == 46
    assert row["environment"]["GRAPHCAST_FLAGGEMS_OPS"].startswith("addmm,cat,native_layer_norm,")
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


@pytest.mark.parametrize(
    "override",
    [
        ["--platform", "h100"],
        ["--backend", "native"],
        ["--mp", "2"],
        ["--global-batch-size", "16"],
        ["--micro-batch-size", "2"],
        ["--seed", "0"],
        ["--tensor-core", "disabled"],
        ["--edge-chunk-size", "8192"],
        ["--flaggems-ops", "mm"],
        ["--flaggems-config", "/other.yaml"],
        ["--flaggems-variant", "official"],
        ["--curriculum-updates", "11"],
    ],
)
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
    env = dict(
        os.environ,
        GRAPHCAST_PLATFORM="h100",
        GRAPHCAST_FLAGGEMS_OPS="silu",
        GEMS_VENDOR="nvidia",
        FLAGGEMS_CACHE_DIR="/shared",
    )
    result = preview(env=env)
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    assert row["environment"]["GRAPHCAST_PLATFORM"] == "metax"
    assert row["environment"]["GEMS_VENDOR"] == "metax"
    assert row["environment"]["FLAGGEMS_CACHE_DIR"] != "/shared"


def test_real_profile_with_invalid_source_fails_before_importing_torch(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    result = preview("--flaggems-source-root", str(empty), dry=False)
    assert result.returncode != 0
    assert "FlagGems source tree missing" in result.stderr
    assert "No module named" not in result.stderr


def test_existing_short8_uses_same_operator_policy_and_execution_recipe():
    full = json.loads(preview().stdout)
    short = json.loads(preview("--mode", "short8").stdout)
    assert (
        short["environment"]["GRAPHCAST_FLAGGEMS_OPS"]
        == full["environment"]["GRAPHCAST_FLAGGEMS_OPS"]
    )
    assert short["execution"] == full["execution"]


def test_short8_public_entry_matches_sparse_engine_command(tmp_path):
    output = tmp_path / "new experiment"
    result = preview(
        "--mode",
        "short8",
        "--output-dir",
        str(output),
        "--corpus",
        "/data/corpora/era5_2017-01-01_07_train.json",
        "--stats",
        "/data/stats",
        "--pretrained-checkpoint",
        "/initial.pt",
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert not output.exists()
    assert plan["mode"] == "short8" and plan["formal_mfu_eligible"] is False
    assert plan["training_mfu"] is None and plan["forward_backward_coverage"] == "unverified"
    assert plan["sampling"]["rollout_budget"] == [1, 1, 1, 6, 6, 6, 12, 12]
    assert plan["stop_at_update"] == 8
    parsed = flags(plan["engine_argv"])
    assert parsed["--config"] == str(
        ROOT / "configs/workloads/inference/google_graphcast_operational_25km.yaml"
    )
    assert parsed["--run-dir"] == str(output / "run")
    assert parsed["--save-checkpoint"] == str(output / "run/final_checkpoint.pt")
    assert parsed["--stop-after-global-step"] == "8"
    assert parsed["--checkpoint-every-steps"] == "10000"
    assert len(plan["environment"]["GRAPHCAST_FLAGGEMS_OPS"].split(",")) == 46
    command = plan["launch_command"]
    assert command.index(str(ROOT / "scripts/training/short8.py")) < command.index(
        str(ROOT / "src/graphcast_compat/training_adapters.py")
    )


@pytest.mark.parametrize(
    "extra",
    [
        ["--resume-checkpoint", "/cp36.pt"],
        ["--max-updates", "8"],
        ["--profile-hotspots"],
        ["--peak-tflops-per-device", "500", "--peak-tflops-source", "test"],
    ],
)
def test_short8_rejects_conflicting_measurements(extra):
    result = preview("--mode", "short8", *extra)
    assert result.returncode != 0 and "short8 requires" in result.stderr


def test_short8_requires_explicit_recipe(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ENTRY), "--mode", "short8", "--dry-run"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "short8 requires --recipe c550-c03e" in result.stderr


def test_short8_reserves_output_only_for_a_real_attempt(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ENTRY.parent))
    import run_training

    calls = []
    monkeypatch.setattr("platforms.c550.preflight_profile", lambda args: {"gpu_work": False})
    monkeypatch.setattr("graphcast_operator_config.verify_package", lambda root, expected: expected)
    monkeypatch.setattr(subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    # main publishes its environment before calling the child. Isolate the test.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    output = tmp_path / "once"
    argv = [
        "--recipe",
        "c550-c03e",
        "--mode",
        "short8",
        "--output-dir",
        str(output),
        "--stats",
        "/stats",
        "--corpus",
        "/corpus",
        "--pretrained-checkpoint",
        "/weights",
    ]
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps({"cache_seed": "warm"}))
    argv.extend(["--settings", str(machine)])
    assert run_training.main([*argv, "--check-profile"]) == 0 and not output.exists()
    with pytest.raises(SystemExit):
        run_training.main(argv)
    assert not output.exists()
    (tmp_path / "warm").mkdir()
    (tmp_path / "warm/kernel").write_text("compiled")
    assert run_training.main(argv) == 0
    assert (output / "cache/kernel").read_text() == "compiled"
    saved = (output / "launch-plan.json").read_bytes()
    assert calls == [json.loads(saved)["launch_command"]]
    with pytest.raises(SystemExit):
        run_training.main(argv)
    assert len(calls) == 1 and (output / "launch-plan.json").read_bytes() == saved


@pytest.mark.parametrize(
    "exit_stmt,expected",
    [
        ("raise SystemExit(0)", 0),
        ("os._exit(0)", 0),
        ("os._exit(42)", 42),
        ("raise SystemExit(17)", 17),
        ("pass", 0),
    ],
)
def test_short8_worker_preserves_exit_status(tmp_path, exit_stmt, expected):
    # A CPU stand-in exercises the actual worker's normal and hard-exit paths.
    adapter = tmp_path / "adapter.py"
    adapter.write_text("import os, sys\nassert sys.argv[1:] == ['--fixture']\n" + exit_stmt)
    script = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import short8
output = Path(sys.argv[2])
short8.ADAPTER = output / 'adapter.py'
def bind(plan):
    assert plan['model'] == str(short8.ROOT) and plan['output_dir'] == str(output)
    assert plan['checkpoint_sha256']
def finalize():
    with (output / 'prediction.json').open('x') as f:
        json.dump({'test_only': True}, f)
short8.bind, short8.finalize = bind, finalize
short8.run_worker(output, [str(short8.ADAPTER), '--fixture'])
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(ENTRY.parent), str(tmp_path)],
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == expected, result.stderr
    assert (tmp_path / "prediction.json").is_file() == (expected == 0)


@pytest.mark.parametrize("name", ["c550-c03e", "bw1101-native-dw"])
def test_named_recipe_reads_its_operator_yaml_without_hardcoded_sha_wall(
    name, tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(ENTRY.parent.parent))
    from training.training_profile import load_profile, profile_defaults

    profile, runtime = load_profile(name)
    assert "operators" not in runtime
    config = ROOT / runtime["operator_config"]
    assert config.is_file()
    changed = tmp_path / "changed.yaml"
    changed.write_bytes(config.read_bytes().replace(b"  - mm\n", b""))
    updated = profile_defaults(profile, dict(runtime, operator_config=str(changed)))
    assert "mm" not in updated["flaggems_ops"].split(",")


def test_profile_check_is_cpu_only_and_rejects_bad_source_before_assets(tmp_path):
    result = preview("--check-profile", "--flaggems-source-root", str(tmp_path), dry=False)
    assert result.returncode != 0
    assert "FlagGems" in result.stderr
    assert "No module named" not in result.stderr


@pytest.mark.parametrize("script", ["scripts/train.sh"])
def test_existing_shell_entries_select_the_same_named_profile(script):
    result = subprocess.run(
        ["bash", str(ROOT / script), "--training-profile", "c550-c03e", "--dry-run"],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHON_BIN=sys.executable),
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout)
    assert row["global_batch_size"] == 2
    assert row["training_profile"]["name"] == "c550-c03e"
    assert row["environment"]["GRAPHCAST_FLAGGEMS_OPS"].startswith("addmm,cat,native_layer_norm,")


def test_resume_preview_uses_checkpoint_mode_and_accepts_relocated_model_config(tmp_path):
    config = tmp_path / "moved.yaml"
    config.write_bytes(
        (ROOT / "configs/workloads/inference/google_graphcast_operational_25km.yaml").read_bytes()
    )
    result = preview("--resume-checkpoint", "/cp36.pt", "--config", str(config))
    assert result.returncode == 0, result.stderr
    argv = flags(json.loads(result.stdout)["engine_argv"])
    assert argv["--init-mode"] == "checkpoint"
    assert argv["--config"] == str(config) and argv["--resume-training-checkpoint"] == "/cp36.pt"
    assert "--init-checkpoint" not in argv and "--allow-pretrained-era5-init" not in argv


def test_resume_does_not_accept_model_only_initialization_at_the_same_time():
    result = preview("--resume-checkpoint", "/cp36.pt", "--pretrained-checkpoint", "/weights.pt")
    assert (
        result.returncode != 0 and "not allowed with argument --resume-checkpoint" in result.stderr
    )


def test_only_frozen_cp36_selects_legacy_replay(tmp_path):
    profile = json.loads((ROOT / "configs/workloads/training/c550_c03e.json").read_text())
    cp = tmp_path / "renamed.pt"
    sidecar = cp.with_suffix(".pt.sha256")
    for sha, legacy in [(profile["cp36_resume_sha256"], True), ("a" * 64, False)]:
        sidecar.write_text(f"{sha}  {cp.name}\n")
        row = json.loads(preview("--resume-checkpoint", str(cp)).stdout)
        argv = flags(row["engine_argv"])
        assert argv["--single-step-rollout-checkpoint"] == ("enabled" if legacy else "disabled")
        assert argv.get("--training-variant") == (None if legacy else "mesh4")
        assert argv["--mesh-edge-input-projection"] == ("concatenated" if legacy else "factorized")
        assert ("gather_add_add" in row["platform_selection"]["operators"]["fusions"]) == (
            not legacy
        )
