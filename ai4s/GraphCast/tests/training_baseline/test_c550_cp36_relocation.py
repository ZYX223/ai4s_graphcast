"""Local checkpoint I/O tests. No model forward, optimizer update or accelerator."""

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/training"), str(ROOT / "scripts"), str(ROOT / "src")]
import official_epoch_training_file_validation as validation  # noqa: E402
from training_support import state_dict_sha256  # noqa: E402

from graphcast_compat import training_state  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def case(tmp_path):
    data = tmp_path / "new-data"
    data.mkdir()
    index = data / "corpus.json"
    index.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "training",
                "dataset_kind": "era5",
                "training_stage": "era5_pretrain",
                "data_role": "train",
                "shards": [{"path": "weather.nc"}],
            }
        )
    )
    config = tmp_path / "config.yaml"
    config.write_bytes(b"model")
    shard = data / "weather.nc"
    shard.write_bytes(b"weather")
    stats = tmp_path / "stats"
    stats.mkdir()
    for name in ("mean_by_level.nc", "stddev_by_level.nc", "diffs_stddev_by_level.nc"):
        (stats / name).write_bytes(name.encode())
    source = tmp_path / "ops"
    module = source / "src/flag_gems/__init__.py"
    module.parent.mkdir(parents=True)
    module.write_text("# accepted")
    ops_config = tmp_path / "ops.yaml"
    ops_config.write_bytes(b"mm,addmm")
    runtime = {
        "chip": "metax_c550",
        "flaggems_module_origin": str(module),
        "flaggems_source_root": str(source),
        "flaggems_ops_config": str(ops_config),
        "versions": {"torch": "pinned"},
    }
    current = {
        "config": str(config),
        "corpus_index": str(index),
        "stats_dir": str(stats),
        "operator_replacement": {"runtime": runtime},
        "seed": 27,
        "validation_corpus_index": None,
    }
    saved = deepcopy(current)
    for k in ("config", "corpus_index", "stats_dir"):
        saved[k] = "/unmounted" + saved[k]
    for k in ("flaggems_source_root", "flaggems_module_origin", "flaggems_ops_config"):
        saved["operator_replacement"]["runtime"][k] = "/unmounted" + runtime[k]
    state = {"w": torch.tensor([3.0])}
    opt = {"state": {}, "param_groups": []}
    payload = training_state.build_training_checkpoint(
        model_state=state,
        optimizer_state=opt,
        schedule_state={"step": 36},
        cursor=training_state.TrainingCursor(1, 2, 36, "a" * 64),
        rng_states_by_rank=[{"test": 7}],
        metadata={
            "resume_contract": saved,
            "model_state_sha256": state_dict_sha256(state),
            "optimizer_state_sha256": training_state.state_object_sha256(opt),
        },
    )
    cp = tmp_path / "renamed.pt"
    torch.save(payload, cp)
    cp.with_suffix(".pt.sha256").write_text(digest(cp) + "\n")
    locks = {
        "checkpoint": digest(cp),
        "config": digest(config),
        "corpus_index": digest(index),
        "stats": {p.name: digest(p) for p in stats.iterdir()},
        "shards": [digest(shard)],
        "operator_config": digest(ops_config),
    }
    return cp, current, saved, locks


def load(case, monkeypatch):
    from platforms import c550_resume

    cp, current, _, locks = case
    monkeypatch.setattr(c550_resume, "accepted_cp36_inputs", lambda: locks)
    with c550_resume.relocated_cp36():
        return validation.load_resume_checkpoint(cp, resume_contract=current)


def test_old_cp36_loads_by_content_without_changing_checkpoint(case, monkeypatch):
    cp, current, saved, locks = case
    payload = load(case, monkeypatch)
    assert payload["metadata"]["resume_contract"] == saved
    assert payload["cursor"]["global_optimizer_step"] == 36 and digest(cp) == locks["checkpoint"]
    with pytest.raises(ValueError, match="resume contract mismatch"):
        validation.load_resume_checkpoint(cp, resume_contract=current)


@pytest.mark.parametrize(
    "changed",
    [
        "config",
        "index",
        "shard",
        "mean_by_level.nc",
        "stddev_by_level.nc",
        "diffs_stddev_by_level.nc",
        "ops_config",
    ],
)
def test_changed_bytes_rejected_even_at_same_size(case, monkeypatch, changed):
    _, c, _, _ = case
    runtime = c["operator_replacement"]["runtime"]
    files = {
        "config": c["config"],
        "index": c["corpus_index"],
        "shard": Path(c["corpus_index"]).parent / "weather.nc",
        "ops_config": runtime["flaggems_ops_config"],
    }
    path = Path(files.get(changed, Path(c["stats_dir"]) / changed))
    b = path.read_bytes()
    path.write_bytes(bytes([b[0] ^ 1]) + b[1:])
    with pytest.raises(ValueError):
        load(case, monkeypatch)


@pytest.mark.parametrize(
    "changed", ["seed", "version", "origin", "unknown_checkpoint", "broken_sidecar"]
)
def test_original_resume_constraints_still_apply(case, monkeypatch, changed):
    cp, c, _, locks = case
    runtime = c["operator_replacement"]["runtime"]
    if changed == "seed":
        c["seed"] += 1
    if changed == "version":
        runtime["versions"]["torch"] = "other"
    if changed == "origin":
        runtime["flaggems_module_origin"] = str(cp)
    if changed == "unknown_checkpoint":
        locks["checkpoint"] = "0" * 64
    if changed == "broken_sidecar":
        cp.with_suffix(".pt.sha256").write_text("0" * 64)
    with pytest.raises(ValueError):
        load(case, monkeypatch)


def test_missing_shard_rejected_and_scope_restored(case, monkeypatch):
    _, current, _, _ = case
    path = Path(current["corpus_index"]).parent / "weather.nc"
    path.unlink()
    with pytest.raises(FileNotFoundError):
        load(case, monkeypatch)
    assert validation.resume_contract_paths.get() is None


def test_source_locks_match_historical_records():
    from platforms import c550_resume

    lock = c550_resume.accepted_cp36_inputs()
    assert lock["checkpoint"] == "211b19a84964215a65694d4ad1a7d88299c19c60cffe9636d142f406ef13935f"
    assert lock["shards"] == ["f277accdd54a8d652b2357035fde107fc80f7cdcfceb71d0ba155ed92b3c02a3"]
    assert len(lock["stats"]) == 3
    assert lock["config"] == digest(
        ROOT / "configs/workloads/inference/google_graphcast_operational_25km.yaml"
    )
    assert (
        lock["corpus_index"] == "f403e33365d38e9683a94788fec0745cf825794a5d072b38bad47649b40d5f4d"
    )
    assert lock["operator_config"] == digest(
        ROOT / "configs/operators/policies/training/graphcast_training_full.yaml"
    )


def test_unified_worker_enters_and_leaves_cp36_scope(case, monkeypatch, tmp_path):
    from contextlib import nullcontext

    from platforms import c550_resume

    from graphcast_compat import training_adapters
    from graphcast_compat import training_layernorm_routing as ln

    cp, current, saved, locks = case
    monkeypatch.setattr(c550_resume, "accepted_cp36_inputs", lambda: locks)
    from platforms import c550

    monkeypatch.setattr(c550, "c550_clip_adapter", nullcontext)
    monkeypatch.setattr(ln, "ModelLayerNormRouting", nullcontext)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "adapter",
            "--training-profile",
            "c550-c03e",
            "--clip-report",
            str(tmp_path / "clip.json"),
            "--layernorm-report",
            str(tmp_path / "ln.json"),
            str(ROOT / "scripts/training/run_official_epoch_training.py"),
            "--resume-training-checkpoint",
            str(cp),
        ],
    )
    called = []

    def worker(entry, argv, adapters):
        assert argv == ["--resume-training-checkpoint", str(cp)]
        result = validation.load_resume_checkpoint(cp, resume_contract=current)
        called.append(result["metadata"]["resume_contract"])

    monkeypatch.setattr(training_adapters, "run_with_adapters", worker)
    training_adapters.main()
    assert called == [saved] and validation.resume_contract_paths.get() is None


def test_readonly_preflight_uses_actual_shard_and_checkpoint(case, monkeypatch):
    from platforms import c550_resume

    cp, c, _, locks = case
    monkeypatch.setattr(c550_resume, "accepted_cp36_inputs", lambda: locks)
    assert c550_resume.check_cp36_assets(cp, c["config"], c["corpus_index"], c["stats_dir"])
    file = Path(c["corpus_index"]).parent / "weather.nc"
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weather.nc"):
        c550_resume.check_cp36_assets(cp, c["config"], c["corpus_index"], c["stats_dir"])


def test_original_location_does_not_hide_changed_shard(case, monkeypatch):
    cp, current, _, locks = case
    payload = torch.load(cp, weights_only=False, map_location="cpu")
    payload["metadata"]["resume_contract"] = deepcopy(current)
    torch.save(payload, cp)
    locks["checkpoint"] = digest(cp)
    cp.with_suffix(".pt.sha256").write_text(digest(cp))
    (Path(current["corpus_index"]).parent / "weather.nc").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weather.nc"):
        load(case, monkeypatch)


def test_launcher_preflight_checks_the_supplied_config(case, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from platforms import c550, c550_resume

    cp, c, _, locks = case
    monkeypatch.setattr(c550_resume, "accepted_cp36_inputs", lambda: locks)
    profile = {
        "model_config": "default.yaml",
        "input_sha256": {
            "config": locks["config"],
            "initial": "0" * 64,
            "corpus": locks["corpus_index"],
            "stats": dict(locks["stats"]),
        },
    }
    monkeypatch.setattr(c550, "verify_profile_sources", lambda *args: {})
    args = SimpleNamespace(
        config=c["config"],
        corpus=c["corpus_index"],
        stats=c["stats_dir"],
        pretrained_checkpoint=None,
        resume_checkpoint=str(cp),
        profile_data=(profile, {}),
        flaggems_source_root=None,
        check_profile=True,
    )
    receipt = c550.preflight_profile(args)
    assert receipt["training_data_content_verified"]
    assert receipt["input_file_sha256"][c["config"]] == locks["config"]
    Path(c["config"]).write_bytes(b"drift")
    with pytest.raises(ValueError, match="training input SHA256 mismatch"):
        c550.preflight_profile(args)


@pytest.mark.parametrize(
    ("old_dir", "active_dir"),
    [
        ("flaggems", "operators/policies/training"),
        ("flaggems/training", "operators/policies/training"),
    ],
)
def test_exact_resume_accepts_only_bundled_operator_paths(case, old_dir, active_dir):
    cp, _, saved, _ = case
    root = ROOT / "configs"
    name = "graphcast_training_full.yaml"
    payload = training_state.load_training_checkpoint(cp)
    old = str(root / old_dir / name)
    saved["operator_replacement"]["runtime"]["flaggems_ops_config"] = old
    payload["metadata"]["resume_contract"] = saved
    torch.save(payload, cp)
    cp.with_suffix(".pt.sha256").write_text(digest(cp) + "\n")

    current = deepcopy(saved)
    runtime = current["operator_replacement"]["runtime"]
    target = str(root / active_dir / name)
    runtime["flaggems_ops_config"] = target
    loaded = validation.load_resume_checkpoint(cp, resume_contract=current)
    assert loaded["metadata"]["resume_contract"] == saved
    assert runtime["flaggems_ops_config"] == target

    runtime["chip"] = "different"
    with pytest.raises(ValueError, match="resume contract mismatch"):
        validation.load_resume_checkpoint(cp, resume_contract=current)
    runtime["chip"] = saved["operator_replacement"]["runtime"]["chip"]
    runtime["flaggems_ops_config"] = str(root / active_dir / "graphcast_training.yaml")
    with pytest.raises(ValueError, match="resume contract mismatch"):
        validation.load_resume_checkpoint(cp, resume_contract=current)

    external = cp.parent / name
    external.symlink_to(target)
    runtime["flaggems_ops_config"] = str(external)
    with pytest.raises(ValueError, match="resume contract mismatch"):
        validation.load_resume_checkpoint(cp, resume_contract=current)
