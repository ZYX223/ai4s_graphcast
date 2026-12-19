"""Offline delivery checks. No accelerator or forecast data required."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from tools import validate


def test_asset_manifests_match_formal_references():
    data = validate.read(validate.ASSETS / "inputs.json")
    refs = validate.read(validate.ASSETS / "h100.json")
    assert len(data) == 9 and len(refs) == 16
    ref = validate.loss.load_h100_reference()
    for suffix, key in (("jsonl", "log_sha256"), ("start.json", "start_sha256")):
        path = f"metrics/segment_00000001.{suffix}"
        assert refs["training/loss/" + path] == refs["training/performance/rebuilt-v2/" + path]
        assert refs["training/loss/" + path]["sha256"] == ref[key]
    inputs = ref["inputs"]
    assert [v["sha256"] for k, v in data.items() if k.startswith("corpora/")] == [
        inputs["corpus_index_sha256"]
    ]
    assert [v["sha256"] for k, v in data.items() if k.startswith("official_era5/")] == inputs[
        "data_sha256"
    ]
    forecast = validate.forecast.H100["inputs"]
    for key, value in data.items():
        if key.startswith("stats/"):
            assert value["sha256"] == inputs["stats_sha256"][Path(key).name] == forecast[key]
        if key.startswith("inference/") or key == "weights.pt":
            assert value["sha256"] == forecast[Path(key).stem]


def test_inputs_check_machine_paths_and_both_weights(tmp_path, monkeypatch, capsys):
    example = validate.ROOT / "configs"
    machine = validate.read(example / "machine.example.json")
    case = validate.read(example / "workloads/inference/retest-case.example.json")
    settings = tmp_path / "machine.json"
    machine["inference_weights"] = "second.pt"
    settings.write_text(json.dumps({k: v.removeprefix("/data/") for k, v in machine.items()}))
    (tmp_path / "rollout.json").write_text(
        json.dumps({k: v.removeprefix("/data/") for k, v in case.items()})
    )
    args = ["inputs", "--settings", str(settings)]
    assert validate.main(args + ["--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "planned" and plan["count"] == 10
    manifest = validate.read(validate.ASSETS / "inputs.json")
    shard = next(k for k in manifest if k.startswith("official_era5/"))
    for key in manifest:
        body = (
            json.dumps({"shards": [{"path": "../" + shard}]}).encode()
            if key.startswith("corpora/")
            else key.encode()
        )
        (tmp_path / key).parent.mkdir(exist_ok=True)
        (tmp_path / key).write_bytes(body)
        manifest[key] = {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
    (tmp_path / "second.pt").write_bytes(b"weights.pt")
    (tmp_path / "inputs.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(validate, "ASSETS", tmp_path)
    assert validate.main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "verified"
    (tmp_path / "second.pt").write_bytes(b"WEIGHTS.pt")
    with pytest.raises(SystemExit, match="2"):
        validate.main(args)
    assert "SHA-256 mismatch" in capsys.readouterr().err


@pytest.mark.parametrize("task", ["train", "infer"])
def test_dry_run_and_missing_coverage_do_not_claim_acceptance(task, tmp_path, capsys, monkeypatch):
    output = tmp_path / "report"
    args = [task, "--run", "run", "--reference", "h100", "--output", str(output)]
    assert validate.main(args + ["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "planned"
    assert not output.exists()
    monkeypatch.setattr(
        validate, "training" if task == "train" else "inference", lambda args: {"passed": True}
    )
    assert validate.main(args) == 0
    report = validate.read(output / "summary.json")
    assert report["metrics_passed"] and report["passed"] is None
    assert report["coverage"]["acceptance_status"] == "unverified"
    with pytest.raises(SystemExit, match="2"):
        validate.main(args)


def test_env_native_does_not_require_flaggems(tmp_path, capsys):
    settings = tmp_path / "machine.json"
    settings.write_text('{"platform":"h100"}')
    assert validate.main(["env", "--task", "train", "--settings", str(settings), "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["platform"] == "H100" and result["commit"] is None


def test_training_coverage_requires_same_release_inputs_and_all_steps():
    from operator_release import public_sources

    release = {
        "selection_sha256": "policy",
        "public_sources": public_sources("training/c550-c03e"),
    }
    runtime = {
        "backend": "metax",
        "versions": {"torch": "2.10"},
        "flaggems_source_root": "/ops",
        "operator_sources": {"mm": {"module": "metax.mm", "file": "/ops/src/mm.py"}},
        "training_requested_ops": ["add", "mm"],
        "flaggems_registered_ops": ["add", "mm"],
    }
    start = {
        "runtime_by_rank": [{"runtime": runtime}],
        "resolved_precision": "tf32",
        "corpus_index_sha256": "corpus",
        "operator_identity": validate.release_identity(release),
    }
    other = copy.deepcopy(runtime)
    other["training_requested_ops"].reverse()
    other["flaggems_source_root"] = "/mounted"
    other["operator_sources"]["mm"]["file"] = "/mounted/src/mm.py"
    rows = [{"flagos_replacement": {"runtime": rt}} for rt in [runtime, other]]
    validate.check_registration(start, start, rows, release)
    outdated = copy.deepcopy(release)
    outdated["public_sources"]["commit"] = "0" * 40
    old_start = {**start, "operator_identity": validate.release_identity(outdated)}
    with pytest.raises(ValueError, match="pinned FlagGems"):
        validate.check_registration(old_start, old_start, rows, outdated)
    for change in (
        {"resolved_precision": "fp32"},
        {"data_sha256": ["x"]},
        {"operator_identity": {}},
    ):
        with pytest.raises(ValueError):
            validate.check_registration(start, {**start, **change}, rows, release)
    for key, value in (
        ("selection_sha256", "changed"),
        ("public_sources", {"commit": "other", "package_sha256": "other"}),
    ):
        with pytest.raises(ValueError, match="identities"):
            validate.check_registration(start, start, rows, {**release, key: value})
    for key, value in (
        ("training_requested_ops", ["add"]),
        ("operator_sources", {}),
        ("versions", {"torch": "2.8"}),
    ):
        with pytest.raises(ValueError, match=key):
            validate.check_registration(
                start,
                start,
                rows + [{"flagos_replacement": {"runtime": {**runtime, key: value}}}],
                release,
            )
