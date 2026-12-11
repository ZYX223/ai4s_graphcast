import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from training_source_catalog import catalog_policy, pinned_runtime


@pytest.mark.parametrize("model,profile", [
    ("c550", "c550-c03e"), ("bw1101", "bw1101-native-dw"), ("810e", "810e-clip-six"),
    ("s5000", "s5000-dual80-ln"), ("s5000", "s5000-0e8"), ("910c", "910c-source-mm"), ("910c", "910c-v16-hybrid-mm"),
])
def test_training_preview_selects_pinned_sources(model, profile):
    command = ["bash", "scripts/train.sh", "--platform", model, "--dry-run"]
    if profile in ("910c-v16-hybrid-mm", "s5000-0e8", "s5000-dual80-ln"):
        command.extend(["--recipe", profile])
    preview = json.loads(subprocess.check_output(command, cwd=ROOT))
    source = preview["operator_release"]["source"]
    assert source["kind"] == "pinned_git"
    assert any(r["commit"] == "feb68270d7caf8c42254c7820ef5631c0325c0c1" for r in source["repositories"])
    assert all(len(ref["commit"]) == 40 for ref in source["repositories"])
    if model == "bw1101":
        assert len(source["diagnostic_source"]["commit"]) == 40
    if profile == "910c-v16-hybrid-mm":
        assert len(source["external_lock"]["sha256"]) == 64
    if model in {"810e", "c550", "bw1101"}:
        key = "bw1101-mm-full-store" if model == "bw1101" else profile
        assert source["manifest_sha256"] == catalog_policy(key)["accepted_manifest_sha256"]


def test_conflicting_platform_and_source_manifests_are_rejected():
    with pytest.raises(ValueError, match="disagrees"):
        pinned_runtime({"git_source_profile": "810e-clip-six", "source_manifest_sha256": "0" * 64})


def test_locked_external_worker_checks_real_lazy_imports(tmp_path):
    import os
    source = tmp_path / "source"
    package = source / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    kernel = package / "mm.py"
    kernel.write_text("value = 1\n")
    data = {f"src/flag_gems/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for p in package.iterdir()}
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"files": data}))
    worker = tmp_path / "worker.py"
    worker.write_text("from flag_gems import mm\nassert mm.value == 1\n")
    env = dict(os.environ, GRAPHCAST_OPERATOR_LOCK_FILE=str(lock), GRAPHCAST_FLAGGEMS_SOURCE_ROOT=str(source),
               GRAPHCAST_OPERATOR_LOCK_SHA256=hashlib.sha256(lock.read_bytes()).hexdigest(),
               PYTHONPATH=str(source / "src"), PYTHONDONTWRITEBYTECODE="1")
    argv = [sys.executable, "-S", str(ROOT / "scripts/training/locked_worker.py"), str(worker)]
    subprocess.run(argv, env=env, check=True)
    kernel.write_text("raise AssertionError('unexpected execution')\n")
    failed = subprocess.run(argv, env=env, capture_output=True, text=True)
    assert failed.returncode and "imported operator source differs: src/flag_gems/mm.py" in failed.stderr


def test_merged_layernorm_preserves_forward_and_rejects_drift(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from prepare_flaggems_runtime import _metax_backward
    from training_source_catalog import training_manifest

    original = b"def forward(): return 1\ndef layer_norm_backward(): return 2\n"
    merged = b"def forward(): return 3\ndef layer_norm_backward(): return 4\ndef extra(): pass\n"
    assert _metax_backward(original, merged) == original.replace(b"return 2", b"return 4")
    policy = catalog_policy("c550-c03e")
    historical = (ROOT / "tools/c550_reproduction/locks/flaggems-accepted.json").read_bytes()
    current = json.loads(training_manifest(historical, policy))
    previous = json.loads(historical)
    assert current.keys() == previous.keys()
    assert {k for k in current if current[k] != previous[k]} == {
        "src/flag_gems/ops/layernorm.py",
        "src/flag_gems/runtime/backend/_metax/ops/layernorm.py",
    }
    with pytest.raises(ValueError, match="historical"):
        training_manifest(historical + b" ", policy)
    with pytest.raises(ValueError, match="derived"):
        training_manifest(historical, dict(policy, metax_backward_sha256="0" * 64))


def test_training_merge_does_not_upgrade_810e_inference():
    locks = ROOT / "configs/flaggems/locks"
    module = "src/flag_gems/ops/layernorm.py"
    paths = [p for p in (locks / "training").glob("*.json") if p.stem not in {"h100", "s5000-matrix90"}]
    assert {json.loads(p.read_bytes())["files"][module] for p in paths} == {
        "ffaaade8511e0240427165d609e115aee648b76d57a2717966a8a545dc33b2e0"
    }
    infer = json.loads((locks / "inference/ppu-zw810e.json").read_bytes())
    assert infer["files"][module] == "78ff9b1465ba3af3aa68713abc8789e9869305b1a3e923b7f17e248297ee188a"


def test_public_worker_package_verifies_model_and_bundle(tmp_path, monkeypatch):
    from training import training_profile as profile

    sources = tmp_path / "configs/operators/provenance"
    sources.mkdir(parents=True)
    remote = "https://github.com/ZYX223/ai4s_graphcast.git"
    pins = {"repositories": {"graphcast": remote}, "graphcast": "a" * 40}
    (sources.parent / "sources.json").write_text(json.dumps(pins))
    directory = tmp_path / "workers"
    model = directory / "model"
    model.mkdir(parents=True)
    (model / "adapter.py").write_text("model")
    catalog = {"bw1101": [{"destination_prefix": "model/", "files": {"adapter.py": profile.digest(model / "adapter.py")}}]}
    (sources / "training_worker_sources.json").write_text(json.dumps(catalog))
    bundle = directory / "short/bundle"
    bundle.mkdir(parents=True)
    (bundle / "worker.py").write_text("worker")
    manifest = bundle / "bundle-manifest.json"
    manifest.write_text(json.dumps({"worker.py": profile.digest(bundle / "worker.py")}))
    policy = {"diagnostics": {"short8": {"directory": "short", "manifest_sha256": profile.digest(manifest)}}}
    monkeypatch.setattr(profile, "ROOT", tmp_path)
    monkeypatch.setattr(profile, "load_profile", lambda _: ({}, policy))
    name = "bw1101-native-dw"
    assert profile.worker_source_status(name, None)["status"] == "source_required"
    result = profile.worker_source_status(name, directory)
    assert (result["status"], result["commit"], result["verified_files"]) == ("verified", "a" * 40, 3)
    (bundle / "worker.py").write_text("changed")
    with pytest.raises(ValueError, match="worker.py"):
        profile.worker_source_status(name, directory)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="bundle-manifest"):
        profile.worker_source_status(name, directory)
