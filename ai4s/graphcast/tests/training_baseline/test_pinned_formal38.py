import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("model,name,manifest,adapters", [
    ("s5000", "s5000-0e8", "dd5223782475b6802e2e1f55e909641551f3616bd2a66358f50155d504bc1916", []),
    ("910c", "910c-source-mm", "aba8ba04e45b14d2720620cda14524ffba5743b006a37b6d395d257805391dc8", ["copy", "layernorm"]),
])
def test_fresh_training_recipe(model, name, manifest, adapters, tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training

    out = tmp_path / "never-created"
    args = ["--platform", model, "--output-dir", str(out)]
    assert run_training.main([*args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    selection = plan["platform_selection"]
    assert (selection["recipe"], selection["adapters"], selection["source_manifest_sha256"]) == (name, adapters, manifest)
    provenance = plan["training_profile"]["source_provenance"]
    assert provenance["base"]["commit"] == "6ed2f39071ef85db26b7e64f0652a162f434959c"
    overlays = provenance["overlays"]
    pinned_files = [path for overlay in overlays for path in overlay["files"]]
    assert len(set(pinned_files)) == len(pinned_files)
    assert provenance["base"]["matching_files"] + len(pinned_files) == 2985
    imports = plan["training_profile"]["operator_imports"]
    source_lock, = [overlay for overlay in overlays if "manifest" in overlay]
    assert source_lock["repository"] == "https://github.com/flagos-adaptation-lab/flagos-common.git"
    assert source_lock["commit"] == "9a2d2ff91649bd49e4dd39c46f99823103591e27"
    assert len(source_lock["files"]) == 5 and imports["mm"]["file"] in source_lock["files"]
    ln_file = imports["layer_norm_backward"]["file"]
    ln = next(overlay for overlay in overlays if ln_file in overlay["files"])
    assert ln["repository"] == "https://github.com/flagos-ai/FlagGems.git"
    assert ln["commit"] == "7f97e605a179b3017326f981f0da9e59e49e4df4"
    assert plan["stop_at_update"] == 38 and plan["gradient_accumulation_steps"] == 2
    assert selection["actual_coverage"] == "unverified" and plan["training_mfu"] is None
    assert ("copy_" in selection["requested_operators"]) == (model == "s5000")
    assert selection.get("scoped_operators", {}) == ({"copy": ["copy_"]} if adapters else {})
    assert ("-S" in plan["launch_command"]) == (model == "s5000")
    for override in (["--check-profile"], ["--dry-run", "--flaggems-ops", "mm"],
                     ["--dry-run", "--resume-checkpoint", "unverified.pt"]):
        with pytest.raises(SystemExit):
            run_training.main([*args, *override])
    assert not out.exists()


def test_source_lock_reads_implementation_bytes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    from pinned_formal38 import verify_source

    name = "src/flag_gems/mm.py"
    implementation = tmp_path / name
    implementation.parent.mkdir(parents=True)
    implementation.write_text("version = 1\n")
    digest = hashlib.sha256(implementation.read_bytes()).hexdigest()
    manifest = tmp_path / "retest-source-manifest.json"
    manifest.write_text(json.dumps({name: digest}))
    policy = dict(accepted_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  files=1, operator_imports={"mm": {"file": name, "sha256": digest}})
    assert verify_source(tmp_path, policy) == 1
    implementation.write_text("version = 2\n")
    with pytest.raises(ValueError, match="source drift"):
        verify_source(tmp_path, policy)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="manifest SHA256 mismatch"):
        verify_source(tmp_path, policy)
