import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("model,name,manifest,adapters", [
    ("s5000", "s5000-0e8", "cfd0db6bdf22969aa1aad6b91529352d829799d59ddb2c76401c3d75430fef7d", []),
    ("910c", "910c-source-mm", "1100dbb125cb9c1d36f894573dbe530a70b278f0359e5b6fcf9851abd11f5fda", ["copy", "layernorm"]),
])
def test_fresh_training_recipe(model, name, manifest, adapters, tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training

    out = tmp_path / "never-created"
    args = ["--platform", model, "--output-dir", str(out)]
    if name == "s5000-0e8":
        args.extend(["--recipe", name])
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
    assert ln["commit"] == "feb68270d7caf8c42254c7820ef5631c0325c0c1"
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

def test_s5000_default_matches_matrix90_delivery(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training
    from training_profile import load_profile, verify_tree

    assert run_training.main(["--platform", "s5000", "--dry-run", "--output-dir", str(tmp_path / "out")]) == 0
    plan = json.loads(capsys.readouterr().out)
    selection = plan["platform_selection"]
    assert selection["recipe"] == "s5000-matrix90"
    assert plan["environment"]["S5000_MATRIX90"] == plan["environment"]["S5000_STATIC_INDICES"] == "1"
    assert selection["source_manifest_sha256"] == "bb24fc9577907334736642bae4c255b150b6f1afb1100031eb0a316baf1c0f1b"
    assert selection["adapters"] == ["layernorm"]
    assert plan["environment"]["S5000_HYBRID_NATIVE_MATRIX"] == "1"
    assert plan["environment"]["FLAGTREE_BACKEND"] == "mthreads"
    assert plan["environment"]["S5000_HYBRID_OBSERVE"] == "0"
    assert len(selection["requested_operators"]) == 52
    assert plan["environment"]["GRAPHCAST_FLAGGEMS_OPS"].split(",") == selection["requested_operators"]
    assert plan["stop_at_update"] == 38 and plan["gradient_accumulation_steps"] == 2
    argv = plan["engine_argv"]
    assert argv[argv.index("--peak-tflops-per-device") + 1] == "224.07"
    recipe, policy = load_profile(selection["recipe"])
    assert hashlib.sha256((ROOT / policy["operator_config"]).read_bytes()).hexdigest() == (
        "c72f3f72ed111d0486a48bc6fd01fbdaa6dd9f1685f886a592b26d9e2c73b692")
    files = json.loads((ROOT / plan["operator_release"]["reference_lock"]).read_text())["files"]
    measured = {name: sha for name, sha in files.items()
                if name not in {"src/flag_gems/_version.py", "src/flag_gems.egg-info/PKG-INFO"}}
    assert len(files) == policy["files"] == 2993 and len(measured) == 2991
    from operator_release import fingerprint
    assert fingerprint(measured) == policy["measured_runtime"]["manifest_sha256"] == (
        "eb88915357c2813b1fec29659904a0b64984f99aee5729249624a989b2ca22df")
    from pinned_formal38 import verify_model_sources

    verify_model_sources(policy["model_sha256"])
    verify_tree(ROOT, {v["path"]: v["sha256"] for v in policy["model_modules"].values()}, reject_unlisted=False)
    assert not (tmp_path / "out").exists()
