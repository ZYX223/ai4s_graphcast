import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "model,name,adapters",
    [
        ("s5000", "s5000-matrix90", ["layernorm"]),
        ("910c", "910c-v16-hybrid-mm", ["copy", "layernorm", "clip", "project", "hybrid_mm"]),
    ],
)
def test_fresh_training_recipe(model, name, adapters, tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training

    out = tmp_path / "never-created"
    args = ["--platform", model, "--recipe", name, "--output-dir", str(out)]
    assert run_training.main([*args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    selection = plan["platform_selection"]
    assert (selection["recipe"], selection["adapters"]) == (name, adapters)
    assert plan["stop_at_update"] == 38 and plan["gradient_accumulation_steps"] == 2
    assert selection["actual_coverage"] == "unverified" and plan["training_mfu"] is None
    assert ("copy_" in selection["requested_operators"]) == (model == "s5000")
    assert selection.get("scoped_operators", {}) == ({"copy": ["copy_"]} if model == "910c" else {})
    assert "-S" not in plan["launch_command"]
    for override in (
        ["--check-profile"],
        ["--dry-run", "--flaggems-ops", "mm"],
        ["--dry-run", "--resume-checkpoint", "cp.pt", "--pretrained-checkpoint", "init.pt"],
    ):
        with pytest.raises(SystemExit):
            run_training.main([*args, *override])
    assert not out.exists()


@pytest.mark.parametrize("model", ["c550", "bw1101", "s5000", "910c"])
def test_plan_reuses_the_selected_profile(model, monkeypatch):
    from unittest.mock import patch

    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training
    from training import training_profile

    with patch.object(
        training_profile, "load_profile", wraps=training_profile.load_profile
    ) as load:
        args = run_training.parser().parse_args(["--platform", model, "--dry-run"])
        plan = run_training.resolve_contract(args)
        load.assert_called_once_with(plan["training_profile"]["name"], resume_checkpoint=None)
        args.global_batch_size = 4
        with pytest.raises(ValueError, match="global-batch-size"):
            run_training.resolve_contract(args)


def test_verify_source_validates_flaggems_package_layout(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from training.training_profile import verify_source_root

    assert verify_source_root(None) is None
    with pytest.raises(ValueError, match="FlagGems source tree missing"):
        verify_source_root(tmp_path)
    package = tmp_path / "src/flag_gems"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("version = 1\n")
    assert verify_source_root(tmp_path) == tmp_path.resolve()


def test_s5000_default_matches_matrix90_delivery(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training
    from training.training_profile import load_profile

    assert (
        run_training.main(
            ["--platform", "s5000", "--dry-run", "--output-dir", str(tmp_path / "out")]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    selection = plan["platform_selection"]
    assert selection["recipe"] == "s5000-matrix90"
    assert (
        plan["environment"]["S5000_MATRIX90"] == plan["environment"]["S5000_STATIC_INDICES"] == "1"
    )
    assert selection["adapters"] == ["layernorm"]
    assert plan["environment"]["S5000_HYBRID_NATIVE_MATRIX"] == "1"
    assert plan["environment"]["FLAGTREE_BACKEND"] == "mthreads"
    assert plan["environment"]["S5000_HYBRID_OBSERVE"] == "0"
    assert len(selection["requested_operators"]) == 52
    assert (
        plan["environment"]["GRAPHCAST_FLAGGEMS_OPS"].split(",") == selection["requested_operators"]
    )
    assert plan["stop_at_update"] == 38 and plan["gradient_accumulation_steps"] == 2
    argv = plan["engine_argv"]
    assert argv[argv.index("--peak-tflops-per-device") + 1] == "224.07"
    _, policy = load_profile(selection["recipe"])
    assert (ROOT / policy["operator_config"]).is_file()
    assert plan["operator_release"]["public_sources"]["key"] == "training/s5000-matrix90"
    assert not (tmp_path / "out").exists()
