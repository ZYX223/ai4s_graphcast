"""Public launch commands can be planned and compared without a GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = [
    ("h100", "nvidia", "CUDA_VISIBLE_DEVICES"),
    ("ascend910c", "ascend", "ASCEND_RT_VISIBLE_DEVICES"),
    ("metax", "metax", "CUDA_VISIBLE_DEVICES"),
    ("hygon", "hygon", "HIP_VISIBLE_DEVICES"),
    ("thead", "ptg", "CUDA_VISIBLE_DEVICES"),
    ("mthreads", "mthreads", "MUSA_VISIBLE_DEVICES"),
]


@pytest.fixture
def plan_only_release(monkeypatch):
    # These executor tests intercept process creation. Exercise the real selection
    # without requiring a 3,000-file operator tree for each mocked subprocess.
    from copy import copy
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training
    bind = run_training.bind_release

    def bind_preview(task, args, plan, selection):
        preview_args = copy(args)
        preview_args.dry_run = True
        return bind(task, preview_args, plan, selection)

    monkeypatch.setattr(run_training, "bind_release", bind_preview)


def call(tmp, task, *args, env=None):
    return subprocess.run(["bash", str(ROOT/"scripts"/f"{task}.sh"), *map(str, args)],
                          cwd=tmp, env=dict(os.environ, PYTHON_BIN=sys.executable,
                                           PYTHONDONTWRITEBYTECODE="1", **(env or {})),
                          text=True, capture_output=True, timeout=15)


def preview(tmp, task, *args):
    result = call(tmp, task, *args, "--dry-run")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("platform,vendor,mask", PLATFORMS)
def test_shared_machine_settings(tmp_path, platform, vendor, mask):
    settings = tmp_path/"machine.json"
    settings.write_text(json.dumps(dict(platform=platform, corpus="train.json", stats="stats",
                                        initial_checkpoint="initial.pt", inference_weights="forecast.pt")))
    for task in ("train", "infer"):
        args = ["--smoke"] if task == "infer" else []
        row = preview(tmp_path, task, "--settings", settings.name, "--physical-devices", "3",
                      "--backend", "flaggems", *args)
        assert row["environment"]["GRAPHCAST_BACKEND"] == vendor
        assert row["environment"][mask] == "3"
        assert row["requested_backend"] == "flaggems"
        assert str(tmp_path/("initial.pt" if task=="train" else "forecast.pt")) in row["launch_command"]


def test_machine_field_names_preserve_train_and_infer_commands(tmp_path):
    case = tmp_path / "weather.json"
    case.write_text(json.dumps(dict(inputs="in.nc", target_template="target.nc", rollout_forcings="forcing.nc")))
    machine = tmp_path / "machine.json"
    old = dict(model="810e", inference_case="weather.json", inference_weights="forecast.pt",
               flaggems_root="FlagGems", stats="stats", corpus="train.json", initial_checkpoint="initial.pt")
    new = dict(platform="810e", inference_case_file="weather.json", inference_weights="forecast.pt",
               flaggems_source_root="FlagGems", stats_dir="stats", corpus="train.json", initial_checkpoint="initial.pt")
    for task in ("infer", "train"):
        machine.write_text(json.dumps(old))
        previous = preview(tmp_path, task, "--settings", machine)
        machine.write_text(json.dumps(new))
        current = preview(tmp_path, task, "--settings", machine)
        assert current["launch_command"] == previous["launch_command"]
        assert current["environment"] == previous["environment"]
        assert current["hardware_model"] == previous["hardware_model"]
    machine.write_text(json.dumps(dict(new, model="810e", stats="./stats")))
    assert preview(tmp_path, "infer", "--settings", machine)["inputs"]["stats"] == str(tmp_path / "stats")
    for legacy, other in (("stats", "different"), ("flaggems_root", "other-tree"),
                          ("inference_case", "other.json"), ("model", "C550")):
        machine.write_text(json.dumps(dict(new, **{legacy: other})))
        failed = call(tmp_path, "infer", "--settings", machine, "--dry-run")
        assert failed.returncode != 0 and "conflict" in failed.stderr


def test_recipe_alias_and_resume(tmp_path):
    machine = tmp_path/"machine.json"
    machine.write_text(json.dumps(dict(platform="metax", initial_checkpoint="init.pt", stats="stats",
                                       corpus="train.json", flaggems_root="source")))
    row = preview(tmp_path, "train", "--settings", machine, "--recipe", "c550-c03e",
                  "--resume-checkpoint", "/other/resume.pt")
    args = row["engine_argv"]
    assert "--init-checkpoint" not in args and "/other/resume.pt" in args
    assert row["training_profile"]["name"] == "c550-c03e"
    assert row["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == str(tmp_path/"source")
    for extra in (["--backend", "native"], ["--platform", "hygon"]):
        assert call(tmp_path, "train", "--settings", machine, "--recipe", "c550-c03e",
                    "--dry-run", *extra).returncode != 0


def test_inference_forecast_case_and_worker(tmp_path):
    cases = tmp_path/"cases"
    cases.mkdir()
    case = cases/"a.json"
    case.write_text(json.dumps(dict(inputs="input file.nc", target_template="target.nc", forcings="f.nc")))
    args = ["--platform", "metax", "--backend", "native", "--case", case, "--output-dir", "forecasts"]
    plan = preview(tmp_path, "infer", *args)
    assert plan["mode"] == "forecast"
    assert str(cases/"input file.nc") in plan["launch_command"]
    assert "--synthetic-grid" not in plan["launch_command"]
    assert not (tmp_path/"forecasts").exists()
    stub = tmp_path/"capture"
    stub.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$CAPTURE\"\n")
    stub.chmod(0o755)
    capture = tmp_path/"argv.txt"
    result = subprocess.run(["bash", str(ROOT/"scripts/infer.sh"), *map(str,args)], cwd=tmp_path,
                            env=dict(os.environ,PYTHON_BIN=str(stub), CAPTURE=str(capture)),
                            text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert capture.read_text().splitlines() == plan["launch_command"][1:]


def test_invalid_inputs_fail_before_worker(tmp_path):
    machine = tmp_path/"machine.json"
    machine.write_text('{"platform":"metax","platfrom":"hygon"}')
    assert call(tmp_path,"infer","--settings",machine,"--smoke","--dry-run").returncode != 0
    for args in (["--platform","metax"], ["--smoke","a.nc","b.nc","c.nc"],
                 ["--smoke","--platform","metax","--physical-devices","0,1"]):
        assert call(tmp_path,"infer","--dry-run",*args).returncode != 0


def test_platform_only_is_tunable_and_recipe_is_opt_in(tmp_path):
    generic = preview(tmp_path, "train", "--platform", "metax", "--backend", "flaggems",
                      "--global-batch-size", "4")
    assert generic["global_batch_size"] == 4
    assert "training_profile" not in generic
    fixed = preview(tmp_path, "train", "--recipe", "c550-c03e")
    assert fixed == preview(tmp_path, "train", "--training-profile", "c550-c03e")
    assert fixed["global_batch_size"] == 2
    assert call(tmp_path, "train", "--recipe", "c550-c03e", "--global-batch-size", "4",
                "--dry-run").returncode != 0


def test_native_inference_ignores_machine_flaggems_tree(tmp_path):
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps({"platform": "metax", "flaggems_root": "missing-source"}))
    row = preview(tmp_path, "infer", "--settings", machine, "--backend", "native", "--smoke")
    assert row["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == ""


@pytest.mark.parametrize("task,options,model,policy,count,modes", [
    ("train", ["--platform", "thead", "--backend", "flaggems"], "PPU-ZW810E", "810e-clip-six", 36, ["train", "resume"]),
    ("infer", ["--platform", "thead", "--backend", "flaggems", "--smoke"], "PPU-ZW810E", "inference-default", 6, ["smoke", "forecast", "rollout"]),
    ("train", ["--platform", "metax", "--backend", "flaggems"], "C550", "training-default", 2, ["train", "resume"]),
    ("train", ["--recipe", "c550-c03e"], "C550", "c550-c03e", 36, ["train", "resume", "short8"]),
    ("train", ["--platform", "hygon", "--backend", "native"], None, "native", 0, ["train", "resume"]),
    ("train", ["--recipe", "bw1101-mm-full-store", "--mode", "coverage"], "BW1101", "bw1101-mm-full-store", 36, ["train", "short8", "coverage"]),
])
def test_platform_selection(tmp_path, task, options, model, policy, count, modes):
    row = preview(tmp_path, task, *options)["platform_selection"]
    assert (row["model"], row["operator_policy"], len(row["requested_operators"])) == (model, policy, count)
    assert row["supported_modes"] == modes
    assert not row["hardware_verified"] and row["actual_coverage"] == "unverified"
    if policy == "810e-clip-six":
        assert row["adapters"] == ["ptg_clip", "layernorm"]
        assert len(set(row["scoped_operators"]["ptg_clip"])) == 6
    if task == "infer":
        assert "addmm" not in row["requested_operators"]


def test_platform_selection_overrides_and_auto(tmp_path):
    config = tmp_path / "custom.json"
    config.write_text('{"version": 2, "ops": ["mm", "add", "mm"]}')
    args = ["--platform", "thead", "--backend", "flaggems", "--flaggems-config", config.name]
    custom = preview(tmp_path, "train", *args)["platform_selection"]
    assert (custom["operator_policy"], custom["requested_operators"], custom["adapters"]) == ("custom-config", ["mm", "add"], [])
    config.unlink()
    unresolved = preview(tmp_path, "train", *args)["platform_selection"]
    assert unresolved["requested_operators"] is None and unresolved["unresolved_reason"]
    explicit = preview(tmp_path, "train", *args, "--flaggems-ops", "mm, silu,mm")["platform_selection"]
    assert (explicit["operator_policy"], explicit["requested_operators"]) == ("explicit-operators", ["mm", "silu"])

    for vendor in ("auto", "810e"):
        proc = call(tmp_path, "infer", "--backend", "flaggems", "--smoke", "--dry-run",
                    env={"GRAPHCAST_BACKEND": vendor})
        assert proc.returncode == 0, proc.stderr
        row = json.loads(proc.stdout)["platform_selection"]
        assert row["model"] is None
        if vendor == "auto":
            assert row["requested_operators"] is None and row["unresolved_reason"]
        else:
            assert row["platform"] == "thead" and "addmm" not in row["requested_operators"]


def test_platform_task_settings_do_not_leak_between_train_and_infer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts/inference"))
    import platform_catalog as catalog
    import launch_inference

    assert catalog.task_settings("training", "thead")["operator_policy"]
    file = tmp_path / "inference.json"
    file.write_text('{"version":2,"ops":["silu"]}')
    shared = catalog.RECIPES["inference"]["standard"]
    monkeypatch.setitem(shared, "platforms", {"thead": {
        "operators": {**shared["operators"], "list": str(file)},
        "modes": {"smoke": shared["modes"]["smoke"]},
    }})
    monkeypatch.setenv("GRAPHCAST_BACKEND", "810e")
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_CONFIG", raising=False)
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_OPS", raising=False)
    parser = argparse.ArgumentParser()
    launch_inference.add_launch_options(parser)
    args = parser.parse_args(["--backend", "flaggems"])
    args.smoke, args.case, args.paths, args.output_dir = True, None, [], None
    plan = launch_inference.build_plan(args)
    assert plan["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"] == str(file)
    selection = catalog.platform_selection("inference", plan, selected_platform=None)
    assert selection["supported_modes"] == ["smoke"] and selection["requested_operators"] == ["silu"]
    assert selection["available_recipes"] == ["standard"]
    assert catalog.default_operator_config("training", "thead").name == "graphcast_training.yaml"
    args.smoke, args.paths = False, ["a.nc", "b.nc", "c.nc"]
    with pytest.raises(ValueError, match="forecast"):
        launch_inference.build_plan(args)


@pytest.mark.parametrize("args,expected,mode", [
    (["--platform", "thead", "--backend", "flaggems"], "standard", "train"),
    (["--recipe", "c550-c03e", "--resume-checkpoint", "cp36.pt"], "c550", "resume"),
    (["--recipe", "c550-c03e", "--mode", "short8"], "c550-short8", "short8"),
    (["--recipe", "bw1101-mm-full-store", "--mode", "short8"], "bw1101-diagnostic", "short8"),
    (["--recipe", "bw1101-mm-full-store", "--mode", "coverage"], "bw1101-diagnostic", "coverage"),
    (["--platform", "c550", "--mode", "short8"], "c550-short8", "short8"),
    (["--platform", "bw1101", "--mode", "short8"], "bw1101-diagnostic", "short8"),
    (["--platform", "bw1101", "--mode", "coverage"], "bw1101-diagnostic", "coverage"),
    (["--platform", "bw1101"], "bw1101-formal", "train"),
    (["--platform", "s5000"], "pinned-formal38", "train"),
    (["--platform", "910c"], "pinned-formal38", "train"),
])
def test_public_execution_uses_the_previewed_plan(tmp_path, monkeypatch, capsys, args, expected, mode, plan_only_release):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training
    from training_runners import RUNNERS

    args = [*args, "--output-dir", str(tmp_path / "run")]
    assert run_training.main([*args, "--dry-run"]) == 0
    previewed = json.loads(capsys.readouterr().out)
    selection = previewed.pop("platform_selection")
    assert previewed["mode"] == mode and mode in selection["supported_modes"]
    calls = []
    # Replace every executor so that an unexpected selection cannot start a worker.
    for name, runner in RUNNERS.items():
        def capture(args, plan, name=name):
            calls.append((name, plan))
            return 0
        monkeypatch.setitem(RUNNERS, name, runner._replace(execute=capture))
    assert run_training.main(args) == 0
    assert calls == [(expected, previewed)]
    assert not (tmp_path / "run").exists()


def test_recipe_mode_declaration_controls_preview_and_execution(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training
    from platform_catalog import RECIPES

    modes = RECIPES["training"]["c550-c03e"]["modes"]
    monkeypatch.delitem(modes, "short8")
    args = ["--recipe", "c550-c03e"]
    assert run_training.main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["platform_selection"]["supported_modes"] == ["train", "resume"]
    for extra in (["--dry-run"], []):
        with pytest.raises(SystemExit):
            run_training.main([*args, "--mode", "short8", *extra])
        assert "supported modes: train, resume" in capsys.readouterr().err
    monkeypatch.setitem(modes, "train", "misspelled-executor")
    with pytest.raises(SystemExit):
        run_training.main([*args, "--dry-run"])
    assert "unknown training runner" in capsys.readouterr().err
    monkeypatch.setitem(modes, "train", "standard")
    with pytest.raises(SystemExit):
        run_training.main([*args, "--dry-run"])
    assert "binds its operator sources" in capsys.readouterr().err


@pytest.mark.parametrize("model,mode,recipe", [
    ("C550", "train", "c550-c03e"), ("C550", "resume", "c550-c03e"),
    ("C550", "short8", "c550-c03e"), ("BW1101", "short8", "bw1101-native-dw"),
    ("BW1101", "coverage", "bw1101-native-dw"), ("BW1101", "train", "bw1101-native-dw"),
    ("S5000", "train", "s5000-matrix90"), ("910C", "train", "910c-source-mm"),
])
def test_exact_model_matches_manual_recipe(tmp_path, model, mode, recipe):
    machine = tmp_path / "machine.json"
    settings = {"platform": model, "initial_checkpoint": "init.pt"}
    if model == "BW1101":
        settings["diagnostic_runtime"] = "bw-tools"
    machine.write_text(json.dumps(settings))
    args = ["--resume-checkpoint", "cp.pt"] if mode == "resume" else ["--mode", mode]
    automatic = preview(tmp_path, "train", "--settings", machine, *args)
    manual = preview(tmp_path, "train", "--recipe", recipe, "--settings", machine, *args)
    for field in ("launch_command", "engine_argv", "environment", "schedule_digest", "training_profile"):
        assert automatic[field] == manual[field]
    selected = automatic["platform_selection"]
    assert (selected["model"], selected["recipe"], selected["operator_policy"]) == (model, recipe, recipe)
    if model == "BW1101":
        assert str(tmp_path / "bw1101-dw-native-route-20261123/model-test/runtime") in automatic["launch_command"][2]


@pytest.mark.parametrize("model,platform,policy,count", [
    ("H100", "h100", "native", 0), ("C550", "metax", "c550-c03e", 36),
    ("BW1101", "hygon", "bw1101-native-dw", 36), ("810E", "thead", "810e-clip-six", 36),
    ("S5000", "mthreads", "s5000-matrix90", 52), ("910C", "ascend910c", "910c-source-mm", 35),
])
def test_exact_model_public_defaults(tmp_path, model, platform, policy, count):
    train = preview(tmp_path, "train", "--platform", model)
    assert (train["mp"], train["dp"], train["global_batch_size"], train["accumulation_steps"]) == (1, 1, 2, 2)
    assert train["stop_at_update"] == 38
    assert [phase["updates"] for phase in train["schedule"]["phases"]] == [6, 10, 22]
    selection = train["platform_selection"]
    assert (selection["platform"], selection["operator_policy"], len(selection["requested_operators"])) == (platform, policy, count)
    for args in (["--smoke"], ["input.nc", "target.nc", "forcing.nc"]):
        infer = preview(tmp_path, "infer", "--platform", model, *args)["platform_selection"]
        assert infer["model"] == selection["model"]
        assert infer["operator_policy"] == ("native" if model == "H100" else "inference-default")
        assert len(infer["requested_operators"]) == (0 if model == "H100" else 6 if model == "810E" else 7)


def test_model_overrides_and_conflicts(tmp_path):
    machine = tmp_path / "machine.json"
    machine.write_text('{"platform":"hygon","model":"BW1101"}')
    for task, args in (("infer", ["--smoke"]), ("train", ["--mode", "short8"])):
        assert call(tmp_path, task, "--platform", "c550", "--settings", machine, *args, "--dry-run").returncode != 0
    assert call(tmp_path, "train", "--settings", machine, "--resume-checkpoint", "cp.pt", "--dry-run").returncode != 0
    assert call(tmp_path, "train", "--platform", "hygon", "--mode", "short8", "--dry-run").returncode != 0
    assert call(tmp_path, "train", "--platform", "bw1101", "--recipe", "c550-c03e", "--dry-run").returncode != 0
    assert call(tmp_path, "train", "--settings", machine, "--recipe", "standard", "--dry-run").returncode != 0
    native = preview(tmp_path, "train", "--platform", "c550", "--backend", "native")
    assert native["requested_backend"] == "native" and "training_profile" not in native
    infer = preview(tmp_path, "infer", "--platform", "bw1101", "--backend", "native", "--smoke")
    assert infer["platform_selection"]["operator_policy"] == "native"


def test_inference_operator_list_by_model_mode_and_manual_override(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts/inference"))
    import launch_inference
    from platform_catalog import CATALOG, platform_selection

    machine = tmp_path / "machine.json"
    machine.write_text('{"platform":"hygon","model":"BW1101"}')
    custom = tmp_path / "variant.json"
    custom.write_text('{"version":2,"ops":["mm"]}')
    from platform_catalog import RECIPES
    shared = RECIPES["inference"]["standard"]
    monkeypatch.setitem(RECIPES["inference"], "comparison", {
        **shared, "model": "BW1101",
        "operators": {**shared["operators"], "by_mode": {"forecast": str(custom)}},
    })
    monkeypatch.setitem(CATALOG["models"]["BW1101"], "infer", "comparison")
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_CONFIG", raising=False)
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_OPS", raising=False)
    parser = argparse.ArgumentParser()
    launch_inference.add_launch_options(parser)
    args = parser.parse_args(["--settings", str(machine)])
    args.case, args.output_dir = None, None
    for mode, paths, count in (("smoke", [], 7), ("forecast", ["a", "b", "c"], 1)):
        args.smoke, args.paths = mode == "smoke", paths
        plan = launch_inference.build_plan(args)
        selected = platform_selection("inference", plan, selected_platform=args.platform)
        assert len(selected["requested_operators"]) == count
        assert selected["operator_policy"] == "inference-default"
        assert selected["operator_config"] == plan["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"]
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "add")
    manual = preview(tmp_path, "infer", "--platform", "h100", "--smoke", "--flaggems-config", custom.name)
    assert manual["platform_selection"]["operator_policy"] == "custom-config"
    assert manual["platform_selection"]["requested_operators"] == ["mm"]
    assert manual["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"] == str(custom)
    assert call(tmp_path, "infer", "--backend", "native", "--smoke", "--flaggems-config", custom, "--dry-run").returncode != 0


@pytest.mark.parametrize("mode", ["train", "short8", "coverage"])
def test_bw1101_default_and_writeback_control(tmp_path, mode):
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps(dict(model="BW1101", diagnostic_runtime="writeback")))
    args = ["--settings", machine, "--mode", mode]
    current = preview(tmp_path, "train", *args)
    control = preview(tmp_path, "train", *args, "--recipe", "bw1101-mm-full-store")
    override = preview(tmp_path, "train", *args, "--diagnostic-runtime", tmp_path / "relocated")
    assert Path(override["launch_command"][2]).parents[2] == tmp_path / "relocated"
    assert Path(control["launch_command"][2]).parents[2] == tmp_path / "writeback"
    assert current["engine_argv"] == control["engine_argv"]
    assert current["schedule_digest"] == control["schedule_digest"]
    assert current["platform_selection"]["requested_operators"] == control["platform_selection"]["requested_operators"]
    assert "native_dw" not in control["training_profile"]
    assert current["platform_selection"]["adapters"] == ["feature_fusion", "native_dw", "layernorm", "clip"]
    policy = current["training_profile"]["native_dw"]
    assert (policy["autograd_node"], policy["m"], policy["n"], policy["k"]) == ("AddmmBackward0", 512, 1536, [327660, 131072])
    assert current["training_profile"]["diagnostic_manifest_sha256"] != control["training_profile"]["diagnostic_manifest_sha256"]
    if mode == "short8":
        assert current["stop_at_update"] == current["sampling"]["max_updates"] == 8
        assert current["sampling"]["rollout_budget"] == [1, 1, 1, 6, 6, 6, 12, 12]
        assert control["stop_at_update"] == 9
    elif mode == "coverage":
        assert current["sampling"]["rollout_budget"] == [1, *range(1, 13)]
    else:
        assert current["stop_at_update"] == 38 and "sampling" not in current


@pytest.mark.parametrize("model", ["h100", "810e"])
def test_reference_inputs_are_checked_before_launch(tmp_path, monkeypatch, model, plan_only_release):
    import hashlib
    monkeypatch.syspath_prepend(str(ROOT / "scripts/training"))
    import run_training
    import training_runners

    def write(name):
        path = tmp_path / name
        path.write_bytes(name.encode())
        return hashlib.sha256(path.read_bytes()).hexdigest()

    locks = {key: write(key) for key in ("initial", "corpus", "config")}
    locks["stats"] = {name: write(name) for name in ("mean.nc", "std.nc", "diff.nc")}
    monkeypatch.setitem(training_runners.FORMAL38, "input_sha256", locks)
    worker_calls = []
    monkeypatch.setattr(training_runners.os, "environ", training_runners.os.environ.copy())
    monkeypatch.setattr(training_runners.subprocess, "call", lambda command: worker_calls.append(command) or 0)
    args = ["--platform", model, "--config", str(tmp_path / "config"), "--corpus", str(tmp_path / "corpus"),
            "--stats", str(tmp_path)]
    new = [*args, "--pretrained-checkpoint", str(tmp_path / "initial")]
    assert run_training.main(new) == 0
    with pytest.raises(SystemExit):
        run_training.main(args)
    (tmp_path / "initial").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        run_training.main(new)
    resume = [*args, "--resume-checkpoint", str(tmp_path / "cp36.pt")]
    assert run_training.main(resume) == 0
    assert "--resume-training-checkpoint" in worker_calls[-1] and "--init-checkpoint" not in worker_calls[-1]
    (tmp_path / "mean.nc").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        run_training.main(resume)
    assert len(worker_calls) == 2


def test_s5000_inference_displays_locked_fusion_and_ordinary_sources(tmp_path):
    selected = preview(tmp_path, "infer", "--platform", "s5000", "--smoke")["platform_selection"]
    operators = selected["operators"]
    pins = json.loads((ROOT / operators["sources"]).read_text())
    lock = json.loads((ROOT / operators["lock"]).read_text())
    route = operators["fusions"]["post_layer_norm_residual"]
    assert route["enabled"] is False
    assert route["enable_env"] == "GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL"
    assert route["model"]["commit"] == pins["graphcast"]
    assert route["model"]["repository"] == pins["repositories"]["graphcast"]
    for binding in (route["implementation"], route["fallback"], operators["ops"]["index_add_"]):
        assert binding["repository"] == pins["repositories"]["fork"]
        assert binding["commit"] == operators["commit"]
        assert binding["sha256"] == lock["files"][binding["file"]]
    assert operators["ops"]["cat"]["repository"] == pins["repositories"]["official"]
    assert selected["actual_coverage"] == "unverified"


@pytest.mark.parametrize("mode,bundle", [("train", "eight-store-001"), ("coverage", "coverage-store-001")])
def test_bw_training_displays_the_selected_fusion_bundle(tmp_path, mode, bundle):
    ops = preview(tmp_path, "train", "--platform", "bw1101", "--mode", mode)["platform_selection"]["operators"]
    route = ops["fusions"]["cat_rne_pair"]
    assert route["enabled"] and route["implementation"]["file"].endswith("/cat_rne_pair.py")
    assert route["model"]["file"].endswith(f"/{bundle}/bundle/fusion_routing.py")


def test_native_policy_has_no_flaggems_fusions(tmp_path):
    ops = preview(tmp_path, "infer", "--platform", "h100", "--smoke")["platform_selection"]["operators"]
    assert ops["fusions"] == {} and ops["ops"] == {} and ops["repository"] is None
