"""Public launch commands can be planned and compared without a GPU."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "configs/workloads/inference/retest-case.example.json"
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
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import operator_release

    bind = operator_release._bind_sources
    monkeypatch.setattr(
        operator_release, "_bind_sources", lambda plan, release, dry_run: bind(plan, release, True)
    )


def call(tmp, task, *args, env=None):
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / f"{task}.sh"), *map(str, args)],
        cwd=tmp,
        env=dict(os.environ, PYTHON_BIN=sys.executable, PYTHONDONTWRITEBYTECODE="1", **(env or {})),
        text=True,
        capture_output=True,
        timeout=15,
    )


def preview(tmp, task, *args):
    result = call(tmp, task, *args, "--dry-run")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("platform,vendor,mask", PLATFORMS)
def test_shared_machine_settings(tmp_path, platform, vendor, mask):
    settings = tmp_path / "machine.json"
    settings.write_text(
        json.dumps(
            {
                "platform": platform,
                "corpus": "train.json",
                "stats": "stats",
                "initial_checkpoint": "initial.pt",
                "inference_weights": "forecast.pt",
            }
        )
    )
    for task in ("train", "infer"):
        args = ["--case", CASE] if task == "infer" else []
        if task == "infer" and platform == "hygon":
            args.extend(["--platform", "bw1101"])
        row = preview(
            tmp_path,
            task,
            "--settings",
            settings.name,
            "--physical-devices",
            "3",
            "--backend",
            "flaggems",
            *args,
        )
        assert row["environment"]["GRAPHCAST_BACKEND"] == vendor
        assert row["environment"][mask] == "3"
        assert row["requested_backend"] == "flaggems"
        assert (
            str(tmp_path / ("initial.pt" if task == "train" else "forecast.pt"))
            in row["launch_command"]
        )


@pytest.mark.parametrize("model", ["h100", "c550", "bw1101", "810e", "s5000", "910c"])
def test_example_machine_plans(tmp_path, model):
    settings = json.loads((ROOT / "configs/machine.example.json").read_text())
    settings.update(platform=model, flaggems_source_root="shared-ops")
    (tmp_path / "machine.json").write_text(json.dumps(settings))
    (tmp_path / "rollout.json").write_bytes(CASE.read_bytes())
    args = ["--settings", "machine.json", "--output-dir"]
    train = preview(tmp_path, "train", *args, "runs/train")
    infer = preview(tmp_path, "infer", *args, "runs/infer")
    assert infer["mode"] == "rollout"
    command = infer["launch_command"]
    assert command[command.index("--steps") + 1] == "40"
    assert (
        train["requested_backend"]
        == infer["requested_backend"]
        == ("native" if model == "h100" else "flaggems")
    )
    if model == "h100":
        assert "reference_environment" not in train and "reference_environment" not in infer
        return
    train_env, infer_env = train["reference_environment"], infer["reference_environment"]
    mounts = {
        "bw1101": {"/usr/local/hyhal": "/opt/hyhal"},
        "910c": {
            "/etc/ascend_install.info": "/etc/ascend_install.info",
            "/usr/local/Ascend/driver": "/usr/local/Ascend/driver",
            "/usr/local/Ascend/firmware": "/usr/local/Ascend/firmware",
        },
    }
    assert train_env["tested_image_id"] == infer_env["tested_image_id"]
    assert train_env["tested_image_id"].startswith("sha256:")
    pins = dict(
        line.split("==")
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line and not line.startswith("#")
    )
    assert train_env["packages"] == infer_env["packages"]
    assert pins.keys() <= train_env["packages"].keys()
    if model == "bw1101":
        assert pins.items() <= train_env["packages"].items()
    for plan in (train, infer):
        assert plan["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == str(tmp_path / "shared-ops")
        env = plan["reference_environment"]
        assert env["image"] == f"zyx-local/graphcast:{model}-py-e36f2af"
        assert env["image_source"] == "local"
        assert env["mounts"] == mounts.get(model, {}) and "pythonpath" not in env
        assert env["python"] and env["packages"]["numpy"] and env["packages"]["h5py"] == "3.14.0"
        assert env["versions"]["torch"] and env["versions"]["triton"]
    if model == "910c":
        assert train_env["packages"]["pybind11"] == "3.0.4"
        assert train_env["env"]["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
        assert infer_env["env"]["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1"
    else:
        assert train_env == infer_env


def test_relative_settings_and_overrides(tmp_path):
    name = "machine settings.json"
    (tmp_path / name).write_text(json.dumps({"platform": "c550"}))
    train = preview(
        tmp_path, "train", "--settings", name, "--mode", "short8", "--recipe", "c550-c03e"
    )
    infer = preview(tmp_path, "infer", "--settings", name, "--backend", "native", "--case", CASE)
    assert train["mode"] == "short8" and train["training_profile"]["name"] == "c550-c03e"
    assert infer["requested_backend"] == "native"


def test_machine_field_names_preserve_train_and_infer_commands(tmp_path):
    case = tmp_path / "weather.json"
    case.write_text(
        json.dumps(
            {"inputs": "in.nc", "target_template": "target.nc", "rollout_forcings": "forcing.nc"}
        )
    )
    machine = tmp_path / "machine.json"
    old = {
        "model": "810e",
        "inference_case": "weather.json",
        "inference_weights": "forecast.pt",
        "flaggems_root": "FlagGems",
        "stats": "stats",
        "corpus": "train.json",
        "initial_checkpoint": "initial.pt",
    }
    new = {
        "platform": "810e",
        "inference_case_file": "weather.json",
        "inference_weights": "forecast.pt",
        "flaggems_source_root": "FlagGems",
        "stats_dir": "stats",
        "corpus": "train.json",
        "initial_checkpoint": "initial.pt",
    }
    for task in ("infer", "train"):
        machine.write_text(json.dumps(old))
        previous = preview(tmp_path, task, "--settings", machine)
        machine.write_text(json.dumps(new))
        current = preview(tmp_path, task, "--settings", machine)
        assert current["launch_command"] == previous["launch_command"]
        assert current["environment"] == previous["environment"]
        assert current["hardware_model"] == previous["hardware_model"]
    machine.write_text(json.dumps(dict(new, model="810e", stats="./stats")))
    assert preview(tmp_path, "infer", "--settings", machine)["inputs"]["stats"] == str(
        tmp_path / "stats"
    )
    for legacy, other in (
        ("stats", "different"),
        ("flaggems_root", "other-tree"),
        ("inference_case", "other.json"),
        ("model", "C550"),
    ):
        machine.write_text(json.dumps(dict(new, **{legacy: other})))
        failed = call(tmp_path, "infer", "--settings", machine, "--dry-run")
        assert failed.returncode != 0 and "conflict" in failed.stderr


def test_recipe_alias_and_resume(tmp_path):
    machine = tmp_path / "machine.json"
    machine.write_text(
        json.dumps(
            {
                "platform": "metax",
                "initial_checkpoint": "init.pt",
                "stats": "stats",
                "corpus": "train.json",
                "flaggems_root": "source",
            }
        )
    )
    row = preview(
        tmp_path,
        "train",
        "--settings",
        machine,
        "--recipe",
        "c550-c03e",
        "--resume-checkpoint",
        "/other/resume.pt",
    )
    args = row["engine_argv"]
    assert "--init-checkpoint" not in args and "/other/resume.pt" in args
    assert row["training_profile"]["name"] == "c550-c03e"
    assert row["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == str(tmp_path / "source")
    for extra in (["--backend", "native"], ["--platform", "hygon"]):
        assert (
            call(
                tmp_path,
                "train",
                "--settings",
                machine,
                "--recipe",
                "c550-c03e",
                "--dry-run",
                *extra,
            ).returncode
            != 0
        )


def test_inference_rollout_case_and_worker(tmp_path, monkeypatch):
    cases = tmp_path / "cases"
    cases.mkdir()
    case = cases / "a.json"
    case.write_text(
        json.dumps(
            {"inputs": "input file.nc", "target_template": "target.nc", "rollout_forcings": "f.nc"}
        )
    )
    args = [
        "--platform",
        "metax",
        "--backend",
        "native",
        "--case",
        case,
        "--output-dir",
        "forecasts",
    ]
    plan = preview(tmp_path, "infer", *args)
    assert plan["mode"] == "rollout"
    assert str(cases / "input file.nc") in plan["launch_command"]
    assert "--synthetic-grid" not in plan["launch_command"]
    assert not (tmp_path / "forecasts").exists()
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from inference import launch_inference

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["infer", *map(str, args)])
    calls = []
    monkeypatch.setattr(os, "execvpe", lambda exe, cmd, env: calls.append((exe, cmd, env)))
    launch_inference.main()
    ((exe, cmd, env),) = calls
    assert Path.cwd() == ROOT
    assert exe == sys.executable and cmd == plan["launch_command"]
    assert env["GRAPHCAST_FLAGGEMS_CONFIG"] == plan["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"]


@pytest.mark.parametrize("task", ["train", "infer"])
def test_explicit_device_cannot_expand_allocation(tmp_path, task):
    args = ["--platform", "c550", "--dry-run"]
    if task == "infer":
        args.extend(["--case", CASE])
    env = {"CUDA_VISIBLE_DEVICES": "3,1"}
    error = call(tmp_path, task, *args, "--device", "2", env=env)
    assert error.returncode == 2 and "outside the allocation" in error.stderr
    allowed = call(tmp_path, task, *args, "--physical-devices", "1", env=env)
    assert json.loads(allowed.stdout)["environment"]["CUDA_VISIBLE_DEVICES"] == "1"


def test_invalid_inputs_fail_before_worker(tmp_path):
    for task in ("train", "infer"):
        error = call(tmp_path, task, "--platform", "unknown-model", "--dry-run")
        assert error.returncode != 0 and "unknown-model" in error.stderr
    machine = tmp_path / "machine.json"
    machine.write_text('{"platform":"metax","platfrom":"hygon"}')
    assert (
        call(tmp_path, "infer", "--settings", machine, "--case", CASE, "--dry-run").returncode != 0
    )
    for args in (
        ["--platform", "metax"],
        ["--case", CASE],
        ["--case", CASE, "--platform", "metax", "--physical-devices", "0,1"],
    ):
        assert call(tmp_path, "infer", "--dry-run", *args).returncode != 0


def test_platform_only_is_tunable_and_recipe_is_opt_in(tmp_path):
    generic = preview(
        tmp_path,
        "train",
        "--platform",
        "metax",
        "--backend",
        "flaggems",
        "--global-batch-size",
        "4",
    )
    assert generic["global_batch_size"] == 4
    assert "training_profile" not in generic
    fixed = preview(tmp_path, "train", "--recipe", "c550-c03e")
    assert fixed == preview(tmp_path, "train", "--training-profile", "c550-c03e")
    assert fixed["global_batch_size"] == 2
    assert (
        call(
            tmp_path, "train", "--recipe", "c550-c03e", "--global-batch-size", "4", "--dry-run"
        ).returncode
        != 0
    )


def test_native_inference_ignores_machine_flaggems_tree(tmp_path):
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps({"platform": "metax", "flaggems_root": "missing-source"}))
    row = preview(tmp_path, "infer", "--settings", machine, "--backend", "native", "--case", CASE)
    assert row["environment"]["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"] == ""


@pytest.mark.parametrize(
    "task,options,model,policy,count,modes",
    [
        (
            "train",
            ["--platform", "thead", "--backend", "flaggems"],
            "PPU-ZW810E",
            "810e-clip-six",
            46,
            ["train", "resume", "short8", "coverage"],
        ),
        (
            "infer",
            ["--platform", "thead", "--backend", "flaggems", "--case", CASE],
            "PPU-ZW810E",
            "inference-default",
            15,
            ["rollout", "coverage"],
        ),
        (
            "train",
            ["--platform", "metax", "--backend", "flaggems"],
            "C550",
            "training-default",
            2,
            ["train", "resume"],
        ),
        (
            "train",
            ["--recipe", "c550-c03e"],
            "C550",
            "c550-c03e",
            46,
            ["train", "resume", "short8", "coverage"],
        ),
        (
            "train",
            ["--platform", "hygon", "--backend", "native"],
            None,
            "native",
            0,
            ["train", "resume"],
        ),
        (
            "train",
            ["--recipe", "bw1101-native-dw"],
            "BW1101",
            "bw1101-native-dw",
            46,
            ["train", "resume", "short8", "coverage"],
        ),
    ],
)
def test_platform_selection(tmp_path, task, options, model, policy, count, modes):
    row = preview(tmp_path, task, *options)["platform_selection"]
    assert (row["model"], row["operator_policy"], len(row["requested_operators"])) == (
        model,
        policy,
        count,
    )
    assert row["supported_modes"] == modes
    assert not row["hardware_verified"] and row["actual_coverage"] == "unverified"
    if policy == "810e-clip-six":
        assert row["adapters"] == ["ptg_clip", "layernorm"]
        assert len(set(row["scoped_operators"]["ptg_clip"])) == 6
    if task == "infer":
        assert "addmm" in row["requested_operators"]


def test_platform_selection_overrides_and_auto(tmp_path):
    config = tmp_path / "custom.json"
    config.write_text('{"version": 2, "ops": ["mm", "add", "mm"]}')
    args = ["--platform", "thead", "--backend", "flaggems", "--flaggems-config", config.name]
    custom = preview(tmp_path, "train", *args)["platform_selection"]
    assert (custom["operator_policy"], custom["requested_operators"], custom["adapters"]) == (
        "custom-config",
        ["mm", "add"],
        [],
    )
    config.unlink()
    unresolved = preview(tmp_path, "train", *args)["platform_selection"]
    assert unresolved["requested_operators"] is None and unresolved["unresolved_reason"]
    explicit = preview(tmp_path, "train", *args, "--flaggems-ops", "mm, silu,mm")[
        "platform_selection"
    ]
    assert (explicit["operator_policy"], explicit["requested_operators"]) == (
        "explicit-operators",
        ["mm", "silu"],
    )

    for vendor in ("auto", "810e"):
        proc = call(
            tmp_path,
            "infer",
            "--backend",
            "flaggems",
            "--case",
            CASE,
            "--dry-run",
            env={"GRAPHCAST_BACKEND": vendor},
        )
        if vendor == "auto":
            assert proc.returncode == 2 and "specific hardware model" in proc.stderr
        else:
            assert proc.returncode == 0, proc.stderr
            row = json.loads(proc.stdout)["platform_selection"]
            assert row["model"] == "PPU-ZW810E" and row["platform"] == "thead"
            assert "addmm" in row["requested_operators"]


def test_platform_task_settings_do_not_leak_between_train_and_infer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts/inference"))
    import launch_inference
    import platform_catalog as catalog

    assert catalog.task_settings("training", "thead")["operator_policy"]
    file = tmp_path / "inference.json"
    file.write_text('{"version":2,"ops":["silu"]}')
    shared = catalog.RECIPES["inference"]["standard"]
    monkeypatch.setitem(
        shared,
        "platforms",
        {
            "thead": {
                "operators": {"rollout_tf32_list": str(file)},
                "modes": {"rollout": shared["modes"]["rollout"]},
            }
        },
    )
    monkeypatch.setenv("GRAPHCAST_BACKEND", "810e")
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_CONFIG", raising=False)
    monkeypatch.delenv("GRAPHCAST_FLAGGEMS_OPS", raising=False)
    parser = argparse.ArgumentParser()
    launch_inference.add_launch_options(parser)
    args = parser.parse_args(["--backend", "flaggems", "--dry-run"])
    args.mode, args.case, args.output_dir, args.flaggems_config = "rollout", CASE, None, None
    plan = launch_inference.build_plan(args)
    assert plan["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"] == str(file)
    selection = catalog.platform_selection("inference", plan, selected_platform=None)
    assert selection["supported_modes"] == ["rollout"] and selection["requested_operators"] == [
        "silu"
    ]
    assert selection["available_recipes"] == ["standard"]
    assert catalog.default_operator_config("training", "thead").name == "graphcast_training.yaml"
    args.mode = "coverage"
    with pytest.raises(ValueError, match="coverage"):
        launch_inference.build_plan(args)


@pytest.mark.parametrize(
    "args,expected,mode",
    [
        (["--platform", "thead", "--backend", "flaggems"], "standard", "train"),
        (["--recipe", "c550-c03e", "--resume-checkpoint", "cp36.pt"], "c550", "resume"),
        (["--recipe", "c550-c03e", "--mode", "short8"], "c550-short8", "short8"),
        (["--platform", "c550", "--mode", "short8"], "c550-short8", "short8"),
        (["--platform", "bw1101"], "pinned-formal38", "train"),
        (["--platform", "s5000"], "pinned-formal38", "train"),
        (["--platform", "910c"], "pinned-formal38", "train"),
    ],
)
def test_public_execution_uses_the_previewed_plan(
    tmp_path, monkeypatch, capsys, args, expected, mode, plan_only_release
):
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

    recipe = RECIPES["training"]["bw1101-native-dw"]
    modes = {"train": recipe["modes"]["train"]}
    monkeypatch.setitem(recipe, "modes", modes)
    args = ["--recipe", "bw1101-native-dw"]
    assert run_training.main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["platform_selection"]["supported_modes"] == ["train"]
    for extra in (["--dry-run"], []):
        with pytest.raises(SystemExit):
            run_training.main([*args, "--mode", "short8", *extra])
        assert "supported modes: train" in capsys.readouterr().err
    monkeypatch.setitem(modes, "train", "misspelled-executor")
    with pytest.raises(SystemExit):
        run_training.main([*args, "--dry-run"])
    assert "unknown training runner" in capsys.readouterr().err
    monkeypatch.setitem(modes, "train", "standard")
    with pytest.raises(SystemExit):
        run_training.main([*args, "--dry-run"])
    assert "binds its operator sources" in capsys.readouterr().err


@pytest.mark.parametrize(
    "model,mode,recipe",
    [
        ("C550", "train", "c550-c03e"),
        ("C550", "resume", "c550-c03e"),
        ("C550", "short8", "c550-c03e"),
        ("BW1101", "train", "bw1101-native-dw"),
        ("S5000", "train", "s5000-matrix90"),
        ("910C", "train", "910c-v16-hybrid-mm"),
        ("910C", "short8", "910c-v16-hybrid-mm"),
        ("910C", "coverage", "910c-v16-hybrid-mm"),
        ("BW1101", "resume", "bw1101-native-dw"),
        ("910C", "resume", "910c-v16-hybrid-mm"),
        ("S5000", "resume", "s5000-matrix90"),
        ("S5000", "coverage", "s5000-matrix90"),
        ("C550", "coverage", "c550-c03e"),
    ],
)
def test_exact_model_matches_manual_recipe(tmp_path, model, mode, recipe):
    machine = tmp_path / "machine.json"
    settings = {"platform": model, "initial_checkpoint": "init.pt"}
    machine.write_text(json.dumps(settings))
    args = ["--resume-checkpoint", "cp.pt"] if mode == "resume" else ["--mode", mode]
    automatic = preview(tmp_path, "train", "--settings", machine, *args)
    manual = preview(tmp_path, "train", "--recipe", recipe, "--settings", machine, *args)
    for field in (
        "launch_command",
        "engine_argv",
        "environment",
        "schedule_digest",
        "training_profile",
    ):
        assert automatic[field] == manual[field]
    selected = automatic["platform_selection"]
    assert (selected["model"], selected["recipe"], selected["operator_policy"]) == (
        model,
        recipe,
        recipe,
    )


@pytest.mark.parametrize(
    "model,platform,policy,count",
    [
        ("H100", "h100", "native", 0),
        ("C550", "metax", "c550-c03e", 46),
        ("BW1101", "hygon", "bw1101-native-dw", 46),
        ("810E", "thead", "810e-clip-six", 46),
        ("S5000", "mthreads", "s5000-matrix90", 52),
        ("910C", "ascend910c", "910c-v16-hybrid-mm", 39),
    ],
)
def test_exact_model_public_defaults(tmp_path, model, platform, policy, count):
    train = preview(tmp_path, "train", "--platform", model)
    assert (train["mp"], train["dp"], train["global_batch_size"], train["accumulation_steps"]) == (
        1,
        1,
        2,
        2,
    )
    assert train["stop_at_update"] == 38
    assert [phase["updates"] for phase in train["schedule"]["phases"]] == [6, 10, 22]
    selection = train["platform_selection"]
    assert (
        selection["platform"],
        selection["operator_policy"],
        len(selection["requested_operators"]),
    ) == (platform, policy, count)
    infer = preview(tmp_path, "infer", "--platform", model, "--case", CASE)["platform_selection"]
    assert infer["model"] == selection["model"]
    assert infer["operator_policy"] == ("native" if model == "H100" else "inference-default")


def test_model_overrides_and_conflicts(tmp_path):
    machine = tmp_path / "machine.json"
    machine.write_text('{"platform":"hygon","model":"BW1101"}')
    for task, args in (("infer", ["--case", CASE]), ("train", ["--mode", "short8"])):
        assert (
            call(
                tmp_path, task, "--platform", "c550", "--settings", machine, *args, "--dry-run"
            ).returncode
            != 0
        )
    resumed = preview(tmp_path, "train", "--settings", machine, "--resume-checkpoint", "cp.pt")
    assert resumed["mode"] == "resume" and resumed["training_profile"]["name"] == "bw1101-native-dw"
    assert (
        call(tmp_path, "train", "--platform", "hygon", "--mode", "short8", "--dry-run").returncode
        != 0
    )
    assert (
        call(
            tmp_path, "train", "--platform", "bw1101", "--recipe", "c550-c03e", "--dry-run"
        ).returncode
        != 0
    )
    assert (
        call(
            tmp_path, "train", "--settings", machine, "--recipe", "standard", "--dry-run"
        ).returncode
        != 0
    )
    native = preview(tmp_path, "train", "--platform", "c550", "--backend", "native")
    assert native["requested_backend"] == "native" and "training_profile" not in native
    infer = preview(
        tmp_path, "infer", "--platform", "bw1101", "--backend", "native", "--case", CASE
    )
    assert infer["platform_selection"]["operator_policy"] == "native"


def test_inference_manual_config_overrides_environment(tmp_path, monkeypatch):
    custom = tmp_path / "variant.json"
    custom.write_text('{"version":2,"ops":["mm"]}')
    monkeypatch.setenv("GRAPHCAST_FLAGGEMS_OPS", "add")
    manual = preview(
        tmp_path, "infer", "--platform", "h100", "--case", CASE, "--flaggems-config", custom.name
    )
    assert manual["platform_selection"]["operator_policy"] == "custom-config"
    assert manual["platform_selection"]["requested_operators"] == ["mm"]
    assert manual["environment"]["GRAPHCAST_FLAGGEMS_CONFIG"] == str(custom)
    assert (
        call(
            tmp_path,
            "infer",
            "--backend",
            "native",
            "--case",
            CASE,
            "--flaggems-config",
            custom,
            "--dry-run",
        ).returncode
        != 0
    )


def test_bw1101_machine_matches_explicit_recipe(tmp_path):
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps({"model": "BW1101"}))
    current = preview(tmp_path, "train", "--settings", machine)
    explicit = preview(tmp_path, "train", "--recipe", "bw1101-native-dw")
    assert current["engine_argv"] == explicit["engine_argv"]
    assert current["schedule_digest"] == explicit["schedule_digest"]
    assert current["platform_selection"] == explicit["platform_selection"]
    assert current["stop_at_update"] == 38 and "sampling" not in current
    assert current["platform_selection"]["runtime_quirks"]["amdgcn_use_buffer_ops"] == "0"
    assert current["platform_selection"]["requested_operators"][36:] == [
        "ge_scalar",
        "lt_scalar",
        "neg",
        "_foreach_add__Scalar",
        "_foreach_addcdiv__ScalarList",
        "_foreach_addcmul__Scalar",
        "_foreach_div__ScalarList",
        "_foreach_lerp__Scalar",
        "_foreach_mul__Scalar",
        "_foreach_sqrt",
    ]
    assert any(arg.endswith("pinned_formal38.py") for arg in current["launch_command"])


@pytest.mark.parametrize("override", [("--max-updates", "8"), ("--platform", "metax")])
def test_bw1101_rejects_conflicting_recipe_options(tmp_path, override):
    assert (
        call(tmp_path, "train", "--recipe", "bw1101-native-dw", *override, "--dry-run").returncode
        != 0
    )


@pytest.mark.parametrize("model", ["h100", "810e"])
def test_reference_inputs_are_checked_before_launch(
    tmp_path, monkeypatch, model, plan_only_release
):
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
    monkeypatch.setattr(
        training_runners.subprocess, "call", lambda command: worker_calls.append(command) or 0
    )
    args = [
        "--platform",
        model,
        "--config",
        str(tmp_path / "config"),
        "--corpus",
        str(tmp_path / "corpus"),
        "--stats",
        str(tmp_path),
    ]
    new = [*args, "--pretrained-checkpoint", str(tmp_path / "initial")]
    assert run_training.main(new) == 0
    with pytest.raises(SystemExit):
        run_training.main(args)
    (tmp_path / "initial").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        run_training.main(new)
    resume = [*args, "--resume-checkpoint", str(tmp_path / "cp36.pt")]
    assert run_training.main(resume) == 0
    assert (
        "--resume-training-checkpoint" in worker_calls[-1]
        and "--init-checkpoint" not in worker_calls[-1]
    )
    (tmp_path / "mean.nc").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        run_training.main(resume)
    assert len(worker_calls) == 2


@pytest.mark.parametrize(
    "recipe,groups,legacy",
    [
        ("s5000-matrix90", ["clip", "zero_", "neg", "foreach"], "s5000_dual80_ln_training.yaml"),
        ("910c-v16-hybrid-mm", ["zeros", "neg"], "910c_v16_training.yaml"),
    ],
)
def test_training_groups_follow_the_recipe(tmp_path, recipe, groups, legacy):
    args = ["--recipe", recipe]
    plan = preview(tmp_path, "train", *args)
    selected = plan["platform_selection"]
    base = ROOT / "configs/operators/policies/training/graphcast_training_full.yaml"
    assert Path(selected["operator_config"]) == base
    assert selected["operators"].get("extra_groups", []) == groups
    assert (
        plan["environment"]["GRAPHCAST_FLAGGEMS_OPS"].split(",") == selected["requested_operators"]
    )
    old = preview(tmp_path, "train", *args, "--flaggems-config", base.with_name(legacy))
    assert old["platform_selection"] == selected
    assert old["environment"] == plan["environment"]


def test_retired_training_list_is_not_a_global_alias(tmp_path):
    name = "s5000_dual80_ln_training.yaml"
    legacy = ROOT / "configs/operators/policies/training" / name
    custom = tmp_path / name
    custom.write_text("version: 3\nops:\n  - add\n")
    for recipe, path in (("910c-v16-hybrid-mm", legacy), ("s5000-matrix90", custom)):
        result = call(tmp_path, "train", "--recipe", recipe, "--flaggems-config", path, "--dry-run")
        assert result.returncode == 2 and "conflict: --flaggems-config" in result.stderr


def test_s5000_inference_displays_fusion_and_sources(tmp_path):
    plan = preview(tmp_path, "infer", "--platform", "s5000", "--case", CASE)
    selected = plan["platform_selection"]
    operators = selected["operators"]
    pins = json.loads((ROOT / operators["sources"]).read_text())
    route = operators["fusions"]["post_layer_norm_residual"]
    assert route["enabled"] is True
    assert route["enable_env"] == "GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL"
    assert route["model"]["commit"] == plan["operator_release"]["graphcast"]["commit"]
    assert len(route["model"]["sha256"]) == 64
    assert route["model"]["repository"] == pins["repositories"]["graphcast"]
    assert "fallback" not in route
    assert route["implementation"]["repository"] == pins["repositories"]["official"]
    assert route["implementation"]["commit"] == pins["source_layers"][operators["commit"]]["base"]
    assert "cat" in operators["requested"] and "index_add_" in operators["requested"]
    assert selected["actual_coverage"] == "unverified"


def test_native_policy_has_no_flaggems_fusions(tmp_path):
    ops = preview(tmp_path, "infer", "--platform", "h100", "--case", CASE)["platform_selection"][
        "operators"
    ]
    assert ops["fusions"] == {} and ops["requested"] == [] and ops["repository"] is None


@pytest.mark.parametrize("task", ["train", "infer"])
def test_device_matches_platform(tmp_path, task):
    args = ["--platform", "910c", "--device", "npu"]
    if task == "infer":
        args.extend(["--case", CASE])
    explicit = preview(tmp_path, task, *args)
    automatic = preview(tmp_path, task, "--platform", "910c", *args[4:])
    assert explicit["platform_selection"] == automatic["platform_selection"]
    inferred = preview(tmp_path, task, *args[2:])
    assert inferred["platform_selection"] == automatic["platform_selection"]
    args[3] = "cuda"
    error = call(tmp_path, task, *args, "--dry-run")
    assert error.returncode != 0 and "--platform" in error.stderr


@pytest.mark.parametrize("task", ["train", "infer"])
def test_device_card_shorthand(tmp_path, task):
    args = ["--platform", "910c"]
    if task == "infer":
        args.extend(["--case", CASE])
    mask = "ASCEND_RT_VISIBLE_DEVICES"
    for spec in ("npu:2", "2"):
        plan = preview(tmp_path, task, *args, "--device", spec)
        assert plan["environment"][mask] == "2"
    error = call(tmp_path, task, *args, "--device", "npu:2", "--physical-devices", "1", "--dry-run")
    assert error.returncode != 0 and "--physical-devices" in error.stderr
