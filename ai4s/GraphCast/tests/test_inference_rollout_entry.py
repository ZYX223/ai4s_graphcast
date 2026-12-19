"""Test the public rollout entry without importing any accelerator runtime."""

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PTG_CORE = ["addmm", "cat", "native_layer_norm", "index_add_", "silu", "index", "add"]
PTG_ROLLOUT = PTG_CORE + ["copy_", "fill_scalar_", "mul", "abs", "eq", "ne_scalar", "all", "zero_"]


def launch(tmp_path, model, *extra):
    case = tmp_path / "case.json"
    case.write_text(
        json.dumps(
            {
                "inputs": "inputs.nc",
                "rollout_forcings": "future.nc",
                "target_template": "template.nc",
            }
        )
    )
    return subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/infer.sh"),
            "--platform",
            model,
            "--case",
            str(case),
            "--dry-run",
            *extra,
        ],
        text=True,
        capture_output=True,
        cwd=tmp_path,
    )


@pytest.mark.parametrize(
    "model,worker,backend",
    [
        ("H100", "h100", "native"),
        ("C550", "c550", "flaggems"),
        ("BW1101", "bw1101", "flaggems"),
        ("910C", "910c", "flaggems"),
        ("810e", "810e", "flaggems"),
        ("S5000", "s5000", "flaggems"),
    ],
)
def test_public_rollout(tmp_path, model, worker, backend):
    proc = launch(tmp_path, model)
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert len(plan["source"]["h100_source_sha256"]) == 64
    cmd = plan["launch_command"]
    assert cmd[1].endswith("/run_operational_40step_inference.py")
    for flag, value in [
        ("--platform", worker),
        ("--steps", "40"),
        ("--step-hours", "6"),
        ("--warmup-calls", "3"),
        ("--precision", "tf32"),
        ("--rollout-forcings", str(tmp_path / "future.nc")),
    ]:
        assert cmd[cmd.index(flag) + 1] == value
    assert plan["requested_backend"] == backend
    if worker == "c550":
        reference = plan["reference_environment"]
        train = subprocess.run(
            ["bash", str(ROOT / "scripts/train.sh"), "--platform", model, "--dry-run"],
            text=True,
            capture_output=True,
            check=True,
            cwd=tmp_path,
        )
        training = json.loads(train.stdout)["reference_environment"]
        assert training == reference
        assert reference["runtime"] == "MACA 3.8.1"
        assert reference["versions"] == {
            "torch": "2.10.0+metax3.8.1.0",
            "triton": "3.6.0+metax3.8.1.0",
        }
        assert reference["mounts"] == {"dependencies": "/inputs"}
        assert "environment_image" not in reference and "env" not in reference
    elif worker == "h100":
        assert "reference_environment" not in plan
    selection = plan["platform_selection"]
    ops = selection["requested_operators"]
    assert selection["actual_coverage"] == "unverified"
    if backend == "native":
        assert ops == []
    elif worker == "810e":
        assert ops == PTG_ROLLOUT
        assert "--np26-compat" in cmd
    else:
        helpers = {
            "c550": ["mul", "all", "abs", "eq", "ne", "ne_scalar"],
            "bw1101": ["mul", "all", "abs", "eq", "ne", "ne_scalar"],
            "s5000": ["mul", "all", "abs", "eq", "ne", "ne_scalar", "zero_"],
            "910c": ["mul", "all", "zero_", "isfinite"],
        }
        assert ops == PTG_CORE + helpers[worker]
    if ops:
        assert Path(selection["operator_config"]).samefile(
            ROOT / "configs/operators/policies/inference/graphcast_rollout.yaml"
        )
        assert selection["required_observed_operators"] == PTG_CORE + ["mul"]
        assert selection.get("historical_observed_operators", []) == (
            PTG_ROLLOUT if worker == "810e" else []
        )
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("model", ["C550", "BW1101", "810e", "910C", "S5000"])
def test_explicit_builtin_uses_same_release(tmp_path, model):
    auto = json.loads(launch(tmp_path, model).stdout)
    config = auto["platform_selection"]["operator_config"]
    manual = json.loads(launch(tmp_path, model, "--flaggems-config", config).stdout)
    assert manual["operator_release"] == auto["operator_release"]
    assert manual["platform_selection"] == auto["platform_selection"]
    assert manual["launch_command"] == auto["launch_command"]


def test_environment_mode_keeps_registered_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", " FlagGems ")
    plan = json.loads(launch(tmp_path, "910c").stdout)
    assert plan["operator_release"]["public_sources"]["key"] == "inference/910c"
    assert "--feedback-mul-2d" in plan["launch_command"]
    assert plan["environment"]["GRAPHCAST_STRICT_FLAGOS"] == "1"


def test_settings_only_matches_explicit_rollout(tmp_path):
    case_dir = tmp_path / "cases"
    case_dir.mkdir()
    case = case_dir / "weather.json"
    case.write_text(
        json.dumps(
            {"inputs": "inputs.nc", "rollout_forcings": "future.nc", "target_template": "target.nc"}
        )
    )
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps({"model": "810e", "inference_case": "cases/weather.json"}))
    base = ["bash", str(ROOT / "scripts/infer.sh"), "--settings", str(machine), "--dry-run"]

    def preview(*args):
        return json.loads(subprocess.check_output([*base, *args], text=True, cwd=case_dir))

    short = preview()
    assert short == preview("--platform", "810e", "--mode", "rollout", "--case", str(case))
    assert (
        short["mode"] == "rollout"
        and short["platform_selection"]["requested_operators"] == PTG_ROLLOUT
    )
    assert short["inputs"]["rollout_forcings"] == str(case_dir / "future.nc")
    alternate = case_dir / "one-step.json"
    alternate.write_text(
        json.dumps({"inputs": "in.nc", "forcings": "step.nc", "target_template": "t.nc"})
    )
    for flags in (
        ["--smoke"],
        ["in.nc", "template.nc", "f.nc"],
        ["--mode", "forecast"],
        ["--mode", "smoke"],
        ["--case", str(alternate)],
        ["--steps", "8"],
        ["--precision", "fp32"],
        ["--precision", "bf16"],
        ["--coverage-dir", "trace"],
    ):
        rejected = subprocess.run([*base, *flags], capture_output=True)
        assert rejected.returncode == 2, flags
    ambiguous = json.loads(case.read_text())
    ambiguous["forcings"] = "also.nc"
    case.write_text(json.dumps(ambiguous))
    assert subprocess.run(base, capture_output=True).returncode != 0


def test_rollout_errors_and_override(tmp_path):
    assert launch(tmp_path, "bw3000").returncode != 0
    config = tmp_path / "manual.json"
    config.write_text(json.dumps({"version": 3, "ops": ["mm"]}))
    proc = launch(tmp_path, "BW1101", "--flaggems-config", str(config))
    assert proc.returncode == 0, proc.stderr
    selected = json.loads(proc.stdout)["platform_selection"]
    assert selected["requested_operators"] == ["mm"]
    assert selected["operator_policy"] == "custom-config"


def test_ptg_seven_operator_control_keeps_same_worker_and_inputs(tmp_path):
    default = json.loads(launch(tmp_path, "810e").stdout)
    for file, expected in [
        ("810e_np26_inference.yaml", PTG_CORE),
        ("graphcast_rollout.yaml", PTG_ROLLOUT),
    ]:
        args = ("--flaggems-config", str(ROOT / "configs/operators/policies/inference" / file))
        control = json.loads(launch(tmp_path, "810e", *args).stdout)
        assert control["launch_command"] == default["launch_command"]
        assert control["inputs"] == default["inputs"]
        assert control["environment"]["GRAPHCAST_INFERENCE_SOURCE_PROFILE"] == "PPU-ZW810E"
        assert (
            control["operator_release"]["public_sources"]
            == default["operator_release"]["public_sources"]
        )
        selection = control["platform_selection"]
        assert selection["operator_policy"] == (
            "inference-comparison" if expected == PTG_CORE else "inference-default"
        )
        assert selection["requested_operators"] == expected
        assert selection["required_observed_operators"] == (
            PTG_CORE if expected == PTG_CORE else PTG_CORE + ["mul"]
        )
        assert selection.get("historical_observed_operators", []) == (
            [] if expected == PTG_CORE else PTG_ROLLOUT
        )

    custom = tmp_path / "810e_np26_inference.yaml"
    custom.write_text(json.dumps({"version": 3, "ops": ["cat"]}))
    plan = json.loads(launch(tmp_path, "810e", "--flaggems-config", str(custom)).stdout)
    assert plan["platform_selection"]["requested_operators"] == ["cat"]
    assert not plan["environment"]["GRAPHCAST_INFERENCE_SOURCE_PROFILE"]
    assert "public_sources" not in plan["operator_release"]
    assert "--np26-compat" not in plan["launch_command"]


def test_bw1101_family_requires_exact_model_for_rollout(tmp_path):
    bw = json.loads(launch(tmp_path, "BW1101").stdout)
    assert bw["environment"]["GRAPHCAST_BACKEND"] == "hygon"
    assert bw["environment"]["HIPBLASLT_ALLOW_TF32"] == "1"
    assert bw["platform_selection"]["runtime_quirks"]["amdgcn_use_buffer_ops"] == "0"
    assert launch(tmp_path, "hygon").returncode != 0


def test_registered_sources_records_live_file_and_sha256(tmp_path, monkeypatch):
    import hashlib
    import importlib.util
    import sys
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from inference import operator_sources as sources

    package = tmp_path / "installed/flag_gems"
    path = package / "ops/mul.py"
    path.parent.mkdir(parents=True)
    path.write_text("def mul(a, b):\n    return a * b\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location("source_test_mul", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    gems = SimpleNamespace(
        __file__=str(package / "__init__.py"),
        FULL_CONFIG_BY_FUNC={"mul": [("mul.Tensor", module.mul)]},
    )
    record = sources.registered_sources(gems, ["mul"])["mul"]["registered"][0]
    assert record["sha256"] == digest and record["schema"] == "mul.Tensor"
    assert record["path"] == "src/flag_gems/ops/mul.py"
    assert record["status"] == "resolved"
    # Local edits to a kernel file are recorded rather than blocking execution.
    path.write_text(path.read_text() + "# local edit\n")
    updated = sources.registered_sources(gems, ["mul"])["mul"]["registered"][0]
    assert updated["sha256"] != digest and updated["status"] == "resolved"


@pytest.mark.parametrize(
    "model,peak",
    [
        ("C550", 132.49),
        ("BW1101", 170.3936),
        ("910C", 182.565),
        ("S5000", 224.07),
        ("810e", 59.81),
        ("H100", 480.61),
    ],
)
def test_retest_plans_pair_inputs_and_pass_peak(tmp_path, model, peak):
    root = tmp_path / "coverage"
    proc = launch(tmp_path, model, "--mode", "coverage", "--output-dir", str(root))
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["mode"] == "coverage"
    assert not root.exists()
    timed = json.loads(launch(tmp_path, model).stdout)
    assert (
        plan["operator_release"]["selection_sha256"]
        == timed["operator_release"]["selection_sha256"]
    )
    assert plan["platform_selection"]["operators"] == timed["platform_selection"]["operators"]
    assert "--coverage-dir" not in timed["launch_command"]
    if model == "H100":
        assert "native_control" not in plan and plan["requested_backend"] == "native"
        routes = {"native": plan}
    else:
        routes = {"native": plan["native_control"], "flaggems": plan}
    for backend, route in routes.items():
        assert route["requested_backend"] == backend
        assert route["platform_selection"]["actual_coverage"] == "unverified"
        assert route["inputs"] == timed["inputs"]
        assert route["rollout_execution"] == timed["rollout_execution"]
        env = route["environment"]
        assert env.get("HIPBLASLT_ALLOW_TF32") == ("1" if model == "BW1101" else None)
        assert env.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == (
            "0" if model == "C550" and backend == "native" else None
        )
        cmd = route["launch_command"]
        assert float(cmd[cmd.index("--peak-tflops-per-device") + 1]) == peak
        for option, name in (
            ("--coverage-dir", "trace"),
            ("--output", "prediction.nc"),
            ("--report", "report.json"),
        ):
            assert cmd[cmd.index(option) + 1] == str(root / backend / name)
        assert ("--np26-compat" in cmd) == (model == "810e" and backend == "flaggems")
    native = routes["native"]
    assert native.get("reference_environment") == plan.get("reference_environment")
    if model == "S5000":
        capture = plan["reference_environment"]
        assert capture["env"] == {
            "FLAGTREE_BACKEND": "mthreads",
            "LD_PRELOAD": "/mupti/libmupti.so.1.0",
        }
        assert capture["mounts"] == {"dependencies": "/deps", "mupti": "/mupti"}
        assert "mupti" not in timed["reference_environment"]["mounts"]
        assert "LD_PRELOAD" not in timed["reference_environment"]["env"]
    else:
        assert native.get("reference_environment") == timed.get("reference_environment")
    assert not native["environment"]["GRAPHCAST_ROLLOUT_FUSIONS"]
    assert native["environment"]["GRAPHCAST_FUSE_POST_LAYER_NORM_RESIDUAL"] == "0"
    if model == "BW1101":
        route = plan["rollout_execution"]
        assert route["grid2mesh_edge_chunk_size"] == route["mesh2grid_edge_chunk_size"] == 524288
        assert route["index_add_execution"] == "prevalidated-static"


def test_coverage_uses_the_registered_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHCAST_FLAGOS_MODE", "off")
    plan = json.loads(launch(tmp_path, "C550", "--mode", "coverage").stdout)
    assert plan["requested_backend"] == "flaggems"
    assert plan["native_control"]["requested_backend"] == "native"
    for model, backend in (("C550", "native"), ("H100", "flaggems")):
        assert launch(tmp_path, model, "--mode", "coverage", "--backend", backend).returncode == 2
