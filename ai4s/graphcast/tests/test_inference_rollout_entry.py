"""Test the public rollout entry without importing any accelerator runtime."""
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PTG_CORE = ["addmm", "cat", "native_layer_norm", "index_add_", "silu", "index", "add"]
PTG_ROLLOUT = PTG_CORE + ["copy_", "fill_scalar_", "mul", "abs", "eq", "ne_scalar", "all", "zero_"]


@pytest.mark.parametrize("model,extra,published", [
    ("S5000", [], True), ("910C", [], True), ("C550", [], True), ("BW1101", [], True),
    ("810e", [], True), ("H100", [], False), ("C550", ["--backend", "native"], False),
    ("C550", ["--steps", "1"], False), ("C550", ["--precision", "bf16"], False),
    ("810e", ["--flaggems-config", str(ROOT / "configs/flaggems/inference/810e_np26_inference.yaml")], False),
])
def test_historical_reference_attached_to_applicable_rollouts(tmp_path, model, extra, published):
    result = launch(tmp_path, model, *extra)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert ("historical_operator_reference" in plan) == published
    if published:
        history = plan["historical_operator_reference"]
        assert history["documents"]["performance"]["url"].endswith("performance-20261021.md")
        assert history["historical_coverage"]["core_operators"] == PTG_CORE


def launch(tmp_path, model, *extra):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(dict(inputs="inputs.nc", rollout_forcings="future.nc",
                                    target_template="template.nc")))
    return subprocess.run(
        ["bash", str(ROOT / "scripts/infer.sh"), "--platform", model, "--mode", "rollout",
         "--case", str(case), "--dry-run", *extra], text=True, capture_output=True, cwd=tmp_path)


@pytest.mark.parametrize("model,worker,backend", [
    ("H100", "h100", "native"), ("C550", "c550", "flaggems"), ("BW1101", "bw1101", "flaggems"),
    ("910C", "910c", "flaggems"), ("810e", "810e", "flaggems"), ("S5000", "s5000", "flaggems")])
def test_public_rollout(tmp_path, model, worker, backend):
    proc = launch(tmp_path, model)
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    cmd = plan["launch_command"]
    assert cmd[1].endswith("/run_operational_40step_inference.py")
    for flag, value in [("--platform", worker), ("--steps", "40"), ("--step-hours", "6"), ("--warmup-calls", "3"),
                        ("--precision", "tf32"), ("--rollout-forcings", str(tmp_path / "future.nc"))]:
        assert cmd[cmd.index(flag) + 1] == value
    assert plan["requested_backend"] == backend
    selection = plan["platform_selection"]
    ops = selection["requested_operators"]
    assert selection["actual_coverage"] == "unverified"
    if backend == "native":
        assert ops == []
    elif worker == "810e":
        assert ops == PTG_ROLLOUT
        assert all(selection["operator_sources"][op]["reference"] == "810e-source-rows" for op in ops)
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
        assert Path(selection["operator_config"]).samefile(ROOT / "configs/operators/policies/inference/graphcast_rollout.yaml")
        assert selection["required_observed_operators"] == PTG_CORE + ["mul"]
        assert selection.get("historical_observed_operators", []) == (PTG_ROLLOUT if worker == "810e" else [])
        sources = selection["operator_sources"]
        assert set(sources) == set(ops)
        catalog = json.loads((ROOT / "configs/flaggems/sources/inference_sources.json").read_text())
        profile = selection["model"]
        pinned = set(catalog["rollout_bindings"][profile])
        pending = set(catalog["unresolved"].get(profile, {}))
        assert pinned.isdisjoint(pending)
        assert (pinned | pending | set(catalog["implementation_files"].get(profile, {}))) <= set(ops)
        assert {op for op in ops if sources[op]["status"] == "pinned"} == pinned
        assert all(sources[op]["status"] == "resolve_at_runtime" for op in set(ops) - pinned)
    assert not (tmp_path / "outputs").exists()


def test_settings_only_matches_explicit_rollout(tmp_path):
    case_dir = tmp_path / "cases"
    case_dir.mkdir()
    case = case_dir / "weather.json"
    case.write_text(json.dumps(dict(inputs="inputs.nc", rollout_forcings="future.nc", target_template="target.nc")))
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps(dict(model="810e", inference_case="cases/weather.json")))
    base = ["bash", str(ROOT / "scripts/infer.sh"), "--settings", str(machine), "--dry-run"]

    def preview(*args):
        return json.loads(subprocess.check_output([*base, *args], text=True, cwd=case_dir))

    short = preview()
    assert short == preview("--platform", "810e", "--mode", "rollout", "--case", str(case))
    assert short["mode"] == "rollout" and short["platform_selection"]["requested_operators"] == PTG_ROLLOUT
    assert short["inputs"]["rollout_forcings"] == str(case_dir / "future.nc")
    assert preview("--smoke")["mode"] == "smoke"
    assert preview("in.nc", "template.nc", "f.nc")["mode"] == "forecast"
    alternate = case_dir / "one-step.json"
    alternate.write_text(json.dumps(dict(inputs="in.nc", forcings="step.nc", target_template="t.nc")))
    assert preview("--case", str(alternate))["inputs"]["forcings"] == str(case_dir / "step.nc")
    for flags in (["--mode", "forecast"], ["--mode", "rollout", "--case", str(alternate)]):
        assert subprocess.run([*base, *flags], capture_output=True).returncode != 0
    ambiguous = json.loads(case.read_text())
    ambiguous["forcings"] = "also.nc"
    case.write_text(json.dumps(ambiguous))
    assert subprocess.run(base, capture_output=True).returncode != 0


def test_rollout_errors_and_override(tmp_path):
    for model, extra in [("bw3000", ()), ("BW1101", ("--steps", "0"))]:
        assert launch(tmp_path, model, *extra).returncode != 0
    config = tmp_path / "manual.json"
    config.write_text(json.dumps({"version": 2, "ops": ["mm"]}))
    proc = launch(tmp_path, "BW1101", "--flaggems-config", str(config), "--steps", "2")
    assert proc.returncode == 0, proc.stderr
    selected = json.loads(proc.stdout)["platform_selection"]
    assert selected["requested_operators"] == ["mm"]
    assert selected["operator_policy"] == "custom-config"
    assert selected["operator_sources"]["mm"]["status"] == "resolve_at_runtime"


@pytest.mark.parametrize("model", ["h100", "c550", "bw1101", "810e", "s5000", "910c"])
def test_explicit_fp32_rollout_uses_its_own_reference_selection(tmp_path, model):
    proc = launch(tmp_path, model, "--precision", "fp32")
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    cmd = plan["launch_command"]
    assert cmd[cmd.index("--precision") + 1] == plan["requested_precision"] == "fp32"
    assert "--peak-tflops-per-device" not in cmd
    assert "historical_operator_reference" not in plan
    release = plan["operator_release"]
    lock = json.loads((ROOT / release["reference_lock"]).read_text())
    assert release["selection_sha256"] == lock["selections"]["rollout/fp32"]
    if model == "810e":
        assert "addmm" not in plan["platform_selection"]["requested_operators"]
        assert "--np26-compat" not in cmd


def test_ptg_seven_operator_control_keeps_same_worker_and_inputs(tmp_path):
    default = json.loads(launch(tmp_path, "810e").stdout)
    for file, expected in [("810e_np26_inference.yaml", PTG_CORE), ("810e_rollout.yaml", PTG_ROLLOUT)]:
        args = ("--flaggems-config", str(ROOT / "configs/flaggems" / file))
        control = json.loads(launch(tmp_path, "810e", *args).stdout)
        assert control["launch_command"] == default["launch_command"]
        assert control["inputs"] == default["inputs"]
        assert control["environment"]["GRAPHCAST_INFERENCE_SOURCE_PROFILE"] == "PPU-ZW810E"
        selection = control["platform_selection"]
        assert selection["requested_operators"] == expected
        assert selection["required_observed_operators"] == (PTG_CORE if expected == PTG_CORE else PTG_CORE + ["mul"])
        assert selection.get("historical_observed_operators", []) == ([] if expected == PTG_CORE else PTG_ROLLOUT)
        assert all(selection["operator_sources"][op]["reference"] == "810e-source-rows" for op in expected)

    custom = tmp_path / "810e_np26_inference.yaml"
    custom.write_text(json.dumps({"version": 2, "ops": ["cat"]}))
    plan = json.loads(launch(tmp_path, "810e", "--flaggems-config", str(custom)).stdout)
    assert plan["platform_selection"]["requested_operators"] == ["cat"]
    assert not plan["environment"]["GRAPHCAST_INFERENCE_SOURCE_PROFILE"]
    assert "--np26-compat" not in plan["launch_command"]


def test_910c_mul_reference_and_bw1101_identity(tmp_path):
    plan = json.loads(launch(tmp_path, "910c").stdout)
    record = plan["platform_selection"]["operator_sources"]["mul"]
    assert record["kind"] == "official" and record["status"] == "pinned"
    assert record["commit"] == "367d19367880eaf8843449abe11db4cfb7d47e03"
    assert len(record["sha256"]) == 64 and record["url"].endswith("/_ascend/ops/mul.py")
    bw = json.loads(launch(tmp_path, "BW1101").stdout)
    assert bw["environment"]["GRAPHCAST_BACKEND"] == "hygon"
    assert bw["platform_selection"]["operator_sources"]["addmm"]["kind"] == "project_fork"
    assert launch(tmp_path, "hygon").returncode != 0  # family does not identify a chip


def test_c550_snapshot_and_ascend_adapter_sources(tmp_path):
    c550 = json.loads(launch(tmp_path, "C550").stdout)["platform_selection"]["operator_sources"]
    assert c550["addmm"]["kind"] == "run_snapshot"
    assert c550["addmm"]["sha256"] == "f5e80dd32c199d93ac1dfbfccb23ce4f641434be9c78271d862b59a0b08b317c"
    assert c550["native_layer_norm"]["path"].endswith("/ops/native_layer_norm.py")
    assert c550["native_layer_norm"]["implementation_files"][0]["path"].endswith("/ops/layernorm.py")
    index = json.loads(launch(tmp_path, "910C").stdout)["platform_selection"]["operator_sources"]["index"]
    assert index["status"] == "pinned"
    assert index["kind"] == "graphcast_adapter"
    assert index["path"] == "src/graphcast_compat/backend.py"
    assert index["implementation_files"][0]["path"].endswith("/_ascend/ops/index.py")


def test_registered_file_identity_survives_relocation_and_rejects_drift(tmp_path, monkeypatch):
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
    rel = "src/flag_gems/ops/mul.py"
    reference = {"kind": "official", "repository": "https://example.org/team/gems",
                 "commit": "a" * 40, "files": {rel: digest}}
    monkeypatch.setattr(sources, "catalog", lambda: {
        "references": {"fixture": reference}, "rollout_bindings": {"chip": {"mul": ["fixture", rel]}},
        "unresolved": {}})
    spec = importlib.util.spec_from_file_location("source_test_mul", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    gems = SimpleNamespace(__file__=str(package / "__init__.py"),
                           FULL_CONFIG_BY_FUNC={"mul": [("mul.Tensor", module.mul)]})
    record = sources.registered_sources(gems, ["mul"], profile="chip")["mul"]["registered"][0]
    assert record["sha256"] == digest and record["schema"] == "mul.Tensor"
    assert record["matches"][0]["url"].endswith(rel)
    implementation = package / "ops/shared.py"
    implementation.write_text("def shared(): pass\n")
    shared = "src/flag_gems/ops/shared.py"
    reference["files"][shared] = hashlib.sha256(implementation.read_bytes()).hexdigest()
    data = sources.catalog()
    data["implementation_files"] = {"chip": {"mul": [["fixture", shared]]}}
    monkeypatch.setattr(sources, "catalog", lambda: data)
    verified = sources.registered_sources(gems, ["mul"], profile="chip")["mul"]
    assert verified["verified_implementation_files"] == [shared]
    implementation.write_text("def shared(): return 1\n")
    with pytest.raises(ValueError, match="mul: implementation file differs"):
        sources.registered_sources(gems, ["mul"], profile="chip")
    implementation.unlink()
    with pytest.raises(ValueError, match="mul: implementation file differs"):
        sources.registered_sources(gems, ["mul"], profile="chip")
    # A project wrapper can copy upstream module/name attributes via wraps.
    # Its executing code file must not acquire the upstream pin.
    from functools import wraps
    @wraps(module.mul)
    def wrapped(a, b):
        return module.mul(a, b)
    gems.FULL_CONFIG_BY_FUNC["mul"] = [("mul.Tensor", wrapped)]
    with pytest.raises(ValueError, match="registered source differs"):
        sources.registered_sources(gems, ["mul"], profile="chip")
    gems.FULL_CONFIG_BY_FUNC["mul"] = [("mul.Tensor", module.mul)]
    path.write_text(path.read_text() + "# changed\n")
    with pytest.raises(ValueError, match="mul: registered source differs"):
        sources.registered_sources(gems, ["mul"], profile="chip")
    assert sources.registered_sources(gems, ["mul"])["mul"]["registered"][0]["status"] == "unmatched_source"
    gems.FULL_CONFIG_BY_FUNC.clear()
    with pytest.raises(ValueError, match="mul: registered source differs"):
        sources.registered_sources(gems, ["mul"], profile="chip")


@pytest.mark.parametrize("model,peak", [("C550",132.49), ("BW1101",170.3936), ("910C",182.565),
                                         ("S5000",224.07), ("810e",59.81), ("H100",495)])
def test_retest_plans_pair_inputs_and_pass_peak(tmp_path, model, peak):
    plans = {}
    for backend in ("native", "flaggems"):
        proc = launch(tmp_path, model, "--backend", backend, "--coverage-dir", str(tmp_path / backend))
        assert proc.returncode == 0, proc.stderr
        plans[backend] = json.loads(proc.stdout)
        cmd = plans[backend]["launch_command"]
        assert float(cmd[cmd.index("--peak-tflops-per-device") + 1]) == peak
        assert cmd[cmd.index("--coverage-dir") + 1] == str(tmp_path / backend)
        assert ("--np26-compat" in cmd) == (model == "810e" and backend == "flaggems")
    assert plans["native"]["inputs"] == plans["flaggems"]["inputs"]


def test_peak_override_is_precision_specific(tmp_path):
    assert "--peak-tflops-per-device" not in json.loads(launch(tmp_path, "810e", "--precision", "fp32").stdout)["launch_command"]
    for peak in ("nan","inf","0","-5"):
        assert launch(tmp_path, "810e", "--peak-tflops-per-device", peak).returncode != 0
    cmd = json.loads(launch(tmp_path, "810e", "--precision", "fp32", "--peak-tflops-per-device", "11").stdout)["launch_command"]
    assert float(cmd[cmd.index("--peak-tflops-per-device")+1]) == 11


@pytest.mark.parametrize("model", ["S5000", "C550", "910C", "BW1101", "810e"])
def test_rollout_pinned_operator_files_have_repository_sources(tmp_path, model):
    response = launch(tmp_path, model)
    assert response.returncode == 0, response.stderr
    rows = json.loads(response.stdout)["platform_selection"]["operator_sources"]
    for op, binding in rows.items():
        pins = list(binding.get("implementation_files", ()))
        if binding["status"] == "pinned":
            pins.append(binding)
        else:
            assert (model, op) == ("910C", "index") and pins
        for pin in pins:
            assert any(
                copy.get("url") and len(copy["commit"]) == 40
                and "/blob/" + copy["commit"] + "/" in copy["url"]
                and copy["sha256"] == pin["sha256"] and copy["path"] == pin["path"]
                for copy in (pin, *pin.get("identical_reference_files", ()))
            ), (model, op, pin["path"])


@pytest.mark.parametrize("model", ["C550", "BW1101", "810e", "S5000", "910C"])
def test_common_inference_pins_only_the_requested_subset(tmp_path, model):
    rollout = json.loads(launch(tmp_path, model).stdout)
    full = rollout["platform_selection"]["operator_sources"]
    for args in (["--smoke"], ["a.nc", "b.nc", "c.nc"],
                 ["--case", "case.json", "--precision", "fp32"]):
        plan = json.loads(subprocess.check_output(
            ["bash", str(ROOT / "scripts/infer.sh"), "--platform", model, "--dry-run", *args],
            cwd=tmp_path, text=True))
        selected = plan["platform_selection"]
        assert plan["environment"]["GRAPHCAST_INFERENCE_SOURCE_PROFILE"] == selected["model"]
        assert not plan["environment"]["GRAPHCAST_INFERENCE_HISTORICAL_REFERENCE"]
        assert not {"--np26-compat", "--feedback-mul-2d"}.intersection(plan["launch_command"])
        assert selected["operator_sources"] == {op: full[op] for op in selected["requested_operators"]}
        assert not plan["operator_release"]["source"]["unresolved_operators"]
        assert ("addmm" in selected["requested_operators"]) == (model != "810e")
