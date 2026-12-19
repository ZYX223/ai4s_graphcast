"""Synthetic trace contracts plus a real CPU collector smoke; no GPU benchmark."""

import copy
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from graphcast_compat import operator_coverage as coverage  # noqa: E402
from graphcast_compat.inference_coverage import InferenceCoverage, JITLaunchObserver  # noqa: E402


def event(name, ts, dur, *, cat="cpu_op", pid=1, tid=1, **args):
    return {
        "name": name,
        "ts": ts,
        "dur": dur,
        "ph": "X",
        "cat": cat,
        "pid": pid,
        "tid": tid,
        "args": args,
    }


def trace(*, gems=False, unknown=True):
    events = [
        event(coverage.WINDOW, 0, 1000, cat="user_annotation"),
        event("aten::linear", 10, 80),
        event("aten::addmm", 15, 70, **{"External id": 4, "Input Dims": [[2, 4]]}),
        event("cudaLaunchKernel", 30, 5, cat="cuda_runtime", correlation=9),
        event(
            "gems_addmm" if gems else "cublas_gemm",
            40,
            20,
            cat="kernel",
            pid=0,
            tid=7,
            device=0,
            correlation=9,
        ),
        event("Memcpy HtoD", 90, 5, cat="gpu_memcpy", device=0),
        event("aten::view", 100, 1),
    ]
    if gems:
        events.append(event(coverage.MARKER + "proof", 20, 30, cat="user_annotation"))
    if unknown:
        events.append(event("unlinked_device_kernel", 110, 5, cat="kernel", pid=0, tid=7, device=0))
    return {"traceEvents": events}


def metadata(mode="native"):
    return {
        "rank": 0,
        "jit_launch_evidence": {
            "proof": {
                "provider": "flaggems",
                "kernel_function": "gems_addmm",
                "source_sha256": "a" * 64,
                "evidence_kind": "source_attested_jit_launch",
            }
        },
        "contract": dict.fromkeys(coverage.CONTRACT_KEYS, "same"),
        "mode": mode,
        "runtime": {},
        "device_type": "cuda",
        "execution": "eager",
        "schema": "graphcast.inference_coverage_capture.v1",
        "collection_finished": True,
        "model_finite": True,
        "performance_eligible": False,
        "trace_file": "trace.json",
    }


def capture_dir(path, *, mode="native", payload=None, meta=None):
    path.mkdir()
    (path / "trace.json").write_text(json.dumps(payload or trace(gems=mode == "flagos")))
    record = meta or metadata(mode)
    record["trace_sha256"] = coverage.sha256(path / "trace.json")
    (path / "capture.json").write_text(json.dumps(record))
    return path


def test_kernel_attribution_is_innermost_and_counted_once():
    rows, audit = coverage.parse_trace(trace(gems=True), metadata("flagos"))
    assert audit["device_capture_usable"]
    assert len(rows) == 2
    assert rows[0]["operator_id"] == "aten::addmm"
    assert rows[0]["provider"] == "flaggems"
    assert rows[1]["operator_kind"] == "unattributed"
    assert rows[1]["provider"] == "unknown"
    table, total = coverage.aggregate(rows)
    assert total == 25
    assert sorted(r["kernel_time_percent_raw"] for r in table) == [20, 80]
    assert not any(r["operator_id"] in {"aten::linear", "aten::view"} for r in rows)


@pytest.mark.parametrize(
    "kind", ["source_attested_jit_launch", "source_attested_cached_jit_launch"]
)
def test_direct_jit_launch_keeps_its_own_identity_without_inventing_aten_coverage(kind):
    data = trace(gems=True, unknown=False)
    meta = metadata("flagos")
    proof = meta["jit_launch_evidence"]["proof"]
    proof["evidence_kind"] = kind
    # One kernel can run inside addmm and directly from a fused model path.
    data["traceEvents"] += [
        event(coverage.MARKER + "proof", 180, 32, cat="user_annotation"),
        event("cudaLaunchKernel", 190, 5, cat="cuda_runtime", correlation=10),
        event("gems_addmm", 210, 20, cat="kernel", pid=0, tid=7, device=0, correlation=10),
    ]
    rows, _ = coverage.parse_trace(data, meta)
    assert [(r["operator_kind"], r["operator_id"]) for r in rows] == [
        ("aten", "aten::addmm"),
        ("triton", "kernel::gems_addmm"),
    ]
    summary, _ = coverage.compare(rows[:1], rows[1:])
    assert summary["covered_type_count"] == 0
    del proof["source_sha256"]
    rows, _ = coverage.parse_trace(data, meta)
    assert rows[1]["operator_kind"] == "unattributed"


def test_no_provider_from_kernel_name_or_unverified_wrapper():
    data = trace(gems=True)
    data["traceEvents"] = [
        e for e in data["traceEvents"] if not e["name"].startswith(coverage.MARKER)
    ]
    rows, _ = coverage.parse_trace(data, metadata("flagos"))
    assert rows[0]["provider"] == "unknown"


def test_device_mirror_of_window_is_not_a_second_window_or_kernel():
    data = trace()
    data["traceEvents"].append(
        event(coverage.WINDOW, 40, 20, cat="gpu_user_annotation", pid=0, tid=7, device=0)
    )
    data["traceEvents"][3]["cat"] = "privateuse1_runtime"
    rows, audit = coverage.parse_trace(data, metadata())
    assert audit["device_capture_usable"]
    assert len(rows) == 2
    assert rows[0]["operator_id"] == "aten::addmm"


def test_ascend_hardware_flow_not_overlap_analysis():
    data = [
        event(coverage.WINDOW, "1000.0", 1000),
        event("aten::add", "1010.0", 100),
        {"ph": "M", "name": "process_name", "pid": 8, "args": {"name": "Ascend Hardware"}},
        {"ph": "M", "name": "process_labels", "pid": 8, "args": {"labels": "NPU 8"}},
        {
            "ph": "s",
            "cat": "async_npu",
            "name": "torch_to_npu",
            "id": 42,
            "pid": 1,
            "tid": 1,
            "ts": "1020.0",
        },
        {
            "ph": "f",
            "cat": "async_npu",
            "name": "torch_to_npu",
            "id": 42,
            "pid": 8,
            "tid": 43,
            "ts": "1040.0",
        },
        event("aclnnAdd", "1040.0", 3, cat="", pid=8, tid=43, **{"Task Type": "KERNEL_AIVEC"}),
        event("Computing", "1040.0", 3, cat="", pid=9, tid=2),
    ]
    rows, audit = coverage.parse_trace(data, metadata())
    assert audit["device_capture_usable"]
    assert len(rows) == 1
    assert rows[0]["operator_id"] == "aten::add"
    assert rows[0]["duration_us"] == 3
    assert rows[0]["device"] == "NPU 8"
    assert data[6]["cat"] == ""  # Raw event not mutated.


@pytest.mark.parametrize("mode", ["native", "flagos"])
def test_ascend_collector_keeps_only_its_own_new_database(tmp_path, monkeypatch, mode):
    from graphcast_compat import inference_coverage

    model = tmp_path / "model"
    model.mkdir(mode=0o555)
    monkeypatch.chdir(model)
    collector = InferenceCoverage(
        tmp_path / mode / "trace", device_type="npu", contract={}, mode=mode, runtime={}
    )
    db = Path("export_only_prof_dir") / f"host_{os.getpid()}_2_ascend_pt/PROF_1/msprof_1.db"

    def export(path):
        assert Path.cwd() == collector.directory
        db.parent.mkdir(parents=True)
        with sqlite3.connect(db) as con:
            for table in ("TASK", "COMPUTE_TASK_INFO", "SESSION_TIME_INFO", "STRING_IDS"):
                con.execute(f"CREATE TABLE {table} AS SELECT 1")
        Path(path).write_text("[]")

    profiler = SimpleNamespace(start=lambda: None, stop=lambda: None, export_chrome_trace=export)
    monkeypatch.setattr(inference_coverage, "device_profiler", lambda *a, **kw: profiler)
    with collector:
        assert Path.cwd() == collector.directory
    assert Path.cwd() == model and not list(model.iterdir())
    collector.finalize(passed=True)
    manifest = json.loads((collector.directory / "capture.json").read_text())
    if mode == "native":
        assert "msprof_sha256" not in manifest
        return
    assert (
        coverage.sha256(collector.directory / "msprof.db")
        == manifest["msprof_sha256"]
        == coverage.sha256(collector.directory / db)
    )


def test_ascend_profiler_failure_restores_cwd(tmp_path, monkeypatch):
    from graphcast_compat import inference_coverage

    def fail(*args, **kwargs):
        raise RuntimeError("NPU profiler unavailable")

    monkeypatch.setattr(inference_coverage, "device_profiler", fail)
    original = Path.cwd()
    with pytest.raises(RuntimeError, match="NPU profiler unavailable"):
        with InferenceCoverage(
            tmp_path / "trace", device_type="npu", contract={}, mode="flagos", runtime={}
        ):
            pytest.fail("unexpected capture")
    assert Path.cwd() == original


def test_ascend_mixed_task_requires_matching_cann_and_jit_evidence(tmp_path):
    meta = metadata("flagos")
    meta["device_type"] = "npu"
    proof = meta["jit_launch_evidence"]["proof"]
    proof["kernel_function"] = "addmm_grouped_kernel"
    data = [
        event(coverage.WINDOW, 0, 120),
        event("aten::addmm", 5, 55),
        event(coverage.MARKER + "proof", 10, 40),
        event("addmm_grouped_kernel", 15, 25),
        event("Enqueue@addmm_grouped_kernel", 17, 9, cat="enqueue", correlation_id=123),
        event("Dequeue@addmm_grouped_kernel", 70, 10, cat="dequeue", tid=2, correlation_id=123),
        {"ph": "M", "name": "process_name", "pid": 8, "args": {"name": "Ascend Hardware"}},
        {"ph": "M", "name": "process_labels", "pid": 8, "args": {"labels": "NPU 0"}},
        event(
            "MIX_AIC",
            90,
            5,
            cat="",
            pid=8,
            tid=46,
            **{
                "Task Type": "MIX_AIC",
                "Physic Stream Id": 46,
                "Task Id": 2372,
                "Model Id": 0,
            },
        ),
    ]
    db = tmp_path / "msprof.db"
    with sqlite3.connect(db) as con:
        con.executescript("""
            CREATE TABLE TASK(startNs,endNs,deviceId,streamId,taskId,modelId,connectionId,globalTaskId,taskType);
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId,name);
            CREATE TABLE STRING_IDS(id,value);
            CREATE TABLE CANN_API(connectionId,startNs,endNs,globalTid);
            INSERT INTO TASK VALUES(89000,97000,0,46,2372,0,42,3,7);
            INSERT INTO COMPUTE_TASK_INFO VALUES(3,8);
            INSERT INTO STRING_IDS VALUES(7,'KERNEL_MIX_AIC'),(8,'addmm_grouped_kernel');
            INSERT INTO CANN_API VALUES(42,71000,74000,4294967298);
        """)
    meta["msprof_sha256"] = coverage.sha256(db)
    directory = capture_dir(tmp_path / "trace", payload=data, meta=meta)
    db = db.rename(directory / db.name)
    _, rows, audit = coverage.load_capture(directory)
    assert audit["device_capture_usable"] and audit["cann_linked_addmm_events"] == 1
    assert [(r["operator_id"], r["provider"]) for r in rows] == [("aten::addmm", "flaggems")]
    assert not coverage.parse_trace(data, meta)[1]["device_capture_usable"]
    proof["kernel_function"] = "other"
    assert not coverage.parse_trace(data, meta, msprof=db)[1]["device_capture_usable"]
    proof["kernel_function"] = "addmm_grouped_kernel"
    data[-1]["args"]["Task Id"] += 1
    assert not coverage.parse_trace(data, meta, msprof=db)[1]["device_capture_usable"]
    db.write_bytes(b"another capture")
    with pytest.raises(ValueError, match="database SHA256"):
        coverage.load_capture(directory)


def test_ascend_index_add_requires_inplace_kernel_and_matching_counts():
    native = [{"operator_id": "aten::index_add", "kernel_name": "out_of_place"}]
    flagos = [{"operator_id": "aten::index_add_", "provider": "flaggems"}]
    coverage.ascend.align_index_add(native, flagos)
    assert native[0]["operator_id"] == "aten::index_add"
    native[0]["kernel_name"] = coverage.ascend.INPLACE
    coverage.ascend.align_index_add(native, flagos * 2)
    assert native[0]["operator_id"] == "aten::index_add"
    coverage.ascend.align_index_add(native, flagos)
    assert native[0]["operator_id"] == "aten::index_add_"


def test_external_id_fallback_recovers_api_not_fictitious_provenance():
    data = trace(gems=True)
    kernel = data["traceEvents"][4]
    kernel["args"] = {"device": 0, "External id": 4}
    rows, _ = coverage.parse_trace(data, metadata("flagos"))
    assert rows[0]["operator_id"] == "aten::addmm"
    assert rows[0]["provider"] == "unknown"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("aten.add.Tensor", "aten::add"),
        ("aten::add_", "aten::add_"),
        ("aten.index_add_.default", "aten::index_add_"),
    ],
)
def test_aten_normalization_preserves_inplace(name, expected):
    assert coverage.normalize_aten(name) == expected


def test_kernel_normalization_preserves_compile_suffixes():
    assert coverage.normalize_kernel("silu_and_mul_kernel_kernel_rank_1") == "silu_and_mul_kernel"
    assert coverage.normalize_kernel("fused_0") != coverage.normalize_kernel("fused_1")


def test_partial_and_unknown_are_not_full_takeover():
    native, _ = coverage.parse_trace(trace(), metadata())
    gems, _ = coverage.parse_trace(trace(gems=True), metadata("flagos"))
    gems.append(dict(gems[0], provider="unknown", evidence=""))
    summary, details = coverage.compare(native, gems)
    assert summary["denominator_count"] == 2
    assert summary["coverage_percent"] == summary["presence_coverage_percent"] == 50
    assert summary["full_coverage_percent"] == 0
    assert summary["partial_type_count"] == 1
    assert summary["undetermined_type_count"] == 1
    assert details[0]["status"] == "partial"
    assert summary["core_target_hits"] == 1


def test_call_counts_do_not_weight_type_coverage():
    native, _ = coverage.parse_trace(trace(), metadata())
    gems, _ = coverage.parse_trace(trace(gems=True), metadata("flagos"))
    assert coverage.compare(native * 20, gems * 30)[0]["coverage_percent"] == 50


@pytest.mark.parametrize("duration", [None, -1, float("nan")])
def test_missing_invalid_time_is_not_zero(duration):
    data = trace()
    data["traceEvents"][4]["dur"] = duration
    rows, _ = coverage.parse_trace(data, metadata())
    table, total = coverage.aggregate(rows)
    assert total is None
    assert all(r["kernel_time_percent(%)"] == "unavailable" for r in table)


@pytest.mark.parametrize(
    "defect", ["no_kernels", "unknown_category", "missing_name", "crossing", "multidevice"]
)
def test_incomplete_device_capture_cannot_be_formal(defect):
    data = trace()
    if defect == "no_kernels":
        data["traceEvents"] = [e for e in data["traceEvents"] if e["cat"] != "kernel"]
    elif defect == "unknown_category":
        data["traceEvents"][4]["cat"] = "vendor_unrecognized"
    elif defect == "missing_name":
        data["traceEvents"][4]["name"] = ""
    elif defect == "multidevice":
        data["traceEvents"][-1]["args"]["device"] = 1
    else:
        data["traceEvents"][4]["dur"] = 2000
    _, audit = coverage.parse_trace(data, metadata())
    assert not audit["device_capture_usable"]


def test_report_cli_does_not_require_torch_or_site_packages(tmp_path):
    a = capture_dir(tmp_path / "native")
    b = capture_dir(tmp_path / "flagos", mode="flagos")
    out = tmp_path / "summary"
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(ROOT / "tools/inference_coverage/summarize.py"),
            "--native",
            str(a),
            "--flagos",
            str(b),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["coverage_percent"] == 50
    assert {p.name for p in out.iterdir()} == {
        "native_operator_list.csv",
        "flagos_operator_list.csv",
        "coverage_mapping.csv",
        "fusion_mapping.json",
        "coverage_summary.json",
    }
    saved = json.loads((out / "coverage_summary.json").read_text())
    assert saved["performance_eligible"] is False
    assert saved["acceptance_status"].startswith("pending")
    with pytest.raises(FileExistsError):
        coverage.build_report(a, b, out)


@pytest.mark.parametrize(
    "field",
    [
        "steps",
        "precision",
        "source_sha256",
        "execution_profile",
        "inputs",
        "device",
        "torch_version",
        "gather_backend",
        "record_shapes",
    ],
)
def test_pair_contract_cannot_mix_different_workloads(tmp_path, field):
    a = capture_dir(tmp_path / "a")
    record = metadata("flagos")
    record["contract"][field] = "different"
    b = capture_dir(tmp_path / "b", mode="flagos", meta=record)
    with pytest.raises(ValueError, match="contract"):
        coverage.build_report(a, b, tmp_path / "out")


def test_tampered_trace_fails_before_report(tmp_path):
    a = capture_dir(tmp_path / "a")
    (a / "trace.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA256"):
        coverage.load_capture(a)


def test_fusion_union_does_not_double_count_kernel_and_original():
    native, _ = coverage.parse_trace(trace(), metadata())
    gems, _ = coverage.parse_trace(trace(gems=True), metadata("flagos"))
    mappings = [
        {
            "kernel_name": "gems_addmm",
            "baseline_operator_ids": ["aten::addmm"],
            "evidence": "mapping",
        }
    ]
    summary, details = coverage.compare(native, gems, mappings * 2)
    assert summary["covered_type_count"] == 1
    assert details[0]["evidence"] == ["mapping"]


def test_manual_provider_needs_trace_bound_content_evidence(tmp_path):
    a = capture_dir(tmp_path / "a")
    b = capture_dir(tmp_path / "b", mode="flagos")
    ca, native, _ = coverage.load_capture(a)
    cb, gems, _ = coverage.load_capture(b)
    path = tmp_path / "rules.json"
    path.write_text(
        json.dumps(
            {
                "trace_sha256": [ca["trace_sha256"], cb["trace_sha256"]],
                "kernels": [
                    {
                        "side": "flagos",
                        "kernel_name": "unlinked_device_kernel",
                        "provider": "flagtree",
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="evidence"):
        coverage.apply_rules(native, gems, path, [ca, cb])


def test_cpu_capture_is_preserved_but_never_becomes_gpu_coverage(tmp_path):
    capture = InferenceCoverage(
        tmp_path / "trace",
        device_type="cpu",
        contract=metadata()["contract"],
        mode="native",
        runtime={},
    )
    with capture:
        torch.ones(2).add_(1)
    result = capture.finalize(passed=True)
    assert Path(result["manifest"]).is_file()
    _, rows, audit = coverage.load_capture(tmp_path / "trace")
    assert rows == []
    assert not audit["device_capture_usable"]
    assert sys.getprofile() is None


def test_observer_proves_jit_source_not_plain_wrapper(tmp_path, monkeypatch):
    source = tmp_path / "fake_gems.py"
    source.write_text("def kernel():\n    pass\n")
    spec = importlib.util.spec_from_file_location("fake_gems", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    jit_class = type("JITFunction", (), {"__module__": "triton.runtime.jit"})
    jit = jit_class()
    jit.fn = module.kernel
    observer = JITLaunchObserver()
    observer._roots = (tmp_path,)
    key = observer._origin(SimpleNamespace(f_locals={"self": jit}))
    assert observer.evidence[key]["source_sha256"] == coverage.sha256(source)
    assert (
        observer._origin(SimpleNamespace(f_locals={"self": SimpleNamespace(fn=module.kernel)}))
        is None
    )
    observer._roots = (tmp_path / "elsewhere",)
    assert observer._origin(SimpleNamespace(f_locals={"self": jit})) is None


def test_observer_refuses_existing_profile(monkeypatch):
    monkeypatch.setattr(sys, "getprofile", lambda: object())
    with pytest.raises(RuntimeError, match="existing"):
        JITLaunchObserver().__enter__()


def test_cached_launch_proof_excludes_unrelated_native_pre_hook():
    data = trace(gems=True, unknown=False)
    meta = metadata("flagos")
    meta["jit_launch_evidence"]["proof"].update(
        evidence_kind="source_attested_cached_jit_launch", kernel_function="gems_addmm"
    )
    rows, _ = coverage.parse_trace(data, meta)
    assert rows[0]["provider"] == "flaggems"
    data["traceEvents"][4]["name"] = "native_fill_kernel"
    rows, _ = coverage.parse_trace(data, meta)
    assert rows[0]["provider"] == "unknown"


def test_observer_proves_libentry_cached_launch(tmp_path):
    source = tmp_path / "kernels.py"
    source.write_text("def kernel():\n    pass\n")
    spec = importlib.util.spec_from_file_location("kernels", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = type("LibEntry", (), {"__module__": "flag_gems.utils.libentry"})
    obj = cls()
    obj.jit_function = SimpleNamespace(fn=module.kernel)
    observer = JITLaunchObserver()
    observer._roots = (tmp_path,)
    frame = SimpleNamespace(f_locals={"self": obj}, f_code=SimpleNamespace(co_filename=str(source)))
    key = observer._origin(frame)
    assert observer.evidence[key]["evidence_kind"] == "source_attested_cached_jit_launch"
    assert observer.evidence[key]["kernel_function"] == "kernel"
    frame.f_code.co_filename = str(tmp_path.parent / "foreign.py")
    assert observer._origin(frame) is None


def test_generated_jit_requires_actual_generator_overload_identity(tmp_path):
    package = tmp_path / "gems"
    package.mkdir()
    generator = package / "index.py"
    generator.write_text("# generator witness\n")
    source = tmp_path / "generated.py"
    source.write_text("def kernel():\n    pass\ndef wrapper():\n    kernel()\n")
    spec = importlib.util.spec_from_file_location("generated", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    jit_cls = type("JITFunction", (), {"__module__": "triton.runtime.jit"})
    jit = jit_cls()
    fn = module.kernel
    jit.fn = fn
    module.kernel = jit
    owner_cls = type("IndexFunction", (), {"__module__": "_metax.ops.index"})
    parent = SimpleNamespace(
        f_locals={"self": owner_cls(), "overload": module.wrapper},
        f_code=SimpleNamespace(co_filename=str(generator)),
        f_back=None,
    )
    frame = SimpleNamespace(f_locals={"self": jit}, f_back=parent)
    observer = JITLaunchObserver()
    observer._roots = (package,)
    key = observer._origin(frame)
    assert observer.evidence[key]["source_sha256"] == coverage.sha256(source)
    assert str(generator) in observer.evidence[key]["origin_files"]
    module.kernel = object()
    assert observer._origin(frame) is None


@pytest.mark.parametrize("defect", [None, "unregistered", "inactive_wrapper", "wrong_jit"])
def test_generated_cached_dictionary_requires_active_wrapper_identity(tmp_path, defect):
    package = tmp_path / "gems"
    package.mkdir()
    generator = package / "index.py"
    generator.write_text("# generator witness\n")
    source = tmp_path / "generated.py"
    source.write_text("def kernel():\n    pass\ndef wrapper():\n    kernel()\n")
    spec = importlib.util.spec_from_file_location("generated_cached_index", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = type("JITFunction", (), {"__module__": "triton.runtime.jit"})
    jit = cls()
    jit.fn = module.kernel
    module.kernel = jit
    owner = SimpleNamespace(overloads={"specialization": module.wrapper})
    parent = SimpleNamespace(
        f_locals={"self": owner}, f_code=SimpleNamespace(co_filename=str(generator)), f_back=None
    )
    wrapper = SimpleNamespace(f_locals={}, f_code=module.wrapper.__code__, f_back=parent)
    frame = SimpleNamespace(f_locals={"self": jit}, f_back=wrapper)
    observer = JITLaunchObserver()
    observer._roots = (package,)
    if defect == "unregistered":
        owner.overloads.clear()
    elif defect == "inactive_wrapper":
        wrapper.f_code = jit.fn.__code__
    elif defect == "wrong_jit":
        module.kernel = object()
    key = observer._origin(frame)
    if defect:
        assert key is None
    else:
        assert observer.evidence[key]["source_sha256"] == coverage.sha256(source)
        assert str(generator) in observer.evidence[key]["origin_files"]


@pytest.fixture
def generated_pointwise(tmp_path, monkeypatch):
    package = tmp_path / "gems"
    package.mkdir()

    def load(name, path, text):
        path.write_text(text)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    owner_module = load(
        "flag_gems.utils.pointwise_fixture",
        package / "pointwise.py",
        "class PointwiseDynamicFunction:\n    pass\n",
    )
    scalar_module = load(
        "flag_gems.ops.scalar_fixture", package / "scalar.py", "def scalar(x):\n    return x\n"
    )
    generated = load(
        "generated_pointwise_fixture",
        tmp_path / "generated.py",
        "def kernel():\n    pass\ndef wrapper():\n    kernel()\n",
    )
    jit_cls = type("JITFunction", (), {"__module__": "triton.runtime.jit"})
    jit, scalar_jit = jit_cls(), jit_cls()
    jit.fn, scalar_jit.fn = generated.kernel, scalar_module.scalar
    generated.kernel, generated.scalar = jit, scalar_jit
    owner = owner_module.PointwiseDynamicFunction()
    owner._scalar_fn = scalar_jit
    owner.overloads = {"rank-specialization": generated.wrapper}
    parent = SimpleNamespace(
        # Deliberately use neither self, kernel nor overload as local names.
        f_locals={"factory": owner, "entry": generated.wrapper},
        f_code=SimpleNamespace(co_filename=scalar_module.__file__),
        f_back=None,
    )
    frame = SimpleNamespace(f_locals={"self": jit}, f_back=parent)
    observer = JITLaunchObserver()
    observer._roots = (package,)
    return SimpleNamespace(
        observer=observer,
        owner=owner,
        parent=parent,
        frame=frame,
        generated=generated,
        scalar=scalar_module,
        jit=jit,
        owner_module=owner_module,
    )


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_pointwise_attests_normal_and_manual_overloads(generated_pointwise, manual, cached):
    case = generated_pointwise
    if not manual:
        case.parent.f_locals = {"self": case.owner, "overload": case.generated.wrapper}
        case.parent.f_code.co_filename = case.owner_module.__file__
    if cached:
        cls = type("LibEntry", (), {"__module__": "flag_gems.utils.libentry"})
        entry = cls()
        entry.jit_function = case.jit
        case.frame.f_locals = {"self": entry}
        case.frame.f_code = SimpleNamespace(co_filename=case.owner_module.__file__)
    key = case.observer._origin(case.frame)
    proof = case.observer.evidence[key]
    assert proof["source_sha256"] == coverage.sha256(case.generated.__file__)
    assert proof["kernel_function"] == "kernel"
    for path in (case.scalar.__file__, case.owner_module.__file__):
        assert proof["origin_files"][path] == coverage.sha256(path)


@pytest.mark.parametrize(
    "defect",
    [
        "unregistered_overload",
        "wrong_scalar_identity",
        "same_name_wrong_jit",
        "foreign_scalar",
        "foreign_generator",
        "foreign_caller",
        "missing_owner",
        "ordinary_pointwise_without_proof",
    ],
)
def test_pointwise_rejects_name_only_or_incomplete_proof(generated_pointwise, defect, tmp_path):
    case = generated_pointwise
    if defect == "unregistered_overload":
        case.owner.overloads.clear()
    elif defect == "wrong_scalar_identity":
        case.generated.scalar = SimpleNamespace(fn=case.owner._scalar_fn.fn)
    elif defect == "same_name_wrong_jit":
        from types import FunctionType

        fn = case.jit.fn
        case.generated.kernel = SimpleNamespace(fn=FunctionType(fn.__code__, fn.__globals__))
    elif defect == "foreign_scalar":
        fn = case.owner._scalar_fn.fn
        fn.__code__ = fn.__code__.replace(co_filename=str(tmp_path / "foreign_scalar.py"))
    elif defect == "foreign_generator":
        case.owner_module.__file__ = str(tmp_path / "foreign_generator.py")
    elif defect == "foreign_caller":
        case.parent.f_code.co_filename = str(tmp_path / "foreign_caller.py")
    elif defect == "missing_owner":
        case.parent.f_locals.pop("factory")
    else:
        # The old weak pointwise path must not rescue a failed identity check.
        case.parent.f_locals = {"self": case.owner, "overload": case.generated.wrapper}
        case.owner.overloads.clear()
    assert case.observer._origin(case.frame) is None
    assert case.observer.evidence == {}


def test_verified_copy_and_native_fallback_remain_partial():
    payload = {
        "traceEvents": [
            event(coverage.WINDOW, 0, 1000, cat="user_annotation"),
            event("aten::copy_", 10, 80),
            event(coverage.MARKER + "proof", 15, 30, cat="user_annotation"),
            event("cudaLaunchKernel", 20, 5, cat="cuda_runtime", correlation=1),
            event("generated_copy_kernel", 40, 5, cat="kernel", device=0, correlation=1),
            event("aten::copy_", 100, 80),
            event("cudaLaunchKernel", 120, 5, cat="cuda_runtime", correlation=2),
            event("native_copy_kernel", 140, 5, cat="kernel", device=0, correlation=2),
        ]
    }
    meta = metadata("flagos")
    meta["jit_launch_evidence"]["proof"]["kernel_function"] = "generated_copy_kernel"
    rows, audit = coverage.parse_trace(payload, meta)
    assert audit["device_capture_usable"]
    assert [row["provider"] for row in rows] == ["flaggems", "unknown"]
    summary, details = coverage.compare([rows[1]], rows)
    assert summary["covered_type_count"] == 0
    assert summary["presence_type_count"] == 1
    assert summary["partial_type_count"] == 1
    assert details[0]["status"] == "partial"
    assert details[0]["flagos_kernel_events"] == 1


def test_ambiguous_launch_does_not_attribute_to_arbitrary_api():
    data = trace(gems=True)
    data["traceEvents"].append(
        event("cudaLaunchKernel", 130, 5, cat="cuda_runtime", tid=2, correlation=9)
    )
    rows, _ = coverage.parse_trace(data, metadata("flagos"))
    assert rows[0]["operator_kind"] == "unattributed"
    assert rows[0]["provider"] == "unknown"


def test_small_positive_time_remains_visible():
    data = trace()
    data["traceEvents"][-1]["dur"] = 0.0001
    rows, _ = coverage.parse_trace(data, metadata())
    table, _ = coverage.aggregate(rows)
    assert any(row["kernel_time_percent(%)"] == "<0.01" for row in table)


def test_runtime_device_argument_is_not_itself_a_device_kernel():
    data = trace()
    data["traceEvents"][3]["args"]["device"] = 0
    rows, audit = coverage.parse_trace(data, metadata())
    assert audit["device_capture_usable"]
    assert len(rows) == 2
    assert coverage.aggregate(rows)[1] == 25


def test_ambiguous_communication_range_is_not_summed_as_device_time():
    data = trace()
    data["traceEvents"].append(event("all_reduce", 120, 500, cat="communication"))
    rows, audit = coverage.parse_trace(data, metadata())
    assert not audit["device_capture_usable"]
    assert coverage.aggregate(rows)[1] == 25


def test_native_provider_contamination_is_rejected(tmp_path):
    a = capture_dir(tmp_path / "a", payload=trace(gems=True))
    b = capture_dir(tmp_path / "b", mode="flagos")
    with pytest.raises(ValueError, match="Native trace contains"):
        coverage.build_report(a, b, tmp_path / "out")


@pytest.mark.parametrize(
    "kind,identity,extra",
    [
        ("torch_compile", "compile::module0::reviewed", {"compile_module": "module0"}),
        (
            "communication",
            "communication::all_reduce::reviewed",
            {"execution_operator": "all_reduce"},
        ),
    ],
)
def test_reviewed_composite_identities_require_exact_evidence(tmp_path, kind, identity, extra):
    a = capture_dir(tmp_path / "a")
    b = capture_dir(tmp_path / "b", mode="flagos")
    ca, native, _ = coverage.load_capture(a)
    cb, gems, _ = coverage.load_capture(b)
    proof = tmp_path / "proof.txt"
    proof.write_text("Synthetic mapping fixture, not measured device evidence.\n")
    rule = {
        "side": "flagos",
        "kernel_name": "unlinked_device_kernel",
        "operator_kind": kind,
        "normalized_kernel": "reviewed",
        "provider": "flagtree",
        "evidence": {
            "path": proof.name,
            "sha256": coverage.sha256(proof),
            "description": "Test mapping",
        },
        **extra,
    }
    path = tmp_path / "rules.json"
    path.write_text(
        json.dumps({"trace_sha256": [ca["trace_sha256"], cb["trace_sha256"]], "kernels": [rule]})
    )
    coverage.apply_rules(native, gems, path, [ca, cb])
    assert gems[-1]["operator_id"] == identity
    assert gems[-1]["provider"] == "flagtree"
    # A new kernel does not count without a mapping into the Native denominator.
    assert coverage.compare(native, gems)[0]["covered_type_count"] == 1
    proof.write_text("Changed proof.\n")
    with pytest.raises(ValueError, match="evidence SHA256"):
        coverage.apply_rules(native, gems, path, [ca, cb])


@pytest.mark.parametrize("variable,value", [("WORLD_SIZE", "2"), ("RANK", "1")])
def test_collector_refuses_multi_rank(tmp_path, monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match="one process/rank"):
        InferenceCoverage(
            tmp_path / "capture", device_type="cpu", contract={}, mode="native", runtime={}
        )
    assert not (tmp_path / "capture").exists()


def test_collector_failure_cannot_be_consumed_as_success(tmp_path):
    capture = InferenceCoverage(
        tmp_path / "capture",
        device_type="cpu",
        contract=metadata()["contract"],
        mode="native",
        runtime={},
    )
    with pytest.raises(RuntimeError, match="inference failed"):
        with capture:
            torch.ones(2)
            raise RuntimeError("inference failed")
    assert sys.getprofile() is None
    capture.finalize(passed=False)
    with pytest.raises(ValueError, match="Incomplete/failed"):
        coverage.load_capture(capture.directory)


def test_mutated_jit_source_rejects_final_manifest(tmp_path):
    source = tmp_path / "kernel.py"
    source.write_text("# version one\n")
    capture = InferenceCoverage(
        tmp_path / "capture",
        device_type="cpu",
        contract=metadata()["contract"],
        mode="native",
        runtime={},
    )
    with capture:
        torch.ones(2)
    capture.observer._hashes[source] = coverage.sha256(source)
    source.write_text("# version two\n")
    with pytest.raises(RuntimeError, match="source changed"):
        capture.finalize(passed=True)
    assert not (capture.directory / "capture.json").exists()


def test_retest_on_paired_synthetic_traces(tmp_path):
    """Exercise the report join offline, including rejection of mismatched evidence."""
    spec = importlib.util.spec_from_file_location(
        "retest", ROOT / "scripts/inference/summarize_retest.py"
    )
    retest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(retest)
    ref = retest.H100
    case = ref["inputs"]
    source = {k + "_sha256": v for k, v in case.items() if not k.startswith("stats/")}
    source.update(
        project_sha256="a" * 64,
        h100_source_sha256="c" * 64,
        normalization_stats={
            k.removeprefix("stats/"): {"sha256": v}
            for k, v in case.items()
            if k.startswith("stats/")
        },
    )
    workload = {
        "steps": 40,
        "step_hours": 6,
        "warmup_calls": 3,
        "device_count": 1,
        "warmup_excluded_from_e2e": True,
        "final_output_d2h_included_in_e2e": True,
        "model_execution_profile": {
            "name": "domestic-v1",
            "platform": "810e",
            "runtime_backend": "thead",
        },
    }
    for key in (
        "edge_input_projection",
        "mesh2grid_full_grid_fast_path",
        "index_add_execution",
        "grid2mesh_edge_chunk_size",
        "mesh2grid_edge_chunk_size",
    ):
        workload[key] = "fixture"
    op_id = "b" * 64
    from operator_release import public_sources

    pinned = public_sources("inference/ppu-zw810e")
    release = {k: pinned[k] for k in ("commit", "package_sha256")}
    release["selection_sha256"] = "d" * 64
    runtime = {
        "operator_release": release,
        "flagos_mode": "flaggems",
        "backend": "thead",
        "device": "cuda:0",
        "gather_backend": "default",
        "operator_identity": op_id,
        "torch_version": "fixture",
    }
    core = ["addmm", "cat", "native_layer_norm", "index_add_", "silu", "index", "add", "mul"]
    all_ops = core + ["copy_", "fill_scalar_", "abs", "eq", "ne_scalar", "all", "zero_"]
    counts = dict.fromkeys(all_ops, 1)
    counts["copy_"] = 0
    history = {"status": "failed_missing_ops", "hits": 14, "total": 15, "missing_ops": ["copy_"]}
    runtime["flaggems_dispatch"] = {
        "status": "passed",
        "counts": counts,
        "required_observed_ops": core,
        "historical_dispatch": history,
    }
    from test_fixed_baseline_diagnostics import fixture

    data = tmp_path / "weather"
    data.mkdir()
    _, _, sample, _ = fixture(data)
    prediction = (sample / "prediction.nc").read_bytes()
    prediction_hash = coverage.sha256(sample / "prediction.nc")
    timing, diagnostics = [], []
    for i, seconds in enumerate((81, 100, 96)):
        directory = tmp_path / f"r{i}"
        directory.mkdir()
        report = {
            "schema": "graphcast.operational_rollout.v2",
            "status": "passed",
            "execution_id": f"synthetic-{i}",
            "source": source,
            "runtime": runtime,
            "workload": workload,
            "diagnostics": {},
            "measurement": {
                "performance_eligible": True,
                "finite": True,
                "peak_tflops_per_device": 59.81,
                "forward_flops_per_step": 28_857_094_475_776,
                "e2e_seconds": seconds,
            },
            "precision": {
                "requested": "tf32",
                "effective": "fast_fp32",
                "float32_math_mode": "tf32",
            },
            "artifacts": {"prediction": {"sha256": prediction_hash}},
        }
        (directory / "prediction.nc").write_bytes(prediction)
        path = directory / "report.json"
        path.write_text(json.dumps(report))
        timing.append(directory)
        diagnostics.append(
            {
                "inputs": {
                    "run_report_sha256": coverage.sha256(path),
                    "prediction_sha256": prediction_hash,
                    "baseline_sha256": ref["baseline_npz_sha256"],
                },
                "acceptance_passed": True,
                "provenance_verified": True,
                "reference_qualified": True,
                "comparisons": [
                    {"reference": k, "overall_mean_percent": 0.3, "z500_percent": 0.02}
                    for k in ("pytorch_gpu", "jax_fp32_no_bf16")
                ],
            }
        )
    accuracy = tmp_path / "accuracy.json"
    accuracy.write_text(
        json.dumps(
            {
                "schema": "graphcast.fixed_baseline_diagnostics.v1",
                "runs": diagnostics,
                "baseline": {
                    "sha256": ref["baseline_npz_sha256"],
                    "metadata_sha256": ref["baseline_metadata_sha256"],
                },
            }
        )
    )
    contract, _ = retest.run_contract(report)
    for role in ("native", "flagos"):
        meta = metadata(role)
        meta.update(
            contract=dict(contract, record_shapes=False),
            runtime={"operator_identity": op_id, "operator_release": release},
        )
        capture_dir(
            tmp_path / role,
            mode=role,
            payload=trace(gems=role == "flagos", unknown=False),
            meta=meta,
        )
    args = SimpleNamespace(
        timing=timing,
        accuracy=accuracy,
        native=tmp_path / "native",
        flaggems=tmp_path / "flagos",
        rules=None,
        h100_reference=None,
        output=tmp_path / "joined",
    )
    result = retest.summarize(args)
    assert result["passed"]
    assert result["operator_release"] == release
    assert result["coverage"]["full_coverage_percent"] == 100
    for row in result["frontend_dispatch"]:
        assert row["common"] == {"status": "passed", "hits": 8, "total": 8, "missing_ops": []}
        assert row["historical_dispatch"] == history
    perf = result["performance"]
    assert perf["median_e2e_seconds"] == 96
    assert perf["mfu_percent"] == pytest.approx(100 * 28.857094475776 * 40 / 96 / 59.81)
    assert perf["h100_peak_tflops_per_device"] == 480.61
    historical = 100 * 28.857094475776 * 40 / 11.808168733958155 / 480.61
    assert perf["h100_mfu_percent"] == pytest.approx(historical)
    assert perf["relative_h100_mfu_percent"] == pytest.approx(
        100 * perf["mfu_percent"] / historical
    )
    # The H100 evidence bundle includes the prediction file from each timed run.
    h100 = tmp_path / "h100"
    summary = json.loads(accuracy.read_text())
    for idx, seconds in enumerate((8, 9, 12), 1):
        r = copy.deepcopy(report)
        r["execution_id"] = f"h100-{idx}"
        r["source"]["project_sha256"] = "d" * 64  # Different platform code, same Native reference.
        r["workload"]["model_execution_profile"] = {
            "name": "baseline",
            "platform": "h100",
            "runtime_backend": "nvidia",
        }
        r["runtime"].update(
            backend="nvidia", flagos_mode="off", device_name="NVIDIA H100 80GB HBM3"
        )
        r["measurement"].update(peak_tflops_per_device=480.61, e2e_seconds=seconds)
        rp = h100 / f"r{idx}" / "report.json"
        rp.parent.mkdir(parents=True)
        rp.write_text(json.dumps(r))
        (rp.parent / "prediction.nc").write_bytes(prediction)
        summary["runs"][idx - 1]["inputs"]["run_report_sha256"] = coverage.sha256(rp)
    (h100 / "accuracy").mkdir()
    (h100 / "accuracy/summary.json").write_text(json.dumps(summary))
    cli = [sys.executable, "-S", str(ROOT / "scripts/inference/summarize_retest.py")]
    subprocess.run(cli + ["h100", "--runs", str(h100)], check=True, cwd=tmp_path)
    frozen = h100 / "h100-reference.json"
    basis = json.loads(frozen.read_text())
    assert basis["median_e2e_seconds"] == 9
    assert basis["mfu_percent"] == pytest.approx(100 * 28.857094475776 * 40 / 9 / 480.61)
    calibrated = tmp_path / "against-h100"
    from scripts.inference import diagnose_inference

    assert (
        diagnose_inference.main(
            [
                "--h100-reference",
                str(frozen),
                "--output-dir",
                str(calibrated),
                *[arg for d in timing for arg in ("--run-dir", str(d))],
            ]
        )
        == 0
    )
    current = calibrated / "summary.json"
    checked = json.loads(current.read_text())
    assert [len(r["comparisons"]) for r in checked["runs"]] == [3, 3, 3]
    assert all(
        len(c["layers"]) == 78 and c["overall_mean_percent"] == 0
        for r in checked["runs"]
        for c in r["comparisons"]
    )
    middle = h100 / "r2/prediction.nc"
    middle.write_bytes(b"changed H100 prediction")
    assert (
        diagnose_inference.main(
            [
                "--h100-reference",
                str(frozen),
                "--output-dir",
                str(tmp_path / "tampered"),
                "--run-dir",
                str(timing[0]),
            ]
        )
        == 2
    )
    middle.write_bytes(prediction)
    with pytest.raises(ValueError, match="same frozen H100"):
        retest.accuracy_rows(
            json.loads(accuracy.read_text()),
            {},
            {"predictions": {}, "sha256": coverage.sha256(frozen)},
        )
    joined = tmp_path / "with-new-h100"
    subprocess.run(
        cli
        + [
            "--timing",
            *map(str, timing),
            "--accuracy",
            str(current),
            "--native",
            str(args.native),
            "--flaggems",
            str(args.flaggems),
            "--output",
            str(joined),
            "--h100-reference",
            str(frozen),
        ],
        cwd=tmp_path,
        check=False,
    )  # Performance may fall below 80%; the measured comparison still exists.
    measured_perf = json.loads((joined / "summary.json").read_text())["performance"]
    assert measured_perf["relative_h100_mfu_percent"] == pytest.approx(
        100 * perf["mfu_percent"] / basis["mfu_percent"]
    )
    assert measured_perf["h100_summary_sha256"] == coverage.sha256(frozen)
    with pytest.raises(ValueError, match="source revisions"):
        retest.select_reference(frozen, basis["contract"]["source_sha256"])
    with pytest.raises(FileExistsError):
        retest.freeze_h100(h100)
    r["runtime"]["device_name"] = "NVIDIA A100"
    with pytest.raises(ValueError, match="H100 Native"):
        retest.run_contract(r, h100_native=True)
    summary["runs"][0]["acceptance_passed"] = False
    (h100 / "accuracy/summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="accuracy must pass"):
        retest.select_reference(frozen, contract["source_sha256"])
    args.output = tmp_path / "invalid"
    args.timing = timing[:2] + timing[:1]
    with pytest.raises(ValueError, match="independent"):
        retest.summarize(args)
    args.timing = timing
    last_report = timing[-1] / "report.json"
    original = last_report.read_bytes()
    different = json.loads(original)
    different["runtime"]["operator_release"]["commit"] = "0" * 40
    last_report.write_text(json.dumps(different))
    with pytest.raises(ValueError, match="timing runs differ"):
        retest.read_three_runs(timing)
    last_report.write_bytes(original)
    candidate_manifest = args.flaggems / "capture.json"
    data = json.loads(candidate_manifest.read_text())
    for changed in (None, {**release, "package_sha256": "0" * 64}, {**release, "commit": "0" * 40}):
        data["runtime"]["operator_release"] = changed
        candidate_manifest.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="pinned FlagGems"):
            retest.summarize(args)
    data["runtime"]["operator_release"] = release
    data["runtime"]["operator_identity"] = "different"
    candidate_manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="operator routing"):
        retest.summarize(args)
    diagnostics[0]["comparisons"][0]["z500_percent"] = 5
    measured = {
        coverage.sha256(p / "report.json"): json.loads((p / "report.json").read_text())
        for p in timing
    }
    evidence = json.loads(accuracy.read_text())
    evidence["runs"] = diagnostics
    assert not retest.accuracy_rows(evidence, measured)[0]["passed"]
    # Recount from the same raw counters, even for older/manual reports claiming a pass.
    report["runtime"]["flaggems_dispatch"]["counts"]["mul"] = 0
    check = retest.frontend_dispatch([report], "810e")[0]
    assert check["common"]["missing_ops"] == ["mul"]
    assert check["common"]["status"] == "failed_missing_ops"
    legacy = copy.deepcopy(report)
    legacy["runtime"]["flaggems_dispatch"] = None
    unknown = retest.frontend_dispatch([legacy], "810e")[0]
    assert unknown["common"]["status"] == unknown["historical_dispatch"]["status"] == "unverified"
    # Losing a core call fails acceptance even when the device trace and both other metrics pass.
    path = timing[-1] / "report.json"
    path.write_text(json.dumps(report))
    original_accuracy = json.loads(accuracy.read_text())
    original_accuracy["runs"][-1]["inputs"]["run_report_sha256"] = coverage.sha256(path)
    accuracy.write_text(json.dumps(original_accuracy))
    candidate_manifest.write_text(json.dumps(meta))
    args.output = tmp_path / "missing-core"
    failed = retest.summarize(args)
    assert failed["coverage"]["coverage_passed"] and failed["performance"]["passed"]
    assert all(row["passed"] for row in failed["accuracy"])
    assert not failed["passed"]
    assert failed["frontend_dispatch"][-1]["common"] == check["common"]

    report["measurement"]["performance_eligible"] = False
    with pytest.raises(ValueError, match="unprofiled"):
        retest.run_contract(report)


@pytest.mark.parametrize(
    "proven,mixed,expected_pass", [(4, 0, False), (4, 1, False), (5, 1, True), (5, 0, True)]
)
def test_retest_coverage_threshold_is_strict(tmp_path, proven, mixed, expected_pass):
    def make_capture(role):
        events = [event(coverage.WINDOW, 0, 1000, cat="user_annotation")]
        meta = metadata(role)
        meta["contract"].update(steps=40, step_hours=6, warmup_calls=3, precision="tf32")
        for index in range(5):
            ts = 100 * index + 10
            name = f"op_{index}"
            events += [
                event("aten::" + name, ts, 80),
                event("cudaLaunchKernel", ts + 20, 5, cat="cuda_runtime", correlation=index),
                event(name, ts + 40, 15, cat="kernel", device=0, correlation=index),
            ]
            if role == "flagos" and index < proven:
                meta["jit_launch_evidence"][name] = dict(
                    meta["jit_launch_evidence"]["proof"], kernel_function=name
                )
                events.append(event(coverage.MARKER + name, ts + 10, 30, cat="user_annotation"))
                if index < mixed:
                    events += [
                        event(
                            "cudaLaunchKernel",
                            ts + 58,
                            5,
                            cat="cuda_runtime",
                            correlation=20 + index,
                        ),
                        event(
                            "native_kernel",
                            ts + 63,
                            8,
                            cat="kernel",
                            device=0,
                            correlation=20 + index,
                        ),
                    ]
        return capture_dir(tmp_path / role, mode=role, payload={"traceEvents": events}, meta=meta)

    result = coverage.build_report(make_capture("native"), make_capture("flagos"), tmp_path / "out")
    assert result["denominator_count"] == 5 and result["presence_type_count"] == proven
    assert result["partial_type_count"] == mixed
    assert result["full_coverage_percent"] == (proven - mixed) * 20
    assert result["coverage_percent"] == result["presence_coverage_percent"] == proven * 20
    assert result["coverage_passed"] is expected_pass


def test_absent_jit_kernel_identity_and_other_providers_do_not_count():
    meta = metadata("flagos")
    del meta["jit_launch_evidence"]["proof"]["kernel_function"]
    rows, _ = coverage.parse_trace(trace(gems=True), meta)
    assert rows[0]["provider"] == "unknown"
    for provider in ("flagcx", "flagtree", "native", "unknown"):
        result, _ = coverage.compare(rows, [dict(r, provider=provider) for r in rows])
        assert result["covered_type_count"] == result["presence_type_count"] == 0


def test_native_reuse_checks_contract_and_trace_before_capture(tmp_path, monkeypatch):
    meta = metadata()
    meta["contract"]["device_identity"] = {"mask": "1"}
    previous = capture_dir(tmp_path / "trace", meta=meta)
    monkeypatch.setenv("GRAPHCAST_REUSE_NATIVE", str(previous))
    monkeypatch.setenv("GRAPHCAST_COVERAGE_DEVICE", '{"mask":"1"}')

    def collect(name, **changes):
        return InferenceCoverage(
            tmp_path / name,
            device_type="cuda",
            mode="flagos",
            runtime={},
            contract=dict(metadata()["contract"], **changes),
        )

    assert collect("ok").contract == meta["contract"]
    with pytest.raises(ValueError, match="Native inference"):
        collect("wrong", precision="fp32")
    assert not (tmp_path / "wrong").exists()
    monkeypatch.setenv("GRAPHCAST_COVERAGE_DEVICE", '{"mask":"0"}')
    with pytest.raises(ValueError, match="Native inference"):
        collect("wrong-device")
    (previous / "trace.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA256"):
        collect("changed")


@pytest.mark.parametrize("platform", ["bw1101", "c550", "810e", "s5000", "910c"])
def test_coverage_auto_reuses_only_verified_native(platform, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from inference import launch_inference as launcher

    calls = []
    contract = dict(metadata()["contract"], platform=platform, device_identity={"mask": "1"})

    def write(directory, mode, **changes):
        directory.parent.mkdir(parents=True)
        meta = metadata(mode)
        meta["contract"] = dict(contract, **changes)
        return capture_dir(directory, meta=meta)

    def worker(command, *, env, check):
        calls.append(command)
        assert check and json.loads(env["GRAPHCAST_COVERAGE_DEVICE"]) == contract["device_identity"]
        write(Path(command[1]), command[0])

    monkeypatch.setattr(launcher.subprocess, "run", worker)
    monkeypatch.setattr(launcher, "launch_summary", lambda p: p["launch_command"][0])
    monkeypatch.setattr(launcher, "device_identity", lambda mask: {"mask": mask})
    family = next(
        m["platform"]
        for m in launcher.CATALOG["models"].values()
        if m["rollout_platform"] == platform
    )
    mask = launcher.PLATFORMS[family].visibility

    def launch(name):
        def route(side, mode):
            trace_dir = tmp_path / name / side / "trace"
            return {
                "outputs": {"trace": str(trace_dir)},
                "launch_command": [mode, str(trace_dir)],
                "environment": {},
                "platform": family,
            }

        calls.clear()
        plan = route("flaggems", "flagos")
        plan["native_control"] = dict(route("native", "native"), reuse_policy="auto")
        assert launcher.collect_pair(plan, {mask: "1"})
        return tmp_path / name / "native"

    original = write(tmp_path / "base/native/trace", "native")
    write(tmp_path / "wrong/native/trace", "native", device_identity={"mask": "2"})
    write(tmp_path / "stale/native/trace", "native", inputs="old")
    broken = write(tmp_path / "partial/native/trace", "native")
    (broken / "capture.json").write_text("{")
    hit = launch("hit")
    assert hit.is_symlink() and hit.samefile(original.parent)
    assert [cmd[0] for cmd in calls] == ["flagos"]

    (original / "trace.json").write_text("changed")
    fresh = launch("fresh")
    assert not fresh.is_symlink() and (fresh / "trace/capture.json").is_file()
    assert [cmd[0] for cmd in calls] == ["flagos", "native"]
    assert launch("next").samefile(fresh)
    assert [cmd[0] for cmd in calls] == ["flagos"]
