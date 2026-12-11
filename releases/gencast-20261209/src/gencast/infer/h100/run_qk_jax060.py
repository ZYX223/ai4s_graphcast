#!/usr/bin/env python3
"""Run clean GenCast QK-only for 30 steps on one H100 with JAX/jaxlib 0.6.0."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

TASK = Path("/qktask")
RUNTIME = Path("/aligned-runtime")
PROJECT = Path("/workspace/FlagOS/gencast-multiplatform")
RUNNER = Path("/audit-runner")
SOURCE = TASK / "h100/source-manifest.json"
EXPECTED_SOURCE_SHA = "2944c46cf5a83a54f66194226a163750bbd64d234b224f013f8c7393e36cc517"
EXPECTED_RUNTIME_SHA = "e188611812c1af88530465667485361f23fb9a05b9091b6446ab7fa5487aa876"
EXPECTED_INFERENCE_SHA = "4b5a52a205daedb1baa8b90434f13031f7659eed9abf6b1655fc5f199fe9f7dc"
EXPECTED_ADAPTER_SHA = "b256d95bbf62669a67e26188f253848188b985c0f04a33abd190eefbd1989fe0"
EXPECTED_VERTEX_ADAPTER_SHA = "1c814ca3267c3053225c5748999cef790fecdc5427849db31ebe8d501f3b9509"
EXPECTED_GRAPH_CPU_SHA = "eb369959b285f3981bd76f4b3149bd48b8ac0da8ff3014bd275686c107c32901"
EXPECTED_CPU_ABI_SHA = "c35ce43177a95a2eadd93fbd9d6529f573e7ff1fe5838329dc1377751bb02d31"
EXPECTED_PRNG_SHA = "a6b3929e24e2b9d061b0451ae089ea9d187d97d93b4afd2fa820024a8ffe74bd"
EXPECTED_BUILD_SHA = "4289da18bb278c782fd5a07b3c8780069870de4f3e8c5344fd6709731dd24f00"
EXPECTED_GATE_SHA = "f1db1fd4a51f3f67bb897bbc7d27546c54641f09168040b9ad05b674141853cd"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def verify_bytes() -> tuple[dict, dict]:
    if sha(SOURCE) != EXPECTED_SOURCE_SHA:
        raise RuntimeError("Clean 37-file source manifest identity changed")
    manifest = json.loads(SOURCE.read_text())
    if len(manifest["files"]) != 37 or manifest["source_inference_sha256"] != EXPECTED_INFERENCE_SHA:
        raise RuntimeError("Unexpected clean source contract")
    for relative, record in manifest["files"].items():
        target = PROJECT / relative
        if not target.is_file() or sha(target) != record["sha256"] or target.stat().st_size != record["bytes"]:
            raise RuntimeError("Fixed image project file differs: " + relative)
    if sha(RUNTIME / "runtime-manifest.json") != EXPECTED_RUNTIME_SHA:
        raise RuntimeError("Shared runtime manifest identity changed")
    runtime = json.loads((RUNTIME / "runtime-manifest.json").read_text())
    for relative, digest in runtime["files"].items():
        if sha(RUNTIME / relative) != digest:
            raise RuntimeError("Shared runtime file differs: " + relative)
    if sha(RUNNER / "reuse_forward.py") != EXPECTED_ADAPTER_SHA:
        raise RuntimeError("Frozen nonserializing forward adapter differs")
    if sha(TASK / "h100/bw_vertex_anchor_adapter_060.py") != EXPECTED_VERTEX_ADAPTER_SHA:
        raise RuntimeError("Production vertex adapter identity differs")
    for relative, expected in (("h100/graph-cpu-060.json", EXPECTED_GRAPH_CPU_SHA),
                               ("h100/cpu-abi-smoke-060.json", EXPECTED_CPU_ABI_SHA),
                               ("prng-equality-cpu.json", EXPECTED_PRNG_SHA),
                               ("install-manifest.json", EXPECTED_BUILD_SHA)):
        if sha(TASK / relative) != expected:
            raise RuntimeError("JAX 0.6 prerequisite identity differs: " + relative)
    graph = json.loads((TASK / "h100/graph-cpu-060.json").read_text())
    abi = json.loads((TASK / "h100/cpu-abi-smoke-060.json").read_text())
    prng = json.loads((TASK / "prng-equality-cpu.json").read_text())
    build = json.loads((TASK / "install-manifest.json").read_text())
    if (graph.get("passed") is not True or graph.get("model_arrays_matched") != 36
            or graph.get("graph_edges") != {"grid2mesh": 1618818, "mesh": 245760, "mesh2grid": 3114720}
            or abi.get("passed") is not True or prng.get("passed") is not True
            or build.get("pip_returncode") != 0):
        raise RuntimeError("JAX 0.6 CPU/graph/build prerequisites not passed")
    return manifest, runtime


def accepted_gate(run: Path, gate_source: Path, expected_uuid: str) -> Path:
    if sha(gate_source) != EXPECTED_GATE_SHA:
        raise RuntimeError("Pinned JAX 0.6 QK numerical evidence differs")
    gate = json.loads(gate_source.read_text())
    config = json.loads((RUNTIME / "QK.json").read_text())
    specs = {case["case_id"]: case for case in config["cases"]}
    rows = {case["case_id"]: case for case in gate.get("cases", [])}
    if (gate.get("status") != "PASSED" or gate.get("passed") is not True
            or gate.get("GPU_executed") is not True or gate.get("model_run") is not False
            or gate.get("platform") != "h100" or gate.get("group") != "QK"
            or gate.get("selected_linear_count") != 0 or gate.get("k4_policy") != "pad32"
            or gate.get("gpu_uuid") != expected_uuid
            or gate.get("runtime_manifest_sha256") != EXPECTED_RUNTIME_SHA
            or gate.get("backend_sha256") != runtime_file_sha("aligned_backend.py")
            or gate.get("algorithm") != "native_JAX_HIGH"
            or gate.get("JAX_DEFAULT_MATMUL_PRECISION") != "highest"
            or gate.get("NVIDIA_TF32_OVERRIDE") is not None
            or gate.get("jax", "").split("+", 1)[0] != "0.6.0"
            or gate.get("jaxlib", "").split("+", 1)[0] != "0.6.0"
            or gate.get("required_geometry_count") != 1
            or gate.get("qualified_geometry_count") != 1
            or len(gate.get("cases", [])) != 1 or set(rows) != set(specs)):
        raise RuntimeError("The actual QK full-native H100 JAX 0.6 TF32 geometry is required")
    for case_id, item in rows.items():
        spec = specs[case_id]
        if (item.get("passed") is not True or item.get("native_lhs_shape") != spec["lhs_shape"]
                or item.get("native_rhs_shape") != spec["rhs_shape"]
                or item.get("native_output_shape") != spec["output_shape"]
                or item.get("canonical_BMKN") != [spec[k] for k in ("B", "M", "N", "K")]
                or len(item.get("sides", [])) != 4):
            raise RuntimeError("Real-shape geometry mismatch: " + case_id)
        if {(x["side"], x["K_position"]) for x in item["sides"]} != {
                (side, k) for side in ("lhs", "rhs") for k in (0, spec["K"] - 1)}:
            raise RuntimeError("K head/tail or input-side witness missing: " + case_id)
        if not all(x.get("passed") is True for x in item["sides"]):
            raise RuntimeError("Low-bit numerical witness failed: " + case_id)
    destination = run / "qualification"
    destination.mkdir(exist_ok=False)
    shutil.copyfile(gate_source, destination / "fullshape.json")
    receipt = dict(schema="gencast.h100_qk_jax060_accepted_gate.v1", status="PASSED",
                   passed=True, GPU_executed=True, platform="h100", group="QK",
                   k4_policy="pad32", runtime_manifest_sha256=EXPECTED_RUNTIME_SHA,
                   physical_gpu_uuid=expected_uuid, algorithm="native_JAX_HIGH",
                   NVIDIA_TF32_OVERRIDE=None, full_native_geometry_count=1,
                   head_tail_both_sides_passed=True, model_run=False,
                   numerical_result=dict(path="qualification/fullshape.json",
                                         sha256=sha(destination / "fullshape.json")))
    write(destination / "accepted.json", receipt)
    return destination / "accepted.json"


def runtime_file_sha(name: str) -> str:
    return sha(RUNTIME / name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=("QK",))
    parser.add_argument("--k4-policy", required=True, choices=("pad32",))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--precision-gate", required=True, type=Path)
    parser.add_argument("--expected-gpu-uuid", required=True)
    parser.add_argument("--graph-cache-dir", required=True, type=Path)
    parser.add_argument("--asset-root", default="/workspace/FlagOS/gencast-assets/google_deepmind_gencast_v02_0p25deg")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan = dict(platform="h100", group=args.group, k4_policy=args.k4_policy,
                run_dir=str(args.run_dir), seed=20260828, steps=30, member=0,
                source_manifest_sha256=EXPECTED_SOURCE_SHA, runtime_manifest_sha256=EXPECTED_RUNTIME_SHA,
                NVIDIA_TF32_OVERRIDE=None, global_matmul_precision="highest", model_run=args.execute)
    if not args.execute:
        print(json.dumps(plan, indent=2)); return 0
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise RuntimeError("Run directory is not fresh")
    if os.environ.get("NVIDIA_TF32_OVERRIDE") is not None or "jax" in sys.modules:
        raise RuntimeError("NVIDIA override must be genuinely unset before JAX import")
    if os.environ.get("JAX_DEFAULT_MATMUL_PRECISION") != "highest":
        raise RuntimeError("Unselected precision must be globally highest")
    if (os.environ.get("JAX_THREEFRY_PARTITIONABLE") != "false"
            or os.environ.get("JAX_DEFAULT_PRNG_IMPL") != "threefry2x32"):
        raise RuntimeError("PRNG configuration must match both platforms and prior seed semantics")
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    os.environ["JAX_PLATFORMS"] = "cuda"
    if any(token in os.environ.get("XLA_FLAGS", "") for token in ("xla_dump", "xla_hlo_profile")):
        raise RuntimeError("Profiling or HLO dump override prohibited")
    manifest, runtime = verify_bytes()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    gate = accepted_gate(args.run_dir, args.precision_gate, args.expected_gpu_uuid)
    shutil.copyfile(SOURCE, args.run_dir / "source-manifest.json")
    shutil.copyfile(RUNTIME / "runtime-manifest.json", args.run_dir / "runtime-manifest.json")
    import jax
    import jaxlib
    import jax.numpy as jnp
    import importlib.metadata as package_metadata
    if ((jax.__version__.split("+", 1)[0], jaxlib.__version__.split("+", 1)[0]) != ("0.6.0", "0.6.0")
            or package_metadata.version("jax-cuda12-plugin") != "0.6.0"
            or package_metadata.version("jax-cuda12-pjrt") != "0.6.0"
            or package_metadata.version("ml_dtypes") != "0.5.1"
            or not str(Path(jax.__file__).resolve()).startswith("/qktask/venv060/")):
        raise RuntimeError("Isolated official CUDA JAX 0.6.0 build is not active")
    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_threefry_partitionable", False)
    jax.config.update("jax_default_prng_impl", "threefry2x32")
    if (jax.config.jax_threefry_partitionable is not False
            or str(jax.config.jax_default_prng_impl) != "threefry2x32"):
        raise RuntimeError("Actual JAX 0.6 PRNG config differs from checked CPU proof")
    devices = jax.local_devices()
    if len(devices) != 1 or "H100" not in devices[0].device_kind:
        raise RuntimeError("Exactly one H100 must be visible")
    import subprocess
    visible = [x.strip() for x in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).splitlines() if x.strip()]
    if visible != [args.expected_gpu_uuid]:
        raise RuntimeError("Physical H100 UUID differs from group assignment")
    sys.path.insert(0, str(RUNTIME))
    sys.path.insert(0, str(RUNNER))
    from aligned_backend import H100Backend
    from aligned_selector import bind_aligned, load_group
    from reuse_forward import install_on_frozen_inference
    from graphcast import sparse_transformer
    from graphcast import denoiser, icosahedral_mesh
    from bw_vertex_anchor_adapter_060 import install_bw_vertex_anchor
    inference = importlib.import_module("gencast_jax.inference")
    if sha(Path(inference.__file__)) != EXPECTED_INFERENCE_SHA:
        raise RuntimeError("Imported inference differs from fixed source")
    # The clean source and config bytes remain fixed. Its imported version
    # guard is adapted in memory to the explicitly qualified runtime only.
    if inference.EXPECTED_JAX_VERSION != "0.4.34":
        raise RuntimeError("Unexpected clean source version guard")
    inference.EXPECTED_JAX_VERSION = "0.6.0"
    backend = H100Backend(jax, jnp)
    group = load_group(args.group)
    cache_meta_sha = "169d1aacaa177bfeab62eb642f18af5c8e286e8c6ec9b271975958553f2c9a66"
    cache_npz_sha = "369523652ae823057e08b8e1145aacb4f77e5e153b5b5db3c0ad2b9b3b2bc412"
    audit = dict(schema="gencast.aligned.precision_audit.v1", status="RUNNING", passed=False,
                 platform="h100", group=args.group, k4_policy=args.k4_policy,
                 source_manifest_sha256=EXPECTED_SOURCE_SHA, inference_sha256=EXPECTED_INFERENCE_SHA,
                 runtime_manifest_sha256=EXPECTED_RUNTIME_SHA, runtime_files_sha256=runtime["files"],
                 group_config_sha256=sha(RUNTIME / (args.group + ".json")),
                 qualification_result_sha256=sha(gate),
                 graph_cache_manifest_sha256=cache_meta_sha,
                 graph_cache_npz_sha256=cache_npz_sha,
                 graph_cache_adapter_sha256=sha(TASK / "h100/bw_vertex_anchor_adapter_060.py"),
                 graph_anchor_cpu_gate_sha256=sha(TASK / "h100/graph-cpu-060.json"),
                 cpu_abi_smoke_sha256=EXPECTED_CPU_ABI_SHA,
                 prng_cpu_equality_sha256=EXPECTED_PRNG_SHA,
                 build_manifest_sha256=EXPECTED_BUILD_SHA,
                 jax=jax.__version__, jaxlib=jaxlib.__version__,
                 jax_cuda12_plugin=package_metadata.version("jax-cuda12-plugin"),
                 jax_cuda12_pjrt=package_metadata.version("jax-cuda12-pjrt"),
                 jax_threefry_partitionable=False,
                 jax_default_prng_impl="threefry2x32",
                 inference_version_guard_override="0.6.0_in_memory_after_clean_sha",
                 graph_cache_method="canonical_vertices_original_builders",
                 algorithm="native_JAX_HIGH", bilateral_software_RNE=False,
                 jax_default_matmul_precision="highest", NVIDIA_TF32_OVERRIDE=None,
                 av_layout="upstream", parameter_binding="closed", dpm_loop_lower="static",
                 rollout_state_residency="device", compile_count=0, lower_count=0,
                 compile_completed=False, persistent_compilation_cache=False,
                 compiled_executable_export=False, seed=20260828, member=0, weather_steps=30,
                 started_at_utc=datetime.now(timezone.utc).isoformat())
    audit_path = args.run_dir / "output/precision-audit.json"
    write(audit_path, audit)

    def on_compile(_compiled):
        # Compile metadata is optional evidence. Never discard a successfully
        # compiled executable because writing this small observer failed.
        audit["compile_count"] = adapter.audit["actual_compile_count"]
        audit["compile_completed"] = True
        audit["compiled_executable_export"] = False
        try:
            write(audit_path, audit)
        except BaseException as error:
            audit["optional_compile_observer_error"] = repr(error)
            print(json.dumps({"event": "compile_observer_failed",
                              "error_type": type(error).__name__,
                              "inference_continues": True}), file=sys.stderr, flush=True)

    adapter = install_on_frozen_inference(inference, audit=audit, on_first_compile=on_compile)
    original_bind = inference._prepare_forward_parameter_binding
    wrapped = False

    class Jitted:
        def __init__(self, value):
            self.value = value

        def lower(self, *values, **kwargs):
            with bind_aligned(sparse_transformer, group=args.group, backend=backend,
                              k4_policy=args.k4_policy) as trace:
                lowered = self.value.lower(*values, **kwargs)
            report = trace.to_dict()
            if report["coverage_passed"] is not True:
                raise RuntimeError("Selected operator trace incomplete")
            write(args.run_dir / "output/aligned-trace.json", report)
            audit["lower_count"] = adapter.audit["actual_lower_count"]
            write(audit_path, audit)
            return lowered

    def bind(**kwargs):
        nonlocal wrapped
        if kwargs.get("mode") != "closed" or str(jax.config.jax_default_matmul_precision) != "highest":
            raise RuntimeError("Original closed binding or global highest changed")
        result = original_bind(**kwargs)
        if not wrapped:
            adapter.jitted = Jitted(adapter.jitted)
            wrapped = True
        return result

    inference._prepare_forward_parameter_binding = bind
    model_argv = ["--platform", "h100", "--device-id", "0", "--steps", "30",
                  "--asset-root", args.asset_root, "--output-dir", str(args.run_dir / "output"),
                  "--seed", "20260828", "--matmul-precision", "highest",
                  "--parameter-binding", "closed", "--dpm-loop-lower-binding", "static",
                  "--rollout-state-residency", "device", "--hygon-xf32-av-layout", "upstream",
                  "--verify-assets", "md5", "--heartbeat-seconds", "30"]
    try:
        with install_bw_vertex_anchor(
                denoiser, icosahedral_mesh,
                directory=args.graph_cache_dir,
                cpu_gate_path=TASK / "h100/graph-cpu-060.json",
                expected_source_manifest_sha256=EXPECTED_SOURCE_SHA) as graph_report:
            code = inference.main(model_argv)
        write(args.run_dir / "output/graph-cache-load.json", graph_report)
        if graph_report["passed"] is not True or graph_report["model_arrays_matched"] != 36:
            raise RuntimeError("BW canonical vertices did not reproduce 36 original-builder leaves")
        if (code != 0 or audit["lower_count"] != 1 or audit["compile_count"] != 1
                or audit["compile_completed"] is not True or adapter.audit["executable_reuse_count"] != 0):
            raise RuntimeError("Original whole-model single compile/30-step contract failed")
        summary = json.loads((args.run_dir / "output/summary.json").read_text())
        if (summary.get("status") != "COMPLETED" or summary.get("steps") != 30
                or len(summary.get("step_records", [])) != 30
                or not (args.run_dir / "output/COMPLETED").is_file()):
            raise RuntimeError("Original 30-step output incomplete")
        audit.update(status="COMPLETED", passed=True,
                     completed_at_utc=datetime.now(timezone.utc).isoformat())
        write(audit_path, audit)
        evidence = dict(schema="gencast.selective_aligned.run.v1", status="COMPLETED",
                        group=args.group, platform="h100", k4_policy=args.k4_policy,
                        source_manifest_sha256=EXPECTED_SOURCE_SHA,
                        runtime_manifest_sha256=EXPECTED_RUNTIME_SHA,
                        runtime_files_sha256=runtime["files"],
                        group_config_sha256=sha(RUNTIME / (args.group + ".json")),
                        selected_module_names=sorted(group["selected_linears"]),
                        qk_blocks=sorted(group["qk_blocks"]),
                        algorithm="native_JAX_HIGH", bilateral_software_RNE=False,
                        NVIDIA_TF32_OVERRIDE=None,
                        graph_cache_manifest_sha256=cache_meta_sha,
                        graph_cache_npz_sha256=cache_npz_sha,
                        graph_cache_adapter_sha256=sha(TASK / "h100/bw_vertex_anchor_adapter_060.py"),
                        graph_anchor_cpu_gate_sha256=sha(TASK / "h100/graph-cpu-060.json"),
                        cpu_abi_smoke_sha256=EXPECTED_CPU_ABI_SHA,
                        prng_cpu_equality_sha256=EXPECTED_PRNG_SHA,
                        build_manifest_sha256=EXPECTED_BUILD_SHA,
                        jax=jax.__version__, jaxlib=jaxlib.__version__,
                        jax_cuda12_plugin=package_metadata.version("jax-cuda12-plugin"),
                        jax_cuda12_pjrt=package_metadata.version("jax-cuda12-pjrt"),
                        jax_threefry_partitionable=False,
                        jax_default_prng_impl="threefry2x32",
                        graph_cache_method="canonical_vertices_original_builders",
                        graph_cache_load=dict(path="output/graph-cache-load.json",
                                              sha256=sha(args.run_dir / "output/graph-cache-load.json")),
                        precision_gate=dict(path="qualification/accepted.json", sha256=sha(gate), passed=True),
                        trace=dict(path="output/aligned-trace.json",
                                   sha256=sha(args.run_dir / "output/aligned-trace.json")),
                        summary=dict(path="output/summary.json",
                                     sha256=sha(args.run_dir / "output/summary.json")),
                        prediction_zarr="output/prediction.zarr")
        write(args.run_dir / "aligned-run-evidence.json", evidence)
        return 0
    except BaseException as error:
        audit.update(status="FAILED", passed=False, error=repr(error))
        write(audit_path, audit)
        raise
    finally:
        inference._prepare_forward_parameter_binding = original_bind


if __name__ == "__main__":
    raise SystemExit(main())
