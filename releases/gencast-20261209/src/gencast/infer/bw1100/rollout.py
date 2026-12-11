#!/usr/bin/env python3
"""Run the official 30-step GenCast rollout with one qualified QK backend."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]

from h3_port import qk_comparison as rectangular_backend, rectangular
from h3_port.edge_projection import reuse_node_projections
from h3_port.noise_grid import reuse_grid
from h3_port.profile import capture_steps
from h3_port.qualify_qk import qualify
from h3_port.static_geometry import install as install_static_geometry

PORT = ROOT / "h3_port"
BASE = Path(__file__).resolve().with_name("official.py")
BASE_CONTROL_SHA = "a360ec586e24a456d0d9ba562fd19846832d772280a78491cf8f7fe86e935272"
PRIVATE_LIBRARY_SHA = "d5c17186cfa4b46d304f083b6800d3d87954da35c210b67bd760e15dfc911002"
DETERMINISTIC_FLAGS = (
    "--xla_gpu_exclude_nondeterministic_ops=true "
    "--xla_disable_hlo_passes=horizontal_loop_fusion"
)
FLAGTREE_FLAGS = "--xla_disable_hlo_passes=horizontal_loop_fusion"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_base(path=BASE.parent):
    if sha(path / "official.py") != BASE_CONTROL_SHA:
        raise RuntimeError("Verified native-FP32 control helper changed")
    spec = importlib.util.spec_from_file_location(
        "_aligned_clean_source_control", path / "official.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_runtime():
    manifest_path = ROOT / "gencast/infer/runtime/runtime-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for relative, digest in manifest["files"].items():
        if sha(manifest_path.parent / relative) != digest:
            raise RuntimeError("Shared aligned runtime changed: " + relative)
    return manifest


def validate_fast_gate(report, hcu):
    sys.path.insert(0, str(ROOT / "gencast/infer"))
    from runtime.aligned_selector import call_specs

    expected = {case["case_id"]: case for case in call_specs("QK", k4_policy="pad32")}
    if not (
        report.get("passed") is True
        and report.get("GPU_executed") is True
        and report.get("schema") == "gencast.aligned.bw.all_shapes_head_tail.v1"
        and report.get("runtime_manifest_sha256")
        == sha(ROOT / "gencast/infer/runtime/runtime-manifest.json")
        and report.get("library_sha256") == PRIVATE_LIBRARY_SHA
        and str(report.get("physical_hcu")) == str(hcu)
        and report.get("process_ROCBLAS_MATH_MODE", "missing") is None
        and report.get("k4_policy") == "pad32"
        and report.get("group") == "QK"
    ):
        raise RuntimeError("Actual all-shape precision gate contract did not pass")
    cases = report.get("cases", [])
    if len(cases) != 1 or {case["case_id"] for case in cases} != set(expected):
        raise RuntimeError("Only QK selected geometries required")
    for actual in cases:
        case = expected[actual["case_id"]]
        fields = {
            "native_lhs_shape": "lhs_shape",
            "native_rhs_shape": "rhs_shape",
            "native_output_shape": "output_shape",
            "B": "B",
            "M": "M",
            "N": "N",
            "K": "K",
            "effective_K": "effective_K",
            "kind": "kind",
            "canonical_layout": "canonical_layout",
        }
        if not actual.get("passed") or any(
            actual.get(key) != case[value] for key, value in fields.items()
        ):
            raise RuntimeError("Native shape gate mismatch: " + case["case_id"])
        witnesses = actual.get("witnesses", [])
        expected_positions = {
            ("lhs", 0),
            ("rhs", 0),
            ("lhs", case["K"] - 1),
            ("rhs", case["K"] - 1),
        }
        if (
            len(witnesses) != 4
            or {
                (witness["side"], witness["original_K_position"])
                for witness in witnesses
            }
            != expected_positions
        ):
            raise RuntimeError("Both-side original head/tail witnesses missing")
        for witness in witnesses:
            for name, value in (
                ("raw_private_XF32", 1.0),
                ("bilateral_RNE_private_XF32", 1 + 2**-10),
            ):
                item = witness[name]
                if not (
                    item.get("passed") is True
                    and item.get("min") == value
                    and item.get("max") == value
                    and item.get("expected") == value
                ):
                    raise RuntimeError(
                        "Silent FP32 fallback or RNE mismatch: " + case["case_id"]
                    )
    return True


def validate_flagtree_gate(report, hcu, library, compiled_dir):
    receipt = json.loads((compiled_dir / "compiled.json").read_text())
    if not (
        report.get("status") == "PASSED"
        and report.get("passed") is True
        and report.get("GPU_executed") is True
        and str(report.get("physical_hcu")) == str(hcu)
        and report.get("flagTree_QK_HCU_launches") == 6
        and report.get("hsaco_sha256") == receipt["hsaco_sha256"]
        and report.get("hsaco_sha256") == sha(compiled_dir / "qk.hsaco")
        and report.get("library_sha256") == sha(library)
        and report.get("instruction_kinds") == ["v_mmac_f32_16x16x8_tf32"]
        and len(report.get("witnesses", [])) == 6
        and all(witness.get("passed") for witness in report["witnesses"])
    ):
        raise RuntimeError("Same-card FlagTree XF32 qualification did not pass")


def verify_qk_custom_calls(module, expected, target):
    pending = [module.operation]
    qk_calls = 0
    while pending:
        operation = pending.pop()
        if operation.name == "stablehlo.custom_call":
            called = str(operation.attributes["call_target_name"]).strip('"')
            qk_calls += called == target
        pending.extend(
            child.operation
            for region in operation.regions
            for block in region.blocks
            for child in block.operations
        )
    if qk_calls != expected:
        raise RuntimeError(
            f"Expected {expected} FlagTree QK calls in StableHLO, got {qk_calls}"
        )
    return qk_calls


def check_av_calls(module, expected_per_width):
    """Verify P comes from the qualified RNE store and V retains its 8/10-bit reduction."""
    from jaxlib.mlir import ir
    from h3_port.fused_softmax import TARGET as softmax_target
    from gencast.infer.runtime.vendor.selective_xf32_ffi import TARGET as av_target

    counts = dict.fromkeys(rectangular.BUCKETS, 0)
    stack = [module.operation]
    while stack:
        op = stack.pop()
        stack.extend(child.operation for region in op.regions for block in region.blocks for child in block.operations)
        if op.name != "stablehlo.custom_call" or ir.StringAttr(op.attributes["call_target_name"]).value != av_target:
            continue
        lhs, rhs = op.operands
        batch, queries, width = ir.RankedTensorType(lhs.type).shape
        if (batch != rectangular.BUCKETS.get(width) or queries != rectangular.QUERY
                or list(ir.RankedTensorType(rhs.type).shape) != [batch, width, rectangular.DEPTH]):
            raise ValueError("Unexpected operands for the private AV call")
        rounding = rhs.owner.operation
        while rounding.name in ("stablehlo.reshape", "stablehlo.transpose"):
            rounding = rounding.operands[0].owner.operation
        if (rounding.name != "stablehlo.reduce_precision"
                or ir.IntegerAttr(rounding.attributes["exponent_bits"]).value != 8
                or ir.IntegerAttr(rounding.attributes["mantissa_bits"]).value != 10):
            raise ValueError("V must retain its explicit RNE")
        producer = lhs.owner.operation
        while producer.name in ("stablehlo.reshape", "stablehlo.transpose"):
            producer = producer.operands[0].owner.operation
        if producer.name != "stablehlo.custom_call" or ir.StringAttr(producer.attributes["call_target_name"]).value != softmax_target:
            raise ValueError("RNE of P must take the fused FP32 softmax output")
        counts[width] += 1
    if counts != dict.fromkeys(rectangular.BUCKETS, expected_per_width):
        raise ValueError(f"Missing or unexpected XF32 AV calls: {counts}")
    return counts


def model_argv(args):
    return [
        "--platform",
        "hygon",
        "--device-id",
        str(args.hcu),
        "--asset-root",
        str(args.asset_root),
        "--output-dir",
        str(args.run_dir / "output"),
        "--steps",
        str(args.steps),
        "--seed",
        "20260828",
        "--matmul-precision",
        "highest",
        "--parameter-binding",
        "closed",
        "--dpm-loop-lower-binding",
        "static",
        "--rollout-state-residency",
        "device",
        "--hygon-xf32-av-layout",
        "upstream",
        "--verify-assets",
        "md5",
        "--heartbeat-seconds",
        "30",
    ]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["QK"], required=True)
    parser.add_argument("--k4-policy", choices=["pad32"], default="pad32")
    parser.add_argument("--hcu", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--fast-gate", type=Path, required=True)
    parser.add_argument("--fp32-gate", type=Path, required=True)
    parser.add_argument(
        "--flagtree-qk",
        choices=("off", "on"),
        default="off",
        help="Use FlagTree/FlagOS QK when 'on' (default: off)",
    )
    parser.add_argument(
        "--deterministic",
        choices=("off", "on"),
        default="off",
        help="Enable deterministic XLA when 'on' (default: off)",
    )
    parser.add_argument(
        "--compiled-dir",
        type=Path,
        default=ROOT / "native/bw1100/flagtree/compile-a2",
    )
    parser.add_argument("--steps", choices=(3, 30), type=int, default=30)
    parser.add_argument("--profile-step", action="append", type=int, default=[])
    parser.add_argument("--profiler", choices=("jax", "hipprof"), default="jax")
    parser.add_argument("--verify-assets-only", action="store_true")
    parser.add_argument("--run", action="store_true")
    return parser.parse_args(argv)


def configure_process(args):
    if "ROCBLAS_MATH_MODE" in os.environ or "jax" in sys.modules:
        raise RuntimeError("Fresh default-FP32 process required")
    flags = None
    if args.deterministic == "on":
        flags = DETERMINISTIC_FLAGS
    elif args.flagtree_qk == "on":
        flags = FLAGTREE_FLAGS
    for name in list(os.environ):
        inherited = name.startswith("GENCAST_") or name in (
            "JAX_PLATFORM_NAME",
            "JAX_COMPILATION_CACHE_DIR",
        )
        if inherited or (name == "XLA_FLAGS" and flags is None):
            os.environ.pop(name, None)
    if flags is not None and os.environ.get("XLA_FLAGS") != flags:
        raise RuntimeError("Unexpected XLA pass configuration")

    allocator = None
    if args.deterministic == "on":
        for name in (
            "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "XLA_PYTHON_CLIENT_ALLOCATOR",
            "TF_FORCE_UNIFIED_MEMORY",
        ):
            os.environ.pop(name, None)
        if (
            os.environ.get("XLA_MODE") != "native"
            or os.environ.get("XLA_CLIENT_MEM_FRACTION") != "0.8"
            or os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") != "true"
        ):
            raise RuntimeError("Unexpected deterministic allocator configuration")
        allocator = {
            name: os.environ.get(name)
            for name in (
                "XLA_MODE",
                "XLA_CLIENT_MEM_FRACTION",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
            )
        }
    elif args.flagtree_qk == "on" and os.environ.get("XLA_MODE") != "native":
        raise RuntimeError("FlagTree inference requires XLA_MODE=native")

    os.environ.update(
        JAX_DEFAULT_MATMUL_PRECISION="highest",
        JAX_ENABLE_COMPILATION_CACHE="false",
        XLA_PYTHON_CLIENT_PREALLOCATE="true" if args.deterministic == "on" else "false",
    )
    return flags, allocator


def main(argv=None):
    args = parse_args(argv)
    if any(not 2 <= step <= args.steps for step in args.profile_step):
        raise ValueError("GPU profiling is restricted to steady rollout steps 2 through N")
    base = load_base()
    base.verify_source(ROOT / "gencast/model", ROOT / "source-manifest.json")
    runtime = verify_runtime()
    flagtree = args.flagtree_qk == "on"
    deterministic = args.deterministic == "on"
    if not flagtree or deterministic:
        raise ValueError("This H3 port uses FlagTree QK with deterministic mode off (B15)")
    algorithm = rectangular_backend.MODE + "_XF32_rectangular"
    if not args.run and not args.verify_assets_only:
        print(
            json.dumps(
                dict(
                    GPU_started=False,
                    group=args.group,
                    k4_policy=args.k4_policy,
                    qk_backend=rectangular_backend.MODE,
                    deterministic=deterministic,
                    model_argv=model_argv(args),
                ),
                indent=2,
            )
        )
        return 0

    xla_flags, allocator = configure_process(args)
    inference = base.load_clean(ROOT / "gencast/model")
    # API compatibility check only; the official model source is not edited.
    inference.EXPECTED_JAX_VERSION = "0.6.0"
    cpu_gate = PORT / "assets/cpu-vertex-gate.json"
    if (
        sha(cpu_gate)
        != "f3687c2c6808e98d02bfb6074568755c0a3bb9a70327db36690e1733fcba587c"
    ):
        raise RuntimeError("Actual 0.6 CPU36 proof changed")
    if args.verify_assets_only:
        return inference.main(model_argv(args) + ["--dry-run"])
    if (args.run_dir / "output").exists():
        raise RuntimeError("Preserve existing model output")

    fast = json.loads(args.fast_gate.read_text())
    fp32 = json.loads(args.fp32_gate.read_text())
    if not (
        fast.get("passed") is True
        and fast.get("GPU_executed") is True
        and str(fast.get("physical_hcu")) == str(args.hcu)
        and fp32.get("passed") is True
        and fp32.get("GPU_executed") is True
        and fp32.get("process_ROCBLAS_MATH_MODE", "missing") is None
        and fp32.get("source_manifest_sha256") == sha(ROOT / "source-manifest.json")
        and fp32.get("physical_hcu") == args.hcu
    ):
        raise RuntimeError("Actual hardware precision gates did not pass")
    if flagtree:
        validate_flagtree_gate(fast, args.hcu, args.library, args.compiled_dir)
    else:
        validate_fast_gate(fast, args.hcu)
        if sha(args.library) != PRIVATE_LIBRARY_SHA:
            raise RuntimeError("Private library changed")

    qualification = dict(
        schema="gencast.aligned.bw.accepted_gate.v1",
        passed=True,
        GPU_executed=True,
        group=args.group,
        platform="bw",
        k4_policy=args.k4_policy,
        physical_hcu=args.hcu,
        process_ROCBLAS_MATH_MODE=None,
        source_manifest_sha256=sha(ROOT / "source-manifest.json"),
        library_sha256=sha(args.library),
        fullshape_fast_gate_sha256=sha(args.fast_gate),
        native_fp32_gate_sha256=sha(args.fp32_gate),
        runtime_manifest_sha256=sha(
            ROOT / "gencast/infer/runtime/runtime-manifest.json"
        ),
        numerical_result=dict(
            path="qualification/fullshape-fast-gate.json", sha256=sha(args.fast_gate)
        ),
        native_fp32_gate_physical_hcu=args.hcu,
        selected_native_shape_records=1,
        head_tail_both_operand_witnesses=4,
        qk_backend=rectangular_backend.MODE,
        deterministic=deterministic,
        scope=(
            "Same-card FlagTree XF32 code object, full-shape bilateral rounding "
            "witnesses and native original-input FP32 controls"
            if flagtree
            else "Fresh same-HCU one full-native selected QK geometry head/tail both-side "
            "chop/RNE min-max qualification, plus native original-input FP32 "
            "qualification; not real-activation model accuracy"
        ),
    )
    if flagtree:
        qualification["hsaco_sha256"] = fast["hsaco_sha256"]
    qualification_dir = args.run_dir / "qualification"
    qualification_dir.mkdir(exist_ok=False)
    shutil.copyfile(args.fast_gate, qualification_dir / "fullshape-fast-gate.json")
    shutil.copyfile(args.fp32_gate, qualification_dir / "native-fp32-gate.json")
    write(qualification_dir / "result.json", qualification)

    import jax
    import jax.numpy as jnp
    import jaxlib

    if jax.__version__ != "0.6.0" or jaxlib.__version__ != "0.6.0":
        raise RuntimeError("Actual runtime must use the JAX/jaxlib 0.6.0 base")
    native_debug_options = None
    if deterministic:
        from jaxlib import xla_client

        options = xla_client.CompileOptions()
        native_debug_options = str(options.executable_build_options.debug_options)
        required_options = (
            "xla_gpu_exclude_nondeterministic_ops: true",
            "xla_gpu_enable_scatter_determinism_expander: true",
            'xla_disable_hlo_passes: "horizontal_loop_fusion"',
        )
        if any(flag not in native_debug_options for flag in required_options):
            raise RuntimeError("Effective native deterministic debug options differ")
    jax.config.update("jax_threefry_partitionable", False)
    jax.config.update("jax_default_prng_impl", "threefry2x32")
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_compilation_cache", False)

    sys.path.insert(0, str(ROOT / "gencast/infer"))
    from runtime import aligned_selector
    from gencast.infer.runtime.vendor import selective_xf32_ffi as xf32

    av_library = ROOT / "native/bw1100/libgencast_selective_xf32_ffi.so"
    if os.environ.get("NP104_MODEL") != "candidate" or sha(av_library) != PRIVATE_LIBRARY_SHA:
        raise ValueError("XF32 AV requires the qualified private library and fused FP32 softmax")
    xf32.register(av_library)

    backend = rectangular_backend.RectangularBackend(jax, jnp, PORT / "artifacts")
    TARGET = rectangular_backend.TARGET
    group = aligned_selector.load_group(args.group)
    rect_gate_path = qualification_dir / "rectangular-qk.json"
    write(rect_gate_path, {"passed": True, "physical_hcu": args.hcu,
                          "backend": backend.metadata(), "buckets": qualify(backend)})

    from graphcast import denoiser, icosahedral_mesh, samplers_utils, sparse_transformer

    audit = dict(
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        jax_threefry_partitionable=False,
        jax_default_prng_impl="threefry2x32",
        cpu_graph_gate_sha256=sha(cpu_gate),
        cpu_graph_gate_scope=(
            "Readonly reuse of actual0.6 20261030 CPU36 proof, same environment/source/"
            "canonical vertices; model still checks36 leaves during this run"
        ),
        schema="gencast.aligned.precision_audit.v1",
        passed=False,
        status="RUNNING",
        platform="bw",
        group=args.group,
        k4_policy=args.k4_policy,
        source_manifest_sha256=sha(ROOT / "source-manifest.json"),
        inference_sha256=base.INFERENCE_SHA,
        runtime_manifest_sha256=sha(
            ROOT / "gencast/infer/runtime/runtime-manifest.json"
        ),
        runtime_files_sha256=runtime["files"],
        group_config_sha256=sha(
            ROOT / "gencast/infer/runtime" / (args.group + ".json")
        ),
        algorithm=algorithm,
        rectangular_qk_gate_sha256=sha(rect_gate_path),
        model_optimizations=["static_graph", "noise_grid", "node_projection_reuse", "packed_qkv", "rectangular_attention"],
        rectangular_plan_sha256=rectangular.PLAN_SHA,
        rectangular_qk_artifacts=backend.metadata(),
        bilateral_software_RNE=True,
        nonselected_precision="FP32 including Linear",
        av_precision="single XF32 product, FP32 accumulation",
        av_explicit_rne=True,
        av_p_rne_location="masked softmax output store",
        av_library_sha256=PRIVATE_LIBRARY_SHA,
        jax_default_matmul_precision="highest",
        ROCBLAS_MATH_MODE=None,
        av_layout="tile/head batched GEMM",
        parameter_binding="closed",
        dpm_loop_lower="static",
        rollout_state_residency="device",
        compile_count=0,
        lower_count=0,
        compile_completed=False,
        persistent_compilation_cache=False,
        compiled_executable_export=False,
        qualification_result_sha256=sha(qualification_dir / "result.json"),
        seed=20260828,
        member=0,
        weather_steps=args.steps,
        qk_backend=rectangular_backend.MODE,
        deterministic=deterministic,
        xla_flags=xla_flags,
        allocator_environment=allocator,
    )
    if deterministic:
        audit.update(
            native_debug_options=native_debug_options,
            xla_gpu_exclude_nondeterministic_ops=True,
            xla_gpu_enable_scatter_determinism_expander=True,
        )

    def save():
        write(args.run_dir / "output/precision-audit.json", audit)

    original = inference._prepare_forward_parameter_binding

    class Lowered:
        def __init__(self, value):
            self.value = value

        def compile(self):
            if audit["compile_count"]:
                raise RuntimeError("Only one whole-model compile allowed")
            audit["compile_count"] += 1
            started = time.perf_counter()
            compiled = self.value.compile()
            audit.update(
                compile_completed=True,
                backend_compile_seconds=time.perf_counter() - started,
            )
            save()
            def execute(*call_args, **call_kwargs):
                before = backend.launch_count()
                result = jax.block_until_ready(compiled(*call_args, **call_kwargs))
                launches = backend.launch_count() - before
                # 16 blocks × 4 buckets × 39 or 40 denoiser calls per weather step.
                if launches not in (2496, 2560):
                    raise RuntimeError(
                        f"Unexpected FlagTree QK kernel count: {launches}"
                    )
                audit.setdefault("rectangular_qk_launches_per_step", []).append(launches)
                save()
                return result

            return execute

    class Jitted:
        def __init__(self, value):
            self.value = value

        def lower(self, *lower_args, **lower_kwargs):
            if audit["lower_count"]:
                raise RuntimeError("Only one lowering allowed")
            audit["lower_count"] += 1
            started = time.perf_counter()
            with (
                reuse_node_projections() as edge_hits,
                aligned_selector.bind_aligned(
                    sparse_transformer, group=args.group, backend=backend,
                    k4_policy=args.k4_policy, require_all_targets_seen=False,
                ) as trace,
                rectangular.install(sparse_transformer, aligned_selector, backend,
                                    PORT / "assets/rect-plan") as attention_hits,
            ):
                value = self.value.lower(*lower_args, **lower_kwargs)
            report = trace.to_dict()
            expected = dict.fromkeys(group["qk_blocks"], 2)
            if (
                dict(attention_hits) != expected or edge_hits != {"mesh2grid": 2, "grid2mesh": 2}
                or any(report[name] for name in ("linear_calls", "fast_linear_calls", "qk_calls", "raw_av_calls"))
            ):
                raise RuntimeError("Incomplete or mixed H3 rectangular trace coverage")
            report.update(
                coverage_passed=True,
                rectangular_attention_calls=dict(attention_hits),
                factored_edge_projection_calls=dict(edge_hits),
                packed_qkv=True,
                av_precision="single XF32 product, bilateral explicit RNE",
                av_stablehlo_calls_by_key_width=check_av_calls(
                    value.compiler_ir("stablehlo"), sum(attention_hits.values())
                ),
                softmax_variant=os.environ["NP104_MODEL"],
                fused_softmax_stablehlo_calls=verify_qk_custom_calls(
                    value.compiler_ir("stablehlo"),
                    sum(attention_hits.values()) * len(rectangular.BUCKETS) if os.environ["NP104_MODEL"] == "candidate" else 0,
                    "gencast_masked_softmax_rne_np104"
                ),
                rectangular_qk_stablehlo_calls=verify_qk_custom_calls(
                    value.compiler_ir("stablehlo"), sum(attention_hits.values()) * len(rectangular.BUCKETS), TARGET
                ),
            )
            write(args.run_dir / "output/aligned-trace.json", report)
            audit.update(
                lowering_seconds=time.perf_counter() - started,
                trace_coverage_passed=True,
            )
            save()
            return Lowered(value)

    def bind(**kwargs):
        if (
            kwargs["mode"] != "closed"
            or str(jax.config.jax_default_matmul_precision) != "highest"
            or "ROCBLAS_MATH_MODE" in os.environ
        ):
            raise RuntimeError("Aligned model precision/ABI changed")
        value, bound = original(**kwargs)
        return Jitted(value), bound

    inference._prepare_forward_parameter_binding = bind
    try:
        with (
            install_static_geometry(
                denoiser, icosahedral_mesh, directory="/canonical", cpu_gate_path=cpu_gate,
                expected_source_manifest_sha256=sha(ROOT / "source-manifest.json"),
            ) as vertex_report,
            reuse_grid(samplers_utils) as noise_report,
            capture_steps(
                inference, jax, args.run_dir / "profiles", set(args.profile_step), profiler=args.profiler
            ) as captured,
        ):
            result = inference.main(model_argv(args))
        if noise_report["grid_builds"] != 1 or noise_report["grid_hits"] < 1:
            raise RuntimeError("Expected reuse of the H3 spherical-harmonic grid")
        vertex_report["noise_grid"] = noise_report
        write(args.run_dir / "output/vertex-anchor.json", vertex_report)
        if (
            vertex_report["passed"] is not True
            or vertex_report["model_arrays_matched"] != 36
        ):
            raise RuntimeError("Actual model graph identity did not pass")
        if (
            result != 0
            or audit["compile_count"] != 1
            or audit["lower_count"] != 1
            or not audit["compile_completed"]
        ):
            raise RuntimeError("Single-compile inference did not complete")
        if flagtree and len(audit.get("rectangular_qk_launches_per_step", [])) != args.steps:
            raise RuntimeError("Missing runtime QK launch coverage")
        if captured != set(args.profile_step):
            raise RuntimeError("GPU profiling missed a requested weather step")
        audit.update(
            passed=True, status="COMPLETED", gpu_profile_steps=sorted(captured), gpu_profiler=args.profiler
        )
        if flagtree:
            audit["b15_reference_hsaco_sha256"] = fast["hsaco_sha256"]
            audit["rectangular_hsaco_sha256"] = backend.artifacts
        save()
        evidence = dict(
            schema="gencast.selective_aligned.run.v1",
            status="COMPLETED",
            group=args.group,
            platform="bw",
            k4_policy=args.k4_policy,
            source_manifest_sha256=sha(ROOT / "source-manifest.json"),
            runtime_manifest_sha256=sha(
                ROOT / "gencast/infer/runtime/runtime-manifest.json"
            ),
            runtime_files_sha256=runtime["files"],
            group_config_sha256=sha(
                ROOT / "gencast/infer/runtime" / (args.group + ".json")
            ),
            selected_module_names=sorted(group["selected_linears"]),
            qk_blocks=sorted(group["qk_blocks"]),
            algorithm=algorithm,
            bilateral_software_RNE=True,
            qk_backend=rectangular_backend.MODE,
            deterministic=deterministic,
            precision_gate=dict(
                path="qualification/result.json",
                sha256=sha(qualification_dir / "result.json"),
                passed=True,
            ),
            trace=dict(
                path="output/aligned-trace.json",
                sha256=sha(args.run_dir / "output/aligned-trace.json"),
            ),
            summary=dict(
                path="output/summary.json",
                sha256=sha(args.run_dir / "output/summary.json"),
            ),
            prediction_zarr="output/prediction.zarr",
        )
        write(args.run_dir / "aligned-run-evidence.json", evidence)
        return 0
    finally:
        inference._prepare_forward_parameter_binding = original


if __name__ == "__main__":
    raise SystemExit(main())
