#!/usr/bin/env python3
"""Load the exact H100 official Python snapshot on BW; no private math hooks."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
INFERENCE_SHA = "4b5a52a205daedb1baa8b90434f13031f7659eed9abf6b1655fc5f199fe9f7dc"
PRIVATE_TOKENS = ("p5a_runtime", "p5b_runtime", "rne_xf32", "selective_xf32",
                  "grid_decoder_strict", "conditioning_strict_ffi", "noise_encoder_strict_ffi",
                  "spectral_inverse_strict_ffi", "strict_spectral_runtime", "selective_policy")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def verify_source(project, manifest_path):
    project = Path(project).resolve()
    manifest = json.loads(Path(manifest_path).read_text())
    actual_sources={str(p.relative_to(project)).replace('\\','/') for p in project.rglob('*')
                    if p.is_file() and p.suffix in ('.py','.json')}
    if actual_sources != set(manifest['files']):
        raise RuntimeError('Unexpected or missing source/config files in clean project')
    for relative, item in manifest["files"].items():
        path = (project / relative).resolve()
        if not path.is_relative_to(project) or sha(path) != item["sha256"]:
            raise RuntimeError("Clean H100 source snapshot changed: " + relative)
    inference = project / "src/gencast_jax/inference.py"
    if sha(inference) != INFERENCE_SHA:
        raise RuntimeError("Original official inference identity changed")
    # Private FFI modules are physically absent from this clean package.
    expected_glue = {"__init__.py", "inference.py", "contract.py", "attention_runtime.py", "dpm_solver_runtime.py"}
    actual = {p.name for p in (project / "src/gencast_jax").glob("*.py")}
    if actual != expected_glue:
        raise RuntimeError("Unexpected runtime glue files in clean source package")
    return manifest


def forbidden_imports():
    return sorted(name for name in sys.modules if any(token in name.lower() for token in PRIVATE_TOKENS))


def load_clean(project):
    if any(name == "gencast_jax" or name.startswith("gencast_jax.") for name in sys.modules):
        raise RuntimeError("Clean inference requires a fresh Python process")
    project = Path(project).resolve()
    sys.path[:0] = [str(project / "src/third_party/weathernext"), str(project / "src")]
    module = importlib.import_module("gencast_jax.inference")
    if Path(module.__file__).resolve() != project / "src/gencast_jax/inference.py":
        raise RuntimeError("Import escaped the clean task project")
    if forbidden_imports():
        raise RuntimeError("Private numerical hook imported: " + repr(forbidden_imports()))
    return module


def model_argv(args):
    return ["--platform", "hygon", "--device-id", str(args.hcu), "--asset-root", str(args.asset_root),
            "--output-dir", str(args.output_dir), "--steps", "30", "--seed", "20260828",
            "--matmul-precision", "highest", "--parameter-binding", "closed", "--dpm-loop-lower-binding", "static",
            "--rollout-state-residency", "device", "--hygon-xf32-av-layout", "upstream",
            "--verify-assets", "md5", "--heartbeat-seconds", "30"]


def install_compile_observer(inference, audit, output_dir):
    """Preserve the compiled executable; observe timings/counts without export."""
    original = inference._prepare_forward_parameter_binding
    def optional_save():
        try:
            write_json(Path(output_dir) / "precision-audit.json", audit)
        except BaseException as exc:
            audit["optional_observer_error"] = type(exc).__name__
    class Lowered:
        def __init__(self, value):
            self.value = value
        def compile(self):
            if audit["compile_count"] != 0:
                raise RuntimeError("Only one whole-model backend compile is allowed")
            audit["compile_count"] += 1
            started = time.perf_counter()
            compiled = self.value.compile()
            audit["backend_compile_seconds"] = time.perf_counter() - started
            audit["compile_completed"] = True
            # Never inspect compiled.as_text/hlo_modules/cost_analysis/serialization.
            optional_save()
            return compiled
    class Jitted:
        def __init__(self, value):
            self.value = value
        def lower(self, *args, **kwargs):
            if audit["lower_count"] != 0:
                raise RuntimeError("Only one whole-model lowering is allowed")
            audit["lower_count"] += 1
            started = time.perf_counter()
            value = self.value.lower(*args, **kwargs)
            audit["lowering_seconds"] = time.perf_counter() - started
            if forbidden_imports():
                raise RuntimeError("Private hook imported while tracing: " + repr(forbidden_imports()))
            audit["private_modules_after_lowering"] = []
            optional_save()
            return Lowered(value)
    def bind(**kwargs):
        if kwargs["mode"] != "closed":
            raise RuntimeError("FP32 reference ABI must match H100 closed parameter binding")
        module = kwargs["jax_module"]
        audit.update(jax_default_matmul_precision=str(module.config.jax_default_matmul_precision),
                     jax_enable_x64=bool(module.config.jax_enable_x64),
                     ROCBLAS_MATH_MODE=os.environ.get("ROCBLAS_MATH_MODE"))
        if audit["jax_default_matmul_precision"] != "highest" or audit["ROCBLAS_MATH_MODE"] is not None:
            raise RuntimeError("Effective FP32 process precision changed")
        if forbidden_imports():
            raise RuntimeError("Private hooks became active before binding")
        value, bound = original(**kwargs)
        return Jitted(value), bound
    inference._prepare_forward_parameter_binding = bind
    return original


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=HERE / "project")
    p.add_argument("--source-manifest", type=Path, default=HERE / "source-manifest.json")
    p.add_argument("--asset-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--qualification", type=Path)
    p.add_argument("--hcu", type=int, required=True)
    p.add_argument("--verify-assets-only", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args(argv)
    if not 0 <= args.hcu <= 15:
        raise RuntimeError("Explicit physical HCU0..15 required")
    verify_source(args.project, args.source_manifest)
    plan = dict(status="PLAN_ONLY", GPU_started=False, model_argv=model_argv(args),
                source_manifest_sha256=sha(args.source_manifest), inference_sha256=INFERENCE_SHA,
                private_rne_or_ffi_calls=0, xf32_calls=0, whole_model_compile_allowed=1,
                process_math_mode="unset", compiled_executable_export=False)
    if not args.run and not args.verify_assets_only:
        print(json.dumps(plan, indent=2)); return 0
    if "jax" in sys.modules or "ROCBLAS_MATH_MODE" in os.environ:
        raise RuntimeError("FP32 process must start fresh with ROCBLAS_MATH_MODE truly absent")
    for name in list(os.environ):
        if name.startswith("GENCAST_") or name in ("JAX_PLATFORM_NAME", "JAX_COMPILATION_CACHE_DIR", "XLA_FLAGS"):
            os.environ.pop(name, None)
    os.environ.update(JAX_DEFAULT_MATMUL_PRECISION="highest", JAX_ENABLE_COMPILATION_CACHE="false",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false")
    inference = load_clean(args.project)
    if args.verify_assets_only:
        return inference.main(model_argv(args) + ["--dry-run"])
    if args.output_dir.exists():
        raise RuntimeError("Output already exists; preserve previous run")
    if args.qualification is None:
        raise RuntimeError("Numerically passed original-FP32 qualification is required")
    gate = json.loads(args.qualification.read_text())
    if not (gate.get("passed") is True and gate.get("GPU_executed") is True
            and gate.get("process_ROCBLAS_MATH_MODE", "missing") is None
            and gate.get("source_manifest_sha256") == sha(args.source_manifest)
            and gate.get("physical_hcu") == args.hcu):
        raise RuntimeError("Actual original-FP32 numerical qualification did not pass this contract")
    audit = dict(schema="gencast.bw_native_full_fp32.precision_audit.v1", passed=False,
                 source_manifest_sha256=sha(args.source_manifest), inference_sha256=INFERENCE_SHA,
                 qualification_result_sha256=sha(args.qualification),
                 jax_default_matmul_precision="highest", ROCBLAS_MATH_MODE=None,
                 manual_RNE10_in_model_path=False, private_rne_or_ffi_calls=0, xf32_calls=0,
                 private_call_counter_scope="Proven source-route exclusion; no private modules exist/import; not physical GPU instruction counts",
                 x3_flags=dict(QK=0, AV=0, MLP=0), private_modules_before_model=[],
                 parameter_binding="closed", dpm_loop_lower="static", rollout_state_residency="device",
                 av_layout="upstream", seed=20260828, member=0, weather_steps=30,
                 compile_count=0, lower_count=0, compile_completed=False,
                 persistent_compilation_cache=False, compiled_executable_export=False)
    original = install_compile_observer(inference, audit, args.output_dir)
    try:
        result = inference.main(model_argv(args))
        if result != 0 or audit["compile_count"] != 1 or audit["lower_count"] != 1 or not audit["compile_completed"]:
            raise RuntimeError("Official inference/one-compile contract did not complete")
        audit.update(passed=True, completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(args.output_dir / "precision-audit.json", audit)
        return 0
    finally:
        inference._prepare_forward_parameter_binding = original


if __name__ == "__main__":
    raise SystemExit(main())
