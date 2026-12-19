"""Record active runtime FlagGems operator sources via live Python module inspection."""

import hashlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _source_file(file, package):
    file = file.resolve()
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    relative = (
        "src/flag_gems/" + file.relative_to(package).as_posix()
        if file.is_relative_to(package)
        else None
    )
    return {"file": str(file), "path": relative, "sha256": digest}


def _registered_row(schema, fn, package, cache):
    row = {
        "schema": schema,
        "module": getattr(fn, "__module__", None),
        "function": getattr(fn, "__qualname__", None),
        "status": "source_unavailable",
    }
    try:
        origin = inspect.getsourcefile(fn)
    except (TypeError, ValueError):
        return row
    if not origin or Path(origin).suffix != ".py" or not Path(origin).is_file():
        return row
    file = Path(origin).resolve()
    if file not in cache:
        cache[file] = _source_file(file, package)
    row.update(cache[file], status="resolved")
    return row


def registered_sources(flag_gems, ops):
    """Inspect the active FlagGems registrar and record real source paths/hashes without blocking."""
    table = getattr(flag_gems, "FULL_CONFIG_BY_FUNC", {})
    package = Path(flag_gems.__file__).resolve().parent
    registrar = getattr(flag_gems, "current_work_registrar", None)
    active_config = getattr(registrar, "config", None)
    evidence = "registration_table_only" if active_config is None else "registrar_config"
    if active_config is not None:
        keys = getattr(registrar, "get_all_keys", None)
        active_keys = set(keys()) if callable(keys) else None
        active_config = [
            item for item in active_config if active_keys is None or item[0] in active_keys
        ]
    cache = {}
    result = {}
    for op in ops:
        selected = table.get(op, ())
        if active_config is not None:
            schemas = {item[0] for item in selected}
            selected = [
                item
                for item in active_config
                if item[0] in schemas or item[0] == op or getattr(item[1], "__name__", None) == op
            ]
        entries = [_registered_row(schema, fn, package, cache) for schema, fn, *_ in selected]
        result[op] = {"registration_evidence": evidence, "registered": entries}
    return result


def runtime_sources(runtime, profile=None):
    if runtime.flagos.mode != "flaggems":
        return {}
    module = sys.modules.get("flag_gems")
    status = getattr(runtime.flagos, "status", None)
    inactive = status in {"failed", "unsupported", "disabled", "not_implemented"}
    if inactive or module is None or not getattr(module, "__file__", None):
        return {
            op: {
                "registration_evidence": status if inactive else "module_unavailable",
                "registered": [],
            }
            for op in runtime.flagos.requested_ops
        }
    return registered_sources(module, runtime.flagos.requested_ops)


def operator_identity(runtime, sources, *, layernorm, feedback, fused_residual=False):
    """Content digest of active runtime routing and inspected operator files."""
    registered = {}
    for name, row in sources.items():
        registered[name] = {
            "evidence": row.get("registration_evidence"),
            "schemas": [
                (
                    entry["schema"],
                    entry.get("module"),
                    entry.get("function"),
                    entry.get("path"),
                    entry.get("sha256"),
                )
                for entry in row["registered"]
            ],
        }
    policy = {
        "mode": runtime["flagos_mode"],
        "requested": runtime.get("flaggems_ops"),
        "registered": registered,
        "layernorm": layernorm,
        "feedback": feedback,
        "fused_residual": fused_residual,
        "backend": runtime.get("backend"),
        "ascend_mul_tuning": runtime.get("ascend_mul_tuning"),
        "variant": runtime.get("flaggems_variant"),
        "versions": runtime.get("versions"),
        "imported_versions": runtime.get("imported_versions"),
        "init_sha256": runtime.get("flaggems_package_init_sha256"),
        "patched": runtime.get("flaggems_patched_ops"),
        "gather": runtime.get("gather_backend"),
        "buffer_ops": runtime.get("hygon_amdgcn_use_buffer_ops"),
    }
    if runtime.get("operator_release"):
        policy["release"] = runtime["operator_release"]
    if runtime.get("rollout_fusion_sources"):
        policy["fusions"] = {
            name: (row["path"], row["function"], row["sha256"])
            for name, row in runtime["rollout_fusion_sources"].items()
        }
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()


def _git_commit(tracked_file):
    try:
        cmd = ["git", "-C", str(tracked_file.parent)]
        tracked = subprocess.run(
            [*cmd, "ls-files", "--error-unmatch", "--", tracked_file.name],
            capture_output=True,
            timeout=3,
        )
        if tracked.returncode == 0:
            result = subprocess.run(
                [*cmd, "rev-parse", "--verify", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            )
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def inference_source_receipt(
    runtime, *, profile=None, layernorm=False, feedback=False, fused_residual=False, fusions=None
):
    """Record active inference operator configuration and live inspected module provenance."""
    active = runtime.flagos.mode == "flaggems"
    sources = runtime_sources(runtime, profile)
    metadata = {**runtime.to_metadata(), "flagos_mode": runtime.flagos.mode}
    if active and (identity := os.environ.get("GRAPHCAST_OPERATOR_IDENTITY")):
        metadata["operator_release"] = json.loads(identity)
    config = os.environ.get("GRAPHCAST_FLAGGEMS_CONFIG") if active else None
    explicit_ops = active and any(
        op.strip() for op in os.environ.get("GRAPHCAST_FLAGGEMS_OPS", "").split(",")
    )
    config_path = Path(config).expanduser() if config and not explicit_ops else None
    metadata.update(
        operator_selection=("explicit_operators" if explicit_ops else "config")
        if active
        else "native",
        graphcast_git_commit=_git_commit(ROOT / "README.md"),
        registration_source_profile=profile or None,
        fuse_post_layer_norm_residual=fused_residual,
        flaggems_ops_config_sha256=(
            hashlib.sha256(config_path.read_bytes()).hexdigest()
            if config_path and config_path.is_file()
            else None
        ),
        registered_operator_sources=sources,
    )
    module = sys.modules.get("flag_gems") if active else None
    if profile == "910C" and feedback and module is not None:
        try:
            from platforms.ascend_mul_tuning import verify_ascend_mul

            metadata["ascend_mul_tuning"] = verify_ascend_mul(module)
        except (ValueError, OSError):
            pass
    origin = getattr(module, "__file__", None)
    if origin:
        file = Path(origin).resolve()
        bound = dict(fusions or {})
        if (
            fused_residual
            and "post_layer_norm_residual" not in bound
            and hasattr(module, "post_layer_norm_residual")
        ):
            bound["post_layer_norm_residual"] = module.post_layer_norm_residual
        if bound:
            cache = {}
            metadata["rollout_fusion_sources"] = {
                name: _registered_row(name, fn, file.parent, cache) for name, fn in bound.items()
            }
        metadata.update(
            flaggems_module_origin=str(file),
            flaggems_git_commit=_git_commit(file),
            flaggems_package_init_sha256=hashlib.sha256(file.read_bytes()).hexdigest()
            if file.is_file()
            else None,
        )
    metadata["imported_versions"] = {
        name: str(mod.__version__)
        for name in ("torch", "triton", "flag_gems", "torch_npu", "torch_musa")
        if (mod := sys.modules.get(name)) is not None
        and getattr(mod, "__version__", None) is not None
    }
    metadata["operator_identity"] = operator_identity(
        metadata, sources, layernorm=layernorm, feedback=feedback, fused_residual=fused_residual
    )
    return metadata
