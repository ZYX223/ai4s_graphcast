"""One exact module selector and contraction layout for H100 and BW1100.

Only explicit listed Linear/QK calls are routed. AV, final decoder output,
conditioning/noise/spectral and non-GEMM operations use original input FP32.
No source/weight/sampler replacement; wrappers exist only during tracing.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
import functools
import json
import math
import os
from pathlib import Path
import threading

HERE = Path(__file__).resolve().parent
_BLOCK = ContextVar("gencast_aligned_block", default=None)
_ACTIVE = False
_MARKER = "_gencast_selective_aligned"
K4_POLICIES = ("pad32", "pad128", "raw-shared")


def load_group(group):
    if group not in ("G1", "G2", "QK"):
        raise ValueError("group must be G1, G2 or QK")
    value = json.loads((HERE / (group + ".json")).read_text(encoding="utf-8"))
    expected = {"G1": 50, "G2": 115, "QK": 0}[group]
    if (len(value["selected_linears"]) != expected or len(value["qk_blocks"]) != 16
            or len(value["k4_modules"]) != (0 if group == "QK" else 2)):
        raise RuntimeError("Pinned aligned group membership changed")
    if group == "QK" and (value["category_ids"] != ["QK"]
            or [case["case_id"] for case in value["cases"]] != ["QK-01"]
            or value["selected_linear_count"] != 0):
        raise RuntimeError("QK-only profile contains an unexpected fast category")
    return value


def call_specs(group, *, k4_policy):
    """All distinct native shapes, not top5. No JAX import or allocation."""
    if k4_policy not in K4_POLICIES:
        raise ValueError("Choose a common explicit K4 policy after qualification")
    cases = deepcopy(load_group(group)["cases"])
    for case in cases:
        case["k4_policy"] = k4_policy
        case["requested_fast"] = not (case["K"] == 4 and k4_policy == "raw-shared")
        case["effective_K"] = (int(k4_policy[3:]) if case["K"] == 4 and k4_policy.startswith("pad") else case["K"])
        case["padding_only_K"] = case["effective_K"] - case["K"]
    return cases


def execute_call(case, lhs, rhs, *, backend, jnp):
    """Shared native->canonical mapping, common padding, then one product.

Caller must use original input f32 arrays. This helper deliberately rejects
raw-shared cases: their original Haiku operation is called unchanged instead.
"""
    if not case["requested_fast"]:
        raise RuntimeError("Raw-shared K4 must remain in the original FP32 operator")
    if tuple(lhs.shape) != tuple(case["lhs_shape"]) or tuple(rhs.shape) != tuple(case["rhs_shape"]):
        raise ValueError("Actual native operands differ from the pinned contract")
    if lhs.dtype != jnp.float32 or rhs.dtype != jnp.float32:
        raise TypeError("Original operand dtype must already be float32")
    B, M, N, K = (case[x] for x in ("B", "M", "N", "K"))
    if case["kind"] == "qk":
        a = jnp.transpose(lhs, (0, 1, 3, 2, 4)).reshape((B, M, K))
        b = jnp.transpose(rhs, (0, 1, 3, 4, 2)).reshape((B, K, N))
    else:
        a, b = lhs.reshape((1, M, K)), rhs.reshape((1, K, N))
    padding = case["padding_only_K"]
    if padding:
        if K != 4 or case["effective_K"] not in (32, 128):
            raise RuntimeError("Only explicit K4 zero padding is allowed")
        a = jnp.pad(a, ((0, 0), (0, 0), (0, padding)))
        b = jnp.pad(b, ((0, 0), (0, padding), (0, 0)))
    value = backend.batched_matmul(a, b, round_inputs=backend.round_inputs)
    if value.shape != (B, M, N) or value.dtype != jnp.float32:
        raise RuntimeError("Fast backend changed FP32 output contract")
    return value.reshape(tuple(case["output_shape"]))


@dataclass
class TraceReport:
    group: str
    k4_policy: str
    backend_metadata: dict
    expected_linear_count: int
    linear_calls: Counter = field(default_factory=Counter)
    fast_linear_calls: Counter = field(default_factory=Counter)
    raw_linear_calls: Counter = field(default_factory=Counter)
    k4_raw_calls: Counter = field(default_factory=Counter)
    qk_calls: Counter = field(default_factory=Counter)
    raw_av_calls: Counter = field(default_factory=Counter)
    coverage_passed: bool = False

    def to_dict(self):
        return dict(schema="gencast.selective_aligned.trace.v1",group=self.group,
                    k4_policy=self.k4_policy,backend=self.backend_metadata,
                    expected_linear_count=self.expected_linear_count,
                    linear_calls=dict(self.linear_calls),fast_linear_calls=dict(self.fast_linear_calls),
                    raw_linear_calls=dict(self.raw_linear_calls),k4_raw_calls=dict(self.k4_raw_calls),
                    qk_calls=dict(self.qk_calls),raw_av_calls=dict(self.raw_av_calls),
                    coverage_passed=self.coverage_passed,
                    counter_scope="source tracing only; not GPU launch counts",
                    nonselected_inputs="unchanged original objects, no RNE",
                    global_ROCBLAS_MATH_MODE=os.environ.get("ROCBLAS_MATH_MODE"))


@contextmanager
def bind_aligned(sparse_transformer_module, *, group, backend, k4_policy,
                 require_all_targets_seen=True, validate_pinned_shapes=True):
    global _ACTIVE
    if _ACTIVE or "ROCBLAS_MATH_MODE" in os.environ:
        raise RuntimeError("Fresh nonnested binding with global math mode unset is required")
    config = load_group(group)
    cases = {c["case_id"]: c for c in call_specs(group, k4_policy=k4_policy)}
    targets, blocks = config["selected_linears"], set(config["qk_blocks"])
    jnp, hk = sparse_transformer_module.jnp, sparse_transformer_module.hk
    linear_class, block_class = hk.Linear, sparse_transformer_module.Block
    old_linear, old_block, old_einsum = linear_class.__call__, block_class.__call__, jnp.einsum
    watched = (old_linear, old_block, old_einsum, sparse_transformer_module.jax.lax.dot_general)
    if any(any(v and ("rne_xf32" in k or "gencast_exact" in k or k == _MARKER)
               for k, v in getattr(fn, "__dict__", {}).items()) for fn in watched):
        raise RuntimeError("An old precision wrapper is already installed")
    thread = threading.get_ident()
    report = TraceReport(group, k4_policy, backend.metadata(), len(targets))

    def check_thread():
        if threading.get_ident() != thread:
            raise RuntimeError("Concurrent tracing cannot share temporary Haiku wrappers")

    @functools.wraps(old_linear)
    def linear(self, inputs, *args, **kwargs):
        check_thread()
        name = getattr(self, "module_name", None)
        target = targets.get(name)
        if target is None:
            report.raw_linear_calls[str(name)] += 1
            return old_linear(self, inputs, *args, **kwargs)
        report.linear_calls[name] += 1
        original_case = cases[target["case_id"]]
        if not original_case["requested_fast"]:
            if inputs.dtype != jnp.float32 or inputs.shape[-1] != 4:
                raise RuntimeError("Raw-shared K4 changed FP32 contract")
            if validate_pinned_shapes and tuple(inputs.shape) != tuple(target["input_shape"]):
                raise ValueError("Raw-shared K4 native shape changed")
            report.k4_raw_calls[name] += 1
            return old_linear(self, inputs, *args, **kwargs)
        if inputs.dtype != jnp.float32:
            raise TypeError("Selected Linear inputs must be original float32")
        if validate_pinned_shapes and tuple(inputs.shape) != tuple(target["input_shape"]):
            raise ValueError("Selected Linear native shape changed: " + str(name))
        k, n = target["weight_shape"]
        if inputs.shape[-1] != k:
            raise ValueError("Selected Linear K changed")
        old_dot = jnp.dot
        calls = 0

        @functools.wraps(old_dot)
        def dot(lhs, rhs, *dot_args, **dot_kwargs):
            nonlocal calls
            calls += 1
            allowed = {"precision", "preferred_element_type", "out_sharding"}
            if (calls != 1 or dot_args or set(dot_kwargs) - allowed
                    or dot_kwargs.get("preferred_element_type") not in (None, jnp.float32)
                    or dot_kwargs.get("out_sharding") is not None):
                raise RuntimeError("Selected Linear internal dot API changed")
            if lhs is not inputs or tuple(rhs.shape) != (k, n):
                raise RuntimeError("Selected Linear lost original operand/weight contract")
            case = deepcopy(original_case)
            if not validate_pinned_shapes:
                case.update(lhs_shape=list(lhs.shape),rhs_shape=list(rhs.shape),output_shape=list(lhs.shape[:-1]) + [n],M=math.prod(lhs.shape[:-1]))
            value = execute_call(case, lhs, rhs, backend=backend, jnp=jnp)
            report.fast_linear_calls[name] += 1
            return value

        jnp.dot = dot
        try:
            value = old_linear(self, inputs, *args, **kwargs)
        finally:
            jnp.dot = old_dot
        if calls != 1 or value.dtype != jnp.float32 or value.shape != inputs.shape[:-1] + (n,):
            raise RuntimeError("Selected Linear output/one-dot contract changed")
        return value

    @functools.wraps(old_block)
    def block(self, *args, **kwargs):
        check_thread()
        name = getattr(self, "module_name", None)
        if name not in blocks:
            raise RuntimeError("Unexpected Transformer Block: " + str(name))
        token = _BLOCK.set(name)
        try:
            return old_block(self, *args, **kwargs)
        finally:
            _BLOCK.reset(token)

    @functools.wraps(old_einsum)
    def einsum(equation, *operands, **kwargs):
        check_thread()
        normalized = "".join(equation.split()) if isinstance(equation, str) else None
        block = _BLOCK.get()
        if normalized == "bnhqk,bnkhd->bnqhd":
            # Remains the byte-identical upstream equation, inputs and kwargs.
            report.raw_av_calls[str(block)] += 1
        if normalized != config["qk_equation"]:
            return old_einsum(equation, *operands, **kwargs)
        if (block not in blocks or len(operands) != 2 or set(kwargs) - {"precision", "preferred_element_type", "optimize"}
                or kwargs.get("preferred_element_type") not in (None, jnp.float32)):
            raise RuntimeError("Selected QK reached an unexpected native API/scope")
        case = deepcopy(cases["QK-01"])
        if not validate_pinned_shapes:
            q, k = operands
            if q.ndim != 5 or k.ndim != 5 or q.shape[:2] != k.shape[:2] or q.shape[3:] != k.shape[3:]:
                raise ValueError("QK native bnqhd/bnkhd contract changed")
            case.update(lhs_shape=list(q.shape), rhs_shape=list(k.shape),
                        output_shape=[q.shape[0],q.shape[1],q.shape[3],q.shape[2],k.shape[2]],
                        B=q.shape[0]*q.shape[1]*q.shape[3], M=q.shape[2], N=k.shape[2], K=q.shape[4])
        value = execute_call(case, *operands, backend=backend, jnp=jnp)
        report.qk_calls[block] += 1
        return value

    for fn in (linear, block, einsum):
        setattr(fn, _MARKER, True)
    linear_class.__call__, block_class.__call__, jnp.einsum = linear, block, einsum
    _ACTIVE = True
    complete = False
    try:
        yield report
        complete = True
    finally:
        linear_class.__call__, block_class.__call__, jnp.einsum = old_linear, old_block, old_einsum
        _ACTIVE = False
        if complete and require_all_targets_seen:
            missing = set(targets) - set(report.linear_calls)
            missing_qk = blocks - set(report.qk_calls)
            wrong_qk = {n:c for n,c in report.qk_calls.items() if c % 3}
            accounted = report.fast_linear_calls + report.k4_raw_calls
            if missing or missing_qk or wrong_qk or accounted != report.linear_calls:
                raise RuntimeError("Aligned trace coverage failed: " + repr(dict(missing=sorted(missing),missing_qk=sorted(missing_qk),non_DUL_counts=wrong_qk)))
            if group == "QK" and (any(report.qk_calls[n] != 6 or report.raw_av_calls[n] != 6 for n in blocks)
                    or set(report.raw_av_calls) != blocks or report.fast_linear_calls):
                raise RuntimeError("QK-only full trace requires exactly QK96/AV96 and no fast Linear")
            report.coverage_passed = True


__all__ = ["load_group", "call_specs", "execute_call", "bind_aligned", "TraceReport", "K4_POLICIES"]
