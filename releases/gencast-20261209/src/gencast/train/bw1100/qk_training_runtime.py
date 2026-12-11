"""Training derivative for the frozen QK-only selective inference backend.

Forward: exactly the supplied BWBackend call (private mode1 + bilateral RNE10).
Reverse: standard straight-through estimator for RNE, with native HIGHEST f32
products and the *rounded forward operands* as residuals. No fast backward
GEMM, no global math mode, no replacement selector, and no source-model patch.

The quantizer's mathematical derivative is not claimed: this is an explicitly
declared STE. It differs from JAX0.6 reduce_precision's default linear AD rule,
which would itself reduce the cotangent's precision. Reverse-mode training is
supported; custom_vjp does not provide forward-mode jvp/jacfwd.
"""
from __future__ import annotations

from contextlib import contextmanager
import os


def _require_policy(jax):
    if "ROCBLAS_MATH_MODE" in os.environ:
        raise RuntimeError("ROCBLAS_MATH_MODE must be genuinely unset, including mode0")
    if "xla_gpu_exclude_nondeterministic_ops" in os.environ.get("XLA_FLAGS", ""):
        raise RuntimeError("This training contract does not set the deterministic-ops flag")
    if str(jax.config.jax_default_matmul_precision) != "highest":
        raise RuntimeError("Default native HIGHEST FP32 is required")
    if jax.__version__ != "0.6.0":
        raise RuntimeError("This training runtime is pinned to JAX0.6.0")


class TrainingQKBackend:
    """Add a reverse-mode rule around an unchanged, qualified BW backend.

    Construct with TrainingQKBackend(jax, jnp, frozen_BWBackend). Only the
    frozen selector's QK canonical [B,M,K]@[B,K,N] calls should reach this class.
    Ordinary Linears and AV stay in the original FP32 model implementation.
    """

    platform = "bw"
    round_inputs = True

    def __init__(self, jax, jnp, inference_backend):
        _require_policy(jax)
        if (getattr(inference_backend, "platform", None) != "bw"
                or getattr(inference_backend, "round_inputs", None) is not True):
            raise TypeError("Require the existing BW bilateral-RNE backend")
        self.jax, self.jnp, self.inference_backend = jax, jnp, inference_backend
        precision = jax.lax.Precision.HIGHEST

        def primal(lhs, rhs):
            _require_policy(jax)
            if (lhs.dtype != jnp.float32 or rhs.dtype != jnp.float32
                    or lhs.ndim != 3 or rhs.ndim != 3
                    or lhs.shape[0] != rhs.shape[0] or lhs.shape[2] != rhs.shape[1]):
                raise TypeError("QK requires original float32 [B,M,K]@[B,K,N]")
            return inference_backend.batched_matmul(lhs, rhs, round_inputs=True)

        @jax.custom_vjp
        def product(lhs, rhs):
            return primal(lhs, rhs)

        def fwd(lhs, rhs):
            value = primal(lhs, rhs)
            # Store the actual quantized forward operands, not the raw f32
            # inputs. RNE's STE derivative is identity; it does not round g.
            rounded_lhs = jax.lax.reduce_precision(lhs, exponent_bits=8, mantissa_bits=10)
            rounded_rhs = jax.lax.reduce_precision(rhs, exponent_bits=8, mantissa_bits=10)
            return value, (rounded_lhs, rounded_rhs)

        def bwd(residuals, cotangent):
            _require_policy(jax)
            lhs, rhs = residuals
            if cotangent.dtype != jnp.float32:
                raise TypeError("QK cotangent must stay float32")
            # g[B,M,N] @ rhs[B,K,N]^T -> d_lhs[B,M,K]
            lhs_grad = jax.lax.dot_general(
                cotangent, rhs, (((2,), (2,)), ((0,), (0,))),
                precision=precision, preferred_element_type=jnp.float32)
            # lhs[B,M,K]^T @ g[B,M,N] -> d_rhs[B,K,N]
            rhs_grad = jax.lax.dot_general(
                lhs, cotangent, (((1,), (1,)), ((0,), (0,))),
                precision=precision, preferred_element_type=jnp.float32)
            return lhs_grad, rhs_grad

        product.defvjp(fwd, bwd)
        self._product = product

    def batched_matmul(self, lhs, rhs, *, round_inputs=True):
        if round_inputs is not True:
            raise RuntimeError("The training QK forward requires bilateral RNE10")
        return self._product(lhs, rhs)

    def matmul(self, *args, **kwargs):
        raise RuntimeError("No Linear may be fast in the QK-only training policy")

    def metadata(self):
        value = dict(self.inference_backend.metadata())
        value.update(
            training_autodiff="custom_vjp_reverse_mode",
            training_forward="unchanged qualified inference BWBackend",
            training_rounding_gradient="STE identity, no cotangent RNE",
            training_saved_operands="forward RNE(e8,m10) lhs/rhs",
            training_backward="2 native HIGHEST float32 contractions",
            training_backward_fast_GEMM=False,
            training_backward_claim="declared STE, not exact derivative of quantization",
            forward_mode_AD_supported=False,
            deterministic_ops_flag_set=False)
        return value


def verify_training_trace(report, config, *, require_all_blocks=True):
    """Validate training trace coverage without imposing inference's 96 count.

    One denoiser evaluates three tri-band QK/AV pairs per block. Checkpoint
    recomputation/tracing can multiply counts; source-trace counts are not GPU
    kernel launch counts. All selected Linears must remain absent.
    """
    expected = set(config["qk_blocks"])
    qk, av = dict(report.qk_calls), dict(report.raw_av_calls)
    if (getattr(report, "group", None) != "QK"
            or config["selected_linears"] or config["k4_modules"]
            or report.linear_calls or report.fast_linear_calls or report.k4_raw_calls):
        raise RuntimeError("Training trace leaked a non-QK fast category")
    if (set(qk) - expected or qk != av
            or any(n <= 0 or n % 3 for n in qk.values())
            or (require_all_blocks and set(qk) != expected)):
        raise RuntimeError("Training QK/AV tri-band coverage failed")
    report.coverage_passed = True
    return dict(status="PASS", qk_calls=qk, raw_av_calls=av,
                counter_scope="source trace, not runtime launch count",
                required_blocks=len(expected), covered_blocks=len(qk),
                fast_linear_calls=0, inference_96_count_required=False)


@contextmanager
def bind_training_qk(sparse_transformer_module, selector, backend, *,
                     validate_pinned_shapes=True, require_all_blocks=True):
    """Reuse the frozen selector and restore its wrappers even on failure."""
    _require_policy(backend.jax)
    with selector.bind_aligned(
            sparse_transformer_module, group="QK", backend=backend,
            k4_policy="pad32", require_all_targets_seen=False,
            validate_pinned_shapes=validate_pinned_shapes) as report:
        yield report
        verify_training_trace(report, selector.load_group("QK"),
                              require_all_blocks=require_all_blocks)


__all__ = ["TrainingQKBackend", "bind_training_qk", "verify_training_trace"]
