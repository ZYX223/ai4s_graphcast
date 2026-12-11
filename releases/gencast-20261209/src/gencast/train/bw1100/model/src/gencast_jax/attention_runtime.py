"""Runtime-only attention adaptations for the pinned GenCast source.

The pinned triblock-diagonal attention computes three attention-values (AV)
products, adds them, flattens the head and value-channel axes, and applies the
``mha_final`` linear projection. On the Hygon ROCm stack, rocBLAS XF32 is much
faster when each AV GEMM naturally returns ``bnhqd`` instead of ``bnqhd``.

Transposing that fast result back before ``mha_final`` can materialize a large
temporary. This module instead keeps all three AV products in ``bnhqd``, adds
them there, reshapes the *unchanged* checkpoint weight from ``[h*d, o]`` to
``[h, d, o]``, and contracts directly to the official ``bnqo`` result. The
vendored WeatherNext files remain byte-identical. During JAX tracing only,
the context manager below replaces the module-local ``triblockdiag_mha``
function and restores it immediately afterwards. QK, Q/K/V projections, and
every other Linear call continue to use the pinned implementation.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator


UPSTREAM_AV_LAYOUT = "upstream"
ATTENTION_VALUES_AV_LAYOUT = "attention_values"
ALLOWED_AV_LAYOUTS = (UPSTREAM_AV_LAYOUT, ATTENTION_VALUES_AV_LAYOUT)

_QK_EQUATION = "bnqhd,bnkhd->bnhqk"
_AV_DIMENSION_NUMBERS = (((4,), (2,)), ((0, 1, 2), (0, 1, 3)))
_MHA_FINAL_DIMENSION_NUMBERS = (((2, 4), (0, 1)), ((), ()))
_TRANSPOSE_ELIDED_MARKER = "_gencast_hygon_xf32_transpose_elided"


def _split2_attention_values_product(
    jnp_module: Any,
    lax_module: Any,
    attention: Any,
    values: Any,
) -> Any:
    """Compute AV as two static query slices without introducing a loop."""

    query_size = attention.shape[3]
    if query_size < 2:
        raise ValueError(f"split2 AV requires at least two queries, got {query_size}")
    split = (query_size + 1) // 2
    left = lax_module.dot_general(
        attention[:, :, :, :split, :],
        values,
        dimension_numbers=_AV_DIMENSION_NUMBERS,
    )
    right = lax_module.dot_general(
        attention[:, :, :, split:, :],
        values,
        dimension_numbers=_AV_DIMENSION_NUMBERS,
    )
    return jnp_module.concatenate((left, right), axis=3)


def _make_transpose_elided_mha_final(
    haiku_module: Any,
    jnp_module: Any,
    lax_module: Any,
) -> type[Any]:
    """Build the specialized module while preserving Haiku parameter schema."""

    class _TransposeElidedMhaFinal(haiku_module.Module):
        """Apply the pinned ``mha_final`` weight directly to ``bnhqd``."""

        def __init__(
            self,
            output_size: int,
            *,
            with_bias: bool = True,
            w_init: Any = None,
            b_init: Any = None,
            name: str | None = None,
        ) -> None:
            super().__init__(name=name)
            if w_init is None:
                raise ValueError(
                    "transpose-elided mha_final requires the pinned explicit "
                    "weight initializer"
                )
            self.output_size = output_size
            self.with_bias = with_bias
            self.w_init = w_init
            self.b_init = b_init or jnp_module.zeros
            self.input_size: int | None = None

        def __call__(self, inputs: Any) -> Any:
            if len(inputs.shape) != 5:
                raise ValueError(
                    "transpose-elided mha_final expects bnhqd, got shape "
                    f"{inputs.shape}"
                )

            num_heads = inputs.shape[2]
            value_size = inputs.shape[4]
            self.input_size = num_heads * value_size
            dtype = inputs.dtype

            # These are exactly hk.Linear's checkpoint parameter names and
            # flat shapes. Only the view used by the contraction changes.
            weight = haiku_module.get_parameter(
                "w",
                [self.input_size, self.output_size],
                dtype,
                init=self.w_init,
            )
            weight_hdo = jnp_module.reshape(
                weight, (num_heads, value_size, self.output_size)
            )
            output = lax_module.dot_general(
                inputs,
                weight_hdo,
                dimension_numbers=_MHA_FINAL_DIMENSION_NUMBERS,
            )

            if self.with_bias:
                bias = haiku_module.get_parameter(
                    "b",
                    [self.output_size],
                    dtype,
                    init=self.b_init,
                )
                output = output + jnp_module.broadcast_to(bias, output.shape)

            return output

    return _TransposeElidedMhaFinal


def _make_transpose_elided_triblockdiag_mha(
    sparse_transformer_module: Any,
) -> Callable[..., Any]:
    """Return the pinned triblock MHA with only AV/final layout rewritten."""

    jnp = sparse_transformer_module.jnp
    jax = sparse_transformer_module.jax
    hk = sparse_transformer_module.hk
    utils = sparse_transformer_module.utils
    mha_final_ctor = _make_transpose_elided_mha_final(hk, jnp, jax.lax)

    def triblockdiag_mha(
        q_input: Any,
        kv_input: Any,
        mask: Any,
        cfg: Any,
    ) -> Any:
        # Keep the pinned Q/K/V Linear calls, padding, QK equations, masking,
        # softmax, scaling, and D/U/L evaluation order unchanged.
        q = sparse_transformer_module.multihead_linear(q_input, "q", cfg)
        k = sparse_transformer_module.multihead_linear(kv_input, "k", cfg)
        v = sparse_transformer_module.multihead_linear(kv_input, "v", cfg)

        k = jnp.pad(k, ((0, 0), (1, 1), (0, 0), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (1, 1), (0, 0), (0, 0), (0, 0)))

        def qk_prod(queries: Any, keys: Any) -> Any:
            return jnp.einsum(_QK_EQUATION, queries, keys)

        logits_d = qk_prod(q, k[:, 1:-1, ...]) * cfg.key_size**-0.5
        logits_u = qk_prod(q, k[:, 2:, ...]) * cfg.key_size**-0.5
        logits_l = qk_prod(q, k[:, :-2, ...]) * cfg.key_size**-0.5

        logits_d = jnp.where(mask[:, 0, ...], logits_d, -1e30)
        logits_u = jnp.where(mask[:, 1, ...], logits_u, -1e30)
        logits_l = jnp.where(mask[:, 2, ...], logits_l, -1e30)

        logits_d, logits_u, logits_l = utils.wrap_fn_for_upcast_downcast(
            (logits_d, logits_u, logits_l),
            sparse_transformer_module.triblockdiag_softmax,
        )

        def av_prod(attention: Any, values: Any) -> Any:
            # Natural fast-GEMM result order: batch, block, head, query,
            # value-channel. Do not transpose it to bnqhd.
            return _split2_attention_values_product(
                jnp,
                jax.lax,
                attention,
                values,
            )

        # Preserve the official D/U/L order and sum before a single final
        # projection. No bnqhd or flattened activation is constructed.
        out_d = av_prod(logits_d, v[:, 1:-1, ...])
        out_u = av_prod(logits_u, v[:, 2:, ...])
        out_l = av_prod(logits_l, v[:, :-2, ...])
        x_bnhqd = out_d + out_u + out_l

        attn_winit_final = hk.initializers.VarianceScaling(
            cfg.attn_winit_final_mult / cfg.num_layers
        )
        return mha_final_ctor(
            cfg.d_model,
            name="mha_final",
            w_init=attn_winit_final,
        )(x_bnhqd)

    setattr(triblockdiag_mha, _TRANSPOSE_ELIDED_MARKER, True)
    return triblockdiag_mha


@contextmanager
def bind_triblockdiag_av_layout(
    sparse_transformer_module: Any,
    *,
    layout: str,
) -> Iterator[None]:
    """Temporarily select the triblock-diagonal AV/final layout.

    The rebinding is module-local and is restored before returning. GenCast
    traces its transformed forward function on one thread before executing the
    compiled program, matching the existing runtime DPM-loop adaptation.
    """

    if layout not in ALLOWED_AV_LAYOUTS:
        raise ValueError(
            f"unsupported triblock-diagonal AV layout {layout!r}; "
            f"expected one of {ALLOWED_AV_LAYOUTS}"
        )
    if layout == UPSTREAM_AV_LAYOUT:
        yield
        return

    original_triblockdiag_mha = sparse_transformer_module.triblockdiag_mha
    if getattr(
        original_triblockdiag_mha, _TRANSPOSE_ELIDED_MARKER, False
    ):
        raise RuntimeError("nested GenCast AV layout adaptation")
    sparse_transformer_module.triblockdiag_mha = (
        _make_transpose_elided_triblockdiag_mha(sparse_transformer_module)
    )
    try:
        yield
    finally:
        sparse_transformer_module.triblockdiag_mha = original_triblockdiag_mha
