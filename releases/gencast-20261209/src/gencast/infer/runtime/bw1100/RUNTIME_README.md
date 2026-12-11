# QK-only GenCast JAX/jaxlib 0.6.0

Formal profile: QK. Use load_group("QK"), call_specs("QK",k4_policy="pad32"), and bind_aligned(...,group="QK",k4_policy="pad32"). The pad32 value is only unchanged ABI compatibility: zero selected K4 operations, zero padding and zero selected Linear. G1/G2 JSONs exist only for prior CPU regression tests, never this task run.

Only the original 16 Transformer blocks' tri-block QK contractions route to the unchanged one-product backend. QK native bnqhd/bnkhd maps to common B16,M=N10273,K128. H100 native JAX HIGH must pass actual same-shape single-TF32 low-bit qualification; BW private XF32 handle applies bilateral RNE(e8,m10). Global highest and genuinely unset ROCBLAS_MATH_MODE preserve all nonselected original FP32 objects. No software RNE reaches any Linear or AV. No compensation, TF32x3, model, weight, PRNG or sampler replacement.

The strict formal trace consists of two denoiser source bodies: each of 16 blocks has six QK and six original AV calls; totals QK96/AV96 are tracing counts, not measured runtime launches. A single denoiser has 48 QK D/U/L contractions. CPU checks use shape-only full geometry plus a small NumPy layout/object/low-bit oracle. Actual new-run GPU qualification is required before a formal model run; CPU tests do not prove GPU arithmetic.

Only this new task subtree was written. Prior 20261030 runtime remains unchanged.
