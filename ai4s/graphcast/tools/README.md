# GraphCast tools

Start with the [public commands](../README.md). For the independent C550
training check, see [the reproduction guide](c550_reproduction/README.md).
For BW1101 and 910C V16 see [public worker preparation](../configs/operators/locks/README.md#public-training-workers).

## FlagGems Runtime Preparation

Use [prepare.sh](../scripts/prepare.sh) with `train` or `infer` and the usual
[launch arguments](../README.md#prepare-the-selected-operator-sources-cpu-only).
Preview with `--dry-run`. Remove it to prepare or check the configured directory.
No worker starts. The tool does not install packages, change machine settings
or overwrite existing trees. Use a fresh directory for a different version.

- Training rebuilds a missing tree from the selected recipe's Git commits and
  checks its complete manifest. External workers, caches and model assets still
  follow the [training guide](../scripts/training/README.md).
- Inference reconstructs the model's portable tree from fixed Git objects,
  including helpers, exports and tuning. All standard modes share that tree.
  The public preview lists the official and Fork layers in `operator_release.public_sources`.
- Both commands check the bundled [reference locks](../configs/operators/locks/README.md).
  Use `--offline --cache-root DIR` with cached objects. Online preparation
  takes the locked operator files from flagos-ai/FlagGems and the public ZYX223/FlagGems Fork.
  Keep older exported locks with the checkout and mode that generated them.

## Legacy official/internal comparison


`third_party/` is an ignored staging area for external runtime source. The
preparation tool fetches the active manifest from
`flagos-common:zyx/flaggems-op-prcheck`, fetches the matching upstream
FlagGems branch, and composes two source trees from that same baseline:

- `official/FlagGems`: unchanged upstream source;
- `internal/FlagGems`: upstream source plus the manifest's validated overlays.

This legacy comparison follows its manifest rather than a hard-coded
commit. Each run records the resolved
commits and overlay list in `third_party/flaggems-runtime/PROVENANCE.env`.

```bash
bash tools/prepare_flaggems_runtime.sh
```

Use `--offline` to rebuild from the existing cache or `--refresh` to replace a
damaged cache. `prepare_flaggems_candidate.sh` remains as a compatibility alias.

Select a prepared runtime without modifying the Python installation:

```bash
GRAPHCAST_FLAGOS_MODE=flaggems \
GRAPHCAST_FLAGGEMS_VARIANT=internal \
  bash scripts/infer.sh --smoke
```

Set `GRAPHCAST_FLAGGEMS_VARIANT=official` for the matched upstream comparison,
or leave it as `installed` to use the FlagGems package already present in the
environment. An explicit `GRAPHCAST_FLAGGEMS_SOURCE_ROOT` takes precedence.

## C550 c03e training runtime

The current public recipe is prepared with `scripts/prepare.sh train --platform c550`.
For replay of the original c03e archive, the explicit two-directory mode reads flagos-common at
commit `f2a276f3741026f1234574f3beccde55c5bb5f8c`, without changing that checkout:

```bash
python tools/prepare_flaggems_runtime.py --training-profile c550-c03e \
  --base-source /sources/FlagGems-project-parent \
  --common-root /sources/flagos-common \
  --destination /runtime/FlagGems-c03e
```

The tool verifies all2984 parent files against manifest `6fab0c5f...`, reads the
eight exact overlay files from the pinned Git objects, and checks all2984 resulting
files against accepted manifest `c03eb85f...`. It copies audited files only, writes
`retest-source-manifest.json` and `training-runtime-provenance.json`, and refuses
existing destinations, overlapping input/output trees and source drift.
It does not fetch, install packages, execute operator code or overwrite shared
sources. Obtain the complete parent and private repository access from the project
maintainer; arbitrary upstream source is not an equivalent substitute.

Use the resulting directory with `--flaggems-source-root` in the
[public C550 training entry](../scripts/training/README.md#c550-c03e-统一入口).
MM/AddMM/index_select and LayerNorm remain in FlagGems; GraphCast only binds their
source version and routing. This mode does not change the default inference
preparation or its eligibility rules for overlays.

## Dense GEMM roof and MFU

The retained six-platform GEMM workload, hardware-path profiler launchers, and
the path-matched GraphCast MFU calculator are documented in
[`dense_gemm_peak/README.md`](dense_gemm_peak/README.md).

## BF16 inference validation

The reusable Native-FP32-reference, streaming BF16 trajectory comparison, and
three-run performance workflow is documented in
[`bf16_inference/README.md`](bf16_inference/README.md).
