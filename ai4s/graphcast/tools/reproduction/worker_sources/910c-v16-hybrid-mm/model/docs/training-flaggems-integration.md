# Opt-in FlagGems training integration

Development branch: `yuanxi/flaggems-training-integration`, based on
`zyx/nvidia-native-baseline@3d77cf082deb70ee343c4bc1d7ebef83396c3a2b`.
This is an integration candidate, not a six-platform validated release.

## Selected FlagGems release

The baseline is official **v5.4.0**, commit
`6ed2f39071ef85db26b7e64f0652a162f434959c`.
`configs/flaggems/training_runtime.json` pins the repository, tag, commit and
2,983 runtime/build-input file hashes through a canonical manifest digest.
The default `--flaggems-runtime official` rejects changed operator/tuning files,
extra overlays and other releases. The official reference checkout stays clean.
The user separately approved new, minimal correctness and TF32/HF32 corrections
based on this exact v5.4.0 commit. No v5.3.5 code or historical WIP patch is used.
Historical campaign artifacts are retained outside this checkout and are not
validation evidence for the selected runtime.

Corrected source must be selected explicitly with `--flaggems-runtime corrections`
and an immutable `--flaggems-source` snapshot. Its trusted
`configs/flaggems/training_runtime_v540_corrections.json` must declare
`source_kind=approved_v540_corrections`, the full corrected-source digest, the
diff SHA256, and each changed file's before/after SHA256. Validation reconstructs
the complete official manifest from that ledger; a self-declared version number
or arbitrary caller-provided lock cannot substitute for it. Until the final lock
has been recorded, selecting corrections fails closed. Source approval does not
certify device correctness, actual coverage, precision lowering or performance.

`tools/record_flaggems_corrections.py` records `corrections.patch` and
`runtime-lock.json` in a fresh output directory from the clean official checkout
and a candidate rooted at the same base commit. Freeze candidate edits before
running it, review/replay-check the diff, and install the reviewed lock in the
project before deploying an immutable corrected snapshot. Keep numerical fixes
and precision-policy evidence separately attributable. Do not replace source
under a running job or silently reuse another runtime's compiler cache.

Build the selected checkout with `pip wheel --no-deps`: its standard
setuptools-scm build generates `_version.py`. This generated metadata file is
excluded from the runtime source digest; preflight also requires the loaded
`flag_gems.__version__` and package metadata to equal `5.4.0`. Preserve the
build-generated `src/flag_gems.egg-info` beside the source when deploying it.
The selected source kind, module/source paths and
all audited hashes are saved in launch/preflight records.

## Contract

- Reuse `run_training.py` and `run_official_epoch_training.py`; no second loop.
- All 137 frozen baseline model/training files remain unchanged.
- Native and FlagGems run in separate processes in the same platform container.
- FP32 storage, TF32/HF32 requested, no BF16 autocast and no `torch.compile`.
- MP=1, DP=1, global batch=2, microbatch=1, seed=27; resident inputs and the
  frozen checkpoint/chunk/gather settings are preserved.
- The 6+10+22 schedule remains unchanged. A three-update smoke test is only
  its prefix; it is not the complete 38-update / 170-lead training baseline.

Example inside the selected vendor container:

```bash
python scripts/validation/run_flaggems_training.py \
  --platform mthreads --backend flaggems --gpu 4 \
  --corpus /data/corpora/train.json --stats /data/stats \
  --weights /data/weights.pt --flaggems-source /runtime/FlagGems-v540-official \
  --output-dir /results/flaggems-smoke --max-updates 3 --observe
```

For the paired Native run, use `--backend native`, omit `--observe`, and use a
different fresh output directory. `--dry-run` does not require a device or
container. Real runs require Docker/Podman and refuse to overwrite an output.
`--gpu` selects the index understood by that container's vendor runtime. In a
single-device container this can be index0 even when only physical device11 is
bound; do not report it as host device0. Record the Docker device-node mapping,
PCI/device identity and live process match separately before accepting device
identity. A S5000 container can likewise enumerate devices differently from its
host management tool.
Use `--preflight-only` to check the release, import and operator registrations
in the container before starting training; this never supplies performance data.
Record the image ID using host-side `docker inspect`, in addition to the
container marker, hostname, versions, source hashes and device evidence saved
by the launcher. Do not install/replace vendor Torch or Triton in shared images.

## Operators and evidence

### Model-side LayerNorm input layout

The optional wrapper applies `ModelLayerNormRouting` only to standard LayerNorm
instances in the training model. The official common/MetaX v5.4.0 backward uses
`M=input.shape[0]`, unlike forward's normalized-shape calculation. Therefore
`[B,E,C]` is reshaped to `[B*E,C]` before the existing LayerNorm call and its output
is reshaped back. For multiple normalized axes, those axes stay intact.
Parameters, module names/state_dict and optimizer references are unchanged;
Autograd still calls the registered official forward/backward functions. The
scope spans checkpoint replay and is restored on exit. Empty inputs fail closed.
No FlagGems source is edited, and the frozen Native path does not import this
adapter. `layernorm-routing.json` records module calls, not kernel timings.
The frozen MUSA trainer deliberately ends with `os._exit` to bypass static
destructors. The optional wrapper flushes its reports before invoking that same
hard exit; it does not convert it to Python cleanup/SystemExit. A missing report
from an earlier prefix is recorded as incomplete evidence, never synthesized.

### Requested versus effective matrix precision

The selected official release does not uniformly follow Torch's TF32/HF32 flags:
common, Ascend, MetaX and MThreads FP32 AddMM/MM and Hygon MM contain strict
`allow_tf32=False` dot paths. H100 Hopper MM additionally has a fixed `tf32x3`
TMA branch. Hygon AddMM has a flag-aware implementation but is not exported by
the selected backend; actual BW3000 AddMM resolves to common. Thus a successful
model-level TF32/HF32 request is not evidence of effective fast-FP32 execution.
Record the selected source/path and lowering evidence before claiming that
precision or using its peak denominator for formal MFU.

The approved fresh precision correction reads the operand backend's flag on
every FP32 AddMM/MM invocation: CUDA/HIP matmul precision, MUSA
`torch.backends.musa.matmul.allow_tf32`, or NPU
`torch.npu.matmul.allow_hf32`. Disabled or unavailable policy stays strict;
FP16/BF16 and the release's existing FP64 paths are unchanged. The flag is a kernel constexpr
and part of the tuning key so a strict tune cannot silently satisfy a fast call.
This supplies a policy-controlled Triton path, not Native fallback. A flag value
or passing host policy test is still not hardware-instruction proof: independent
device outputs/gradients, strict-fast-strict switching, actual entry/lowering and
full training must be checked before acceptance.

Ascend requires explicit `input_precision="hf32"` when enabled and `"ieee"`
when disabled: the selected compiler permits IEEE/HF32, while Triton's deprecated
CUDA `allow_tf32=True` alias checks for TF32 support and otherwise chooses IEEE.
This is a two-dot correction inside the vendor AddMM/MM, with an independently
recorded source revision. It still needs device and full-training verification.

BW3000's selected HCU compiler targets gfx936 and permits only IEEE. Both the
boundary and real model-shape tests pass numerical gates, but strict/fast
winning code is identical; a separate explicit TF32 raw-JIT call is rejected.
This is a compiler-capability boundary, not a FlagGems correctness pass for
effective TF32. No compiler/environment fix is included in the library diff,
and the TF32 peak must not be used for formal MFU without new execution proof.

### Separately recorded correctness corrections

The selected correction lock also contains two bounded, fresh-v5.4.0 changes:

- On Ascend only, generated `index_put` reserves inactive program zero and
  groups row blocks so the first launch axis stays within 65,535 programs.
  Every index/value load and atomic/store retains the active-group mask.
  Empty indexed or trailing dimensions return before launch. Other vendors'
  generated index-put code is unchanged. This follows the release's Ascend
  index-add launch convention; it does not sort model indices, change gradients,
  use Native compute or introduce model-shape-specific dispatch.
- MThreads FP32 MM/AddMM, only when TF32 is enabled, rounds loaded operands
  to TF32 using round-to-nearest, ties-to-even before the existing Triton dot.
  The conversion is fused into the existing kernel. Bias, strict FP32,
  FP16/BF16 and existing FP64 handling are unchanged. The precision flag remains
  part of the tuning key. This addresses truncation-like behavior found in
  saved device outputs; CPU tests alone do not establish a complete training fix.

Device validation must compare the real-size repeated-index gradient against
the complete CPU FP64 sum, check strided/nonzero/dtype/alias cases, and test
strict-fast-strict public matrix calls and gradients against independent
references. Then rerun the unchanged trainer and fixed H100 loss audit.
An operator-scope pass must not be promoted to full 38-update correctness,
actual TF32 hardware execution, complete coverage, or formal timing.

Ascend's complete vendor import requires the release's TLE dependency. The older
container lacking `triton.experimental.tle` silently selected common operators.
An existing compatible container can be selected without changing library
sources or installing packages into shared images. Native/FlagGems comparisons
must then be rerun in that same selected environment.

The frozen project also retains its existing Ascend dim-1 index layout bridge
(`index.Tensor:graphcast_dim1_gather` in runtime metadata). It moves the indexed
axis to dim0, calls the selected official `index_wrapper`, then restores layout;
it is a model-side wrapper, not a modified v5.4.0 operator file. Its wrapper
events must be distinguished from execution of the official compute kernel.
Exported-function source metadata alone is not proof of this dispatch bridge's
kernel coverage; actual call/kernel evidence is required.

`configs/flaggems/graphcast_training_full.yaml` is shared by all six platforms.
The existing smaller training profile and inference profiles are not modified.
There are 31 requested logical interfaces, represented by 36 FlagGems function
entries: v5.4.0 `only_enable` indexes implementation names. All 36 names were
checked against the official release's `_FULL_CONFIG`. In particular:

| ATen interface | FlagGems include entries |
| --- | --- |
| `fill_` | `fill_scalar_`, `fill_tensor_` |
| `pow` | `pow_tensor_scalar`, `pow_tensor_tensor`, `pow_scalar` |
| `div` | `true_divide`, `div_mode` |
| `div_` | `true_divide_`, `div_mode_` |
| `native_layer_norm_backward` | `layer_norm_backward` |

`index_add` and `index_add_` remain separate registrations even though the
workbook combines their display row. `_local_scalar_dense` remains Native-only.

### Ascend copy boundary (explicitly approved)

The opt-in launcher keeps `copy_` in the target list but removes it from global
FlagGems dispatcher registration **only on Ascend**. A `TorchDispatchMode` in
`run_training_with_native_io.py` wraps the unchanged trainer/observer:

- Explicit supported same-NPU `copy_`: calls the pinned `flag_gems.copy_`.
- CPU↔NPU and cross-device copy: original Native I/O registration; never counted
  as FlagGems compute. `_to_copy` transfers are recorded separately.
- CPU-only copy: Native. Empty/exact-alias no-ops: no kernel coverage.
- Unsupported same-device cases: fail closed; no silent Native compute fallback.

`copy-routing.json` records successful dispatch calls and source, **not kernel
timings**. The usual logged-call observer still records actual FlagGems copy
function logs by training phase. Native copies internal to other ATen operators
are not relabeled as FlagGems `copy_`. Registration metadata therefore lists 35
global function entries on Ascend plus this separate routing policy, not 36
global registrations. Runtime correctness/coverage must be verified separately.
The Native launcher and all 137 frozen model/recipe files remain untouched.

The approved I/O policy is model-side routing, not a FlagGems source patch.
Device-copy and checkpoint/backward behavior must be revalidated using v5.4.0.
Unsupported lazy negative/conjugate copies are rejected by the integration.

Registration success is not coverage or correctness. The optional logged-call
observer separates initialization, forward, checkpoint replay, true backward,
and optimizer calls. The added `trace_training_release.py` reuses the frozen
observer and discovers extra logger roots from the selected pinned exports.
For example, the verified H100 export `hopper.ops.mm` identifies root `hopper`,
not the vendor-name-derived `_nvidia`. This is a logging-only extension, not a
dispatch or precision change; an older observer's missing event does not prove
an operator was not taken over. The observer cannot prove absence of calls from
functions that do not log, or provide GPU kernel timings. `--profile` separately captures update
3 with the existing platform profiler; timing must be matched to actual
operators/phase/shape before filling the workbook. Diagnostic runs are not E2E
performance runs.

The launcher always starts with `performance_eligible=false`; only a complete,
uninstrumented 38-update run is a `timing_candidate`. Acceptance additionally
requires the successful paired diagnostic and verified device/runtime identity.

Formal loss acceptance uses the fixed H100 Native reference across all 38
updates: aggregate relative L1 <=5%, with matching source/model, data, sampled
origins, initialization, optimizer, learning rates and rollout schedule. Finite
loss/gradients and independent operator correctness are also checked. The
same-platform Native comparison is an auxiliary implementation diagnostic,
not a second 5% acceptance gate. Its existing command is:

```bash
python scripts/training/diagnose_training_loss.py /results/flaggems-smoke/run \
  --baseline /results/native-smoke/run --start-step 1 --end-step 3 \
  --output-json /results/flaggems-native-smoke-diagnostic.json
```

For the explicit cross-platform H100 loss audit, use the added read-only entry:

```bash
python scripts/validation/compare_training_to_h100.py /results/flaggems-full \
  --reference /references/fixed-h100 --updates 38 \
  --output /results/flaggems-h100-loss-audit.json
```

The trusted `configs/flaggems/h100_training_reference.json` pins the exact bytes
of `source-pre.json`, `run/metrics/segment_00000001.start.json` and
`run/metrics/segment_00000001.jsonl`. Additional metric segment files are
rejected. The archived source manifest and candidate's frozen source evidence
must both equal `docs/training-native-baseline-20261012.source-sha256.json`.
This identifies the selected H100 baseline by its archived content: its runtime
metadata reports the generic chip name `nvidia`, so a chip-name string alone is
not an identity check.

Only platform/runtime identities may differ; data hashes, initial parameters,
optimizer, all sampled origins, learning rates, rollout curriculum and remaining
configuration must match. Missing/empty comparison-context evidence is rejected
even when missing on both sides; legitimate numeric zero and boolean false
remain valid. The corpus-index content hash is independently required on both
sides, so two absent hashes cannot establish dataset identity. `--updates 3` is
explicitly a preliminary prefix, not
formal acceptance; it requires the trainer's `STOPPED` marker/summary, while full
38-update acceptance requires `COMPLETED`/`OK` plus every selected adapter report.
Both LayerNorm and copy reports are checked independently. Selected copy routing
requires its declared dispatch route/count kind, non-negative integer counts,
Native cross-device I/O boundary, and an implementation source recorded in the
locked official runtime manifest. If recorded, the exit code and scope-conflict
counts must be zero. Device-copy counts may be zero when no such call occurred;
a positive actual copy trace cannot be paired with a zero device-dispatch count.
Selected LayerNorm reports must also preserve parameters, normalized shape and
operator registration, declare module-forward (not kernel) counts, and record
valid non-negative integer counts with successful execution. Its official source
immutability is established by the runtime manifest and exit evidence, not by
inventing an adapter-report field.
Native I/O counts never count as operator coverage. A prefix with a missing
adapter report explicitly records incomplete adapter evidence and remains
preliminary.
A passed loss audit does not certify actual operator coverage,
effective precision, weather skill or formal performance eligibility.

Three-update smoke runs are preliminary; complete training and operator tests
are required. A low scalar-loss difference does not certify weather skill.
The official release's AddMM/MM precision paths must be audited anew: requesting
TF32/HF32 at model level alone does not establish matrix-hardware execution.

## Workbook safety

Use `tools/update_training_workbook.py` with explicit result records only after
reviewing the evidence. It changes only D:M/O in an existing training row,
preserves inference cells, sheet names, sizes, styles and unrelated XML parts,
and writes a new XLSX plus a cell-level audit. Unknown/failed performance stays
blank. Do not rename the historical BW1000 sheet; put verified physical device
identity in the training note. Updating a local XLSX does not update Feishu.
