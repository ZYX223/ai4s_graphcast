# GraphCast operator configuration

1. Choose the model in [platforms.json](../platforms.json). Its `train` and
   `infer` entries select recipes. Each recipe points to a [workload](../workloads/)
   and an operator policy. Edit that registry entry to change the association.
   Training workload files hold the course parameters and inherit shared defaults.
   Comparisons keep their own recipe names.
2. Open the [shared policy](policies/standard.json) or a [training policy](policies/training/). The YAML lists registrations. The shared policy
   declares model-level fusions with their call sites and activation conditions.
   A fused implementation inside MM or AddMM belongs to that operator.
3. [sources.json](sources.json) pins the model repository, official FlagGems
   and the public Fork. [Reference locks](locks/README.md) verify individual
   files. The [provenance records](provenance/) document earlier implementations.
   The old relative lock keys remain valid identifiers in the source map.

Both entry points show `platform_selection.operators` in a dry run. Each pinned
registration in `ops` shows its file origin (`official` or `fork`), repository,
full commit, path and SHA-256. A model-side adapter uses
`origin: graphcast`. The top-level Fork commit identifies the assembled tree.
Individual files can come from different official commits within that tree.
For C550, `layer_norm_backward.upstream_function` identifies the official
backward function included unchanged in the Fork’s combined vendor file.

The [training bindings](provenance/training_bindings.json) resolve a registered
function through the common exports and the selected platform and recipe.
`native_routes` lists calls delegated to native kernels and the conditions or
shapes that select them. Matrix dimensions use M × K × N. `native_suboperations`
identifies a native helper inside an otherwise registered operator.
`scoped_ops` names kernels called inside an adapter, including 810E gradient
clipping and 910C V16 model compositions. `fusions` shows model call sites
and their switches. Registration counts describe the plan. Actual coverage
requires device traces. A custom source tree without a reviewed mapping can
have null bindings.

For example, from the GraphCast directory:

```sh
bash scripts/train.sh --platform bw1101 --dry-run | jq '.platform_selection.operators.ops.mm'
bash scripts/train.sh --platform 810e --dry-run | jq '.platform_selection.operators.scoped_ops.ptg_clip'
```

To audit a file in a checkout of the displayed repository, compare
`git show <commit>:<file> | shasum -a 256` with the displayed digest. When
updating a training source pin, check its registered exports and native guards
before updating the reviewed commit in the binding catalog.

Use [prepare.sh](../../scripts/prepare.sh) to materialize the selected tree.
Preserve relative symlinks when copying this repository. Previous config
paths under `configs/flaggems/`, `configs/training/` and `configs/inference/`
resolve to the same files. C550 keeps the historical model-config path as a key
in the archived CP36 input manifest. The recovery reader verifies the file contents.

## Training LayerNorm backward

The historical training references pin [the merge of #4916](https://github.com/flagos-ai/FlagGems/commit/feb68270d7caf8c42254c7820ef5631c0325c0c1).
The common module differs from the previous snapshot only in two log messages.
C550 takes only the MetaX backward function from the merged vendor module to
preserve its original forward. Matrix90 uses its measured vendor module from the Fork. Its 2,991-file runtime matches the [accepted manifest](https://github.com/flagos-adaptation-lab/flagos-graphcast-adaptation/blob/4c203f1a2aa41f5a08738dce12d6a40a7ad860db/provenance/training/mthreads-matrix90/runtime.json). The portable release also verifies the two packaging files.
The original tuning files, operator lists and inference sources stay fixed.

Prepare a fresh directory, for example
`bash scripts/prepare.sh train --platform c550 --flaggems-source-root /path/to/new/tree`.
Keep the previous tree with its matching release for comparisons. The new locks
reject the old tree. Offline export with `--reproduction-repo` needs the exact
commits in [sources.json](sources.json). Keep the prescribed
worker mount for BW1101. Source verification alone does not certify a device.
