# Reproduce a GraphCast operator selection

Use the same GraphCast revision, including relative links. Select the exact
model. The public commands choose the matching reference automatically.
Training has nine FlagGems policies including comparisons. Inference shares
one tree per FlagGems model across smoke, forecast and rollout. Each rollout
precision has its own selection digest. TF32 is the default benchmark path.
Explicit FP32 supports numerical comparisons with the same inputs. The
[published benchmark](../../../../../docs/graphcast-inference-performance-20261021.md)
uses fixed JAX and H100 Native FP32 forecasts as accuracy references.

| Model | Training default | Other locked training policies | Inference assembly |
| --- | --- | --- | --- |
| H100 | Native | — | Native |
| C550 | c550-c03e | — | upstream 5.3.5 + project exports, tuning, AddMM and its precision helpers |
| BW1101 | bw1101-native-dw | bw1101-mm-full-store | project 0518e51 + pinned bindings |
| S5000 | s5000-matrix90 | s5000-dual80-ln, s5000-0e8 | project 0518e51 + index_add helper and pinned bindings |
| 910C | 910c-source-mm | 910c-v16-hybrid-mm | project 0518e51 + index_add helper, Mul export, two Mul tuning sections and pinned bindings |
| PPU-ZW810E | 810e-clip-six | — | pinned source-rows tree + inference bindings |

The [inference catalog](../provenance/inference_sources.json) gives full commits,
paths and matching Git copies of recorded snapshot files. See also the
[training catalog](../provenance/training_sources.json) and [platform policies](../policies/training/).
The 810E assembly reuses source bytes only. Training and inference retain
separate operator lists and routing. The 910C backport leaves mul_ unchanged.
The earlier C550 two-archive example lacked precision helpers. Prepare a
fresh directory instead of reusing that partial tree.

## Verified source revisions

The Fork commits below identify complete snapshots. The counts show how many
files the default preparation reads from official commits and from the Fork,
in that order. Counts include helpers and configuration. They measure source
provenance. Device coverage is measured separately.

| Model | Training snapshot | Official / Fork files | Inference snapshot | Official / Fork files |
| --- | --- | ---: | --- | ---: |
| H100 | Native | — | Native | — |
| C550 | `ccd46c13` | 2969 / 15 | `f2ee0bba` | 2599 / 19 |
| BW1101 | `970217ef` | 2971 / 14 | `e566b65d` | 2600 / 31 |
| 810E | `1cd69085` | 2971 / 13 | `a7fff12a` | 2971 / 13 |
| 910C | `0ef061d4` | 2967 / 18 | `bff4b92e` | 2599 / 33 |
| S5000 | `f10fcd86` | 2973 / 20 | `3e5eb5bc` | 2598 / 33 |

The Matrix90 snapshot retains the kernels from `03913957`. Its measured
2,991-file digest is `eb88915357c2813b1fec29659904a0b64984f99aee5729249624a989b2ca22df`.
The portable lock adds the measured version module and distribution metadata.
The MThreads heuristics file matches the official #4916 merge. The MThreads
LayerNorm implementation in this release comes from the Fork. The training
recipe enables hybrid matrix routing, Matrix90 and static indices for the
fixed GraphCast topology. Inference has a separate source lock.

## Optional offline reproduction from two Git repositories

The default source preparation reads unchanged files from fixed official commits
and project changes from the public ZYX223/FlagGems Fork. The map in
[sources.json](../sources.json) records the official base,
per-file overrides and the complete Fork snapshot for each reference.
`operator_release.public_sources` displays the resolved layers. The historical
source catalogs describe how the original files were obtained.

For offline reproduction with a single Git object store, clone the Fork and
fetch the Matrix90 reference as well. Keep the history on the offline machine.

```bash
git clone --single-branch -b zyx/graphcast-operator-sources https://github.com/ZYX223/FlagGems.git FlagGems-sources
git -C FlagGems-sources fetch origin refs/heads/zyx/graphcast-repro/s5000-matrix90:refs/remotes/origin/zyx/graphcast-repro/s5000-matrix90
export GEMS_REPO="$(cd FlagGems-sources && pwd)"
```

Run the following commands from ai4s/graphcast. The grouped Python files in
the Fork are for review. Editing them does not change a pinned run. For a new
candidate, test a separate runtime and update the relevant reference only
after verification. The GraphCast worker commit is a separate dependency.

When the pinned objects are available locally, point preparation at a FlagGems
Git repository. No branch checkout is needed. Use fresh output directories.
The command selects a commit from the automatic reference for the model and
mode, reads only the listed Git blobs, verifies the result and then publishes
the directory. Uncommitted edits and unrelated upstream files are excluded.
Preparation with `--dry-run` only shows the selection. Omit
`--reproduction-repo` when rechecking an existing directory.

```bash
bash scripts/prepare.sh train --settings machine.json --offline --reproduction-repo "$GEMS_REPO"
bash scripts/prepare.sh infer --settings machine.json --smoke --offline --reproduction-repo "$GEMS_REPO"
bash scripts/train.sh --settings machine.json --dry-run
bash scripts/infer.sh --settings machine.json --smoke --dry-run
```

## Public training workers

BW1101 and 910C V16 also use model-side workers and routing adapters. The
[worker snapshot](https://github.com/ZYX223/ai4s_graphcast/tree/9173eacf463224fb80b6e6a3b3652bc59bef7892/ai4s/graphcast/tools/reproduction/worker_sources)
and the original GraphCast model commit are publicly fetchable by SHA.
From a fresh checkout, prepare one package per recipe:

```bash
python3 tools/prepare_flaggems_runtime.py --training-diagnostics bw1101-native-dw --destination runtimes/bw-workers
python3 tools/prepare_flaggems_runtime.py --training-diagnostics bw1101-mm-full-store --destination runtimes/bw-control
python3 tools/prepare_flaggems_runtime.py --training-diagnostics 910c-v16-hybrid-mm --destination runtimes/v16-workers
```

Pass the corresponding directory via `--diagnostic-runtime` or the machine
setting `diagnostic_runtime`. Prepare the matching operator tree with
`scripts/prepare.sh train`. For example, from the same directory:

```bash
bash scripts/prepare.sh train --platform 910c --recipe 910c-v16-hybrid-mm --flaggems-source-root runtimes/v16-ops
bash scripts/train.sh --platform 910c --recipe 910c-v16-hybrid-mm --mode short8 --flaggems-source-root runtimes/v16-ops --diagnostic-runtime runtimes/v16-workers --dry-run
```

Expect both `worker_release.status` and `operator_release.reference_status` to be
`verified`. Offline exports can use a populated `--cache-root` or
`--reproduction-repo` pointing to a GraphCast clone containing both commits.
BW hardware execution additionally requires the frozen container mount paths
and vendor libraries recorded in the worker's candidate plan.

H100 Native needs neither export. Device libraries, model inputs, weights
and hardware validation are separate. Keep the original locks with the
original GraphCast revision when replaying historical results.

## On another machine using the public release

Use Python 3.11 with PyYAML, Git and read access to the official FlagGems repository and the public Fork. From ai4s/graphcast, a minimal
machine.json for checking C550 sources is

```json
{
  "platform": "c550",
  "training_flaggems_source_root": "runtime/train",
  "inference_flaggems_source_root": "runtime/infer"
}
```

```bash
bash scripts/prepare.sh train --settings machine.json
bash scripts/prepare.sh infer --settings machine.json --smoke
bash scripts/train.sh --settings machine.json --dry-run
bash scripts/infer.sh --settings machine.json --smoke --dry-run
```

Settings paths resolve relative to the settings file. Start with absent
destinations. Preparation stages files, checks them and publishes only on
success. Existing trees are checked in place. For a comparison, pass the same
recipe and mode to both commands and choose a separate destination. Keep
source trees free of bytecode and generated files. Put caches elsewhere.
To work offline, transfer a populated Git cache and add
`--offline --cache-root DIR` to preparation, or transfer the verified source
directories with their manifests and run the checks again.

Check the preview's `operator_release`:

- `verified` checks the model, policy, mode, precision, operator selection,
  GraphCast integration digest and every portable file (src, conf, setup.py
  and pyproject.toml where present). A changed, missing or extra file fails.
  The launcher supplies the lock to the existing worker import checks.
- `source_required` means the local source has not been checked. Always set
  the source root before launching a registered reference.
- `native_selection_only` checks H100 Native selection and GraphCast integration.
  Record the device image, PyTorch and driver separately. H100 FlagGems is
  outside this reference.
- Unlisted modes, family-only commands and custom routes may lack a reference.
  For explicit comparisons export with `--write-operator-lock PATH` and replay
  with `--operator-lock PATH`. A user lock takes precedence. Keep it with its
  matching checkout, source tree and mode. Remove old task lock settings when
  switching back to bundled references.

For a custom inference base, pass both `--inference-base DIR` and
`--write-operator-lock PATH` to preparation and replay that user lock.

These locks describe reproducible assemblies. Historical traces identify
selected implementations but cannot establish every historical package byte.
For an actual run supply compatible vendor libraries, weights, data, statistics
and any [training worker packages](../../../scripts/training/README.md).
Check imported files, device traces, numerical results and timing separately.

## Maintaining a reference

Keep the original revision for previous results. Review changes to input
commits, helper files and dispatch first. Save public preview JSON for each
mode and precision. With the verified tree, generate a candidate outside
the lock directory and review the diff before replacing a reference.

```bash
python tools/reference_lock.py --source runtime/infer --output candidate.json smoke.json forecast.json tf32.json fp32.json
```

Omit --source for Native. The generator recalculates selection hashes from
the previews and the current integration digest. Existing saved previews
can be reused for integration-only changes if selections are unchanged.
Rebuild from Git, replay every supported preview from another path and run
the local tests before distributing the configuration and locks together.
