# GraphCast · 0.25° weather prediction

Run training and inference from `ai4s/graphcast` in the target Python environment.
All six platforms share the model in [src/graphcast_compat](src/graphcast_compat).
Select a hardware model to load its default recipe and operator sources.

## Quick start

```bash
./quickstart train --platform c550 --dry-run
./quickstart infer --platform c550 --smoke --dry-run
```

With a model or settings file, these commands forward arguments directly to
[train.sh](scripts/train.sh) and [infer.sh](scripts/infer.sh). Either spelling
works. A preview prints the command, inputs, environment and `platform_selection`
without starting a worker. Use `./quickstart train --help` or
`./quickstart infer --help` for options.

**Existing Docker users** — bare `./quickstart` and `./quickstart infer` retain
the Docker smoke test. Bare `./quickstart train` retains the four-device SGD
probe. For formal training always specify the model or settings. See
[Docker commands and sample data](docs/quickstart-docker.md).

## Supported platforms

| Model for `--platform` | Default backend | Training selection |
| --- | --- | --- |
| `h100` | Native | Reference course |
| `c550` | FlagGems | C550 recipe with LayerNorm and gradient clipping |
| `bw1101` | FlagGems | MM writeback and two native weight-gradient routes |
| `810e` or `ppu-zw810e` | FlagGems | Reference course with six clipping routes and LayerNorm |
| `s5000` | FlagGems | Matrix90 hybrid routing and static indices |
| `910c` | FlagGems | Single-chip HF32, source MM |

Use `--backend native` for vendor PyTorch on the same device. Use `--recipe`
for a named training comparison. A family such as `hygon` keeps generic defaults
and may lack a rollout model. See the [registry](configs/platforms.json) and
[platform adapters](scripts/platforms/README.md).

## Launch training and inference

Copy [machine.example.json](configs/machine.example.json) to `machine.json`.
Set the exact model and paths for the tasks you use. Paths in JSON resolve
relative to that file. CLI paths follow the public entry's usual rules.

- **Training** needs a corpus manifest, normalization statistics and initial
  weights or a resume checkpoint. BW1101 and 910C V16 also need `diagnostic_runtime`.
  The default course uses one device, global batch 2 and 38 updates including
  six warmup updates. Compare each update with the frozen H100 Native TF32 loss,
  then average the 38 relative errors equally (≤5%). See the [training guide](scripts/training/README.md)
  for preparation, resume, short timing and coverage modes.
- **Inference** needs weights and statistics. For a real case supply `inputs`,
  `target_template` and either `forcings` for one forecast or `rollout_forcings`
  for a sequence. See the [case example](configs/workloads/inference/retest-case.example.json).
  Rollout defaults to 40 six-hour leads with TF32 matrix math (HF32 on 910C).
  [Platform acceptance](docs/inference-retest.md) compares three +240 h forecasts with the
  three calibrated H100 Native TF32 forecasts. All nine overall and Z500 errors must be <5%.
  The [historical inference report](../../docs/graphcast-inference-performance-20261021.md) records the earlier FP32 comparisons.
  Smoke uses a tiny synthetic grid.

```bash
./quickstart train --settings machine.json --output-dir runs/train --dry-run
./quickstart train --settings machine.json --mode short8 --dry-run  # C550 or BW1101
./quickstart infer --settings machine.json --case forecast.json --output-dir runs/forecast --dry-run
./quickstart infer --settings machine.json --case rollout.json --output-dir runs/rollout --dry-run
```

Remove `--dry-run` after checking assets, sources and device allocation.
Training writes metrics and checkpoints under its output directory. With
`--output-dir`, inference writes `prediction.nc` and a Markdown report for
smoke/forecast or a JSON report for rollout.

## Prepare the selected operator sources (CPU only)

Start at [platforms.json](configs/platforms.json). Each model's `train` and
`infer` select a recipe with a workload, policy and modes. Inspect the resolved
operators and fusions with `bash scripts/infer.sh --platform s5000 --smoke --dry-run | jq '.platform_selection.operators'`.

See the [operator configuration guide](configs/operators/README.md) for training, inference, source catalogs and legacy paths. Keep relative links when copying this checkout.

Use the exact model in `machine.json`. Give `training_flaggems_source_root`
and `inference_flaggems_source_root` separate, initially absent directories.
For Native, skip source preparation.

```bash
bash scripts/prepare.sh train --settings machine.json
bash scripts/prepare.sh infer --settings machine.json --case rollout.json
./quickstart train --settings machine.json --dry-run
./quickstart infer --settings machine.json --case rollout.json --dry-run
```

Preparation reads official FlagGems files and project overrides from the fixed commits in [the source map](configs/operators/sources.json), then verifies the complete directory. The S5000 training default selects Matrix90. See the per-file assignments in `operator_release.public_sources`. Check
`operator_release.reference_status` in each preview. Expect `verified` for a
prepared FlagGems reference and `native_selection_only` for H100 Native.
`source_required` means the source bytes have **not** been verified.
See [reference locks](configs/operators/locks/README.md) for access requirements,
offline use, comparisons and the limits of historical reproduction.

## Reproduction and validation

| Topic | Guide |
| --- | --- |
| Pinned sources, offline caches and C550 inference base | [Source preparation](tools/README.md) |
| Training inputs, recipes, checkpoints and metrics | [Training](scripts/training/README.md) · [Source provenance](docs/training-source-provenance.md) |
| Training loss against H100, update by update | [Training loss diagnostic](scripts/training/diagnose_training_loss.py) |
| Forecast accuracy against H100 and paired device coverage | [Forecast diagnostic](scripts/inference/diagnose_inference.py) · [Retest summary](scripts/inference/summarize_retest.py) |
| Frozen C550 training, recovery, validation and inference reference rebuilds | [Independent reproduction](tools/c550_reproduction/README.md) |
| Archived results, BF16 experiments and dense GEMM measurements | [Historical experiments](tools/README.md) |
| Inference setup, timing, MFU and device coverage | [Multi-platform retest](docs/inference-retest.md) |
| Operator sources, fixed-reference 5% checks and weather diagnostics | [Inference reference](docs/inference-reference.md) |

## Local checks

From this directory run `python -m pytest tests/test_quickstart.py` to compare
the shortcuts with the public launchers. Run `python -m pytest tests` for the
broader suite with its dependencies installed.

## License

Apache 2.0. See the [repository license](../../LICENSE).
