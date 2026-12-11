# Inference operators, timing and diagnostics

Run commands from `ai4s/graphcast`. See the [main guide](../README.md) for the public entry and [source preparation](../tools/README.md) for pinned releases.

## Rollout execution

The [worker](../scripts/inference/run_operational_40step_inference.py) controls the
device loop, timing boundaries and publication order. [Measurements](../scripts/inference/rollout_metrics.py)
cover input validation, throughput and precision metadata. [Output helpers](../scripts/inference/rollout_output.py)
stream NetCDF trajectories, label forecast times and stage files for publication.
Both modules contribute to the inference source fingerprint. Collect matched
traces from the same revision when comparing coverage.

## Multi-step inference

Set the exact model and `"inference_case_file": "rollout.json"` in
[`machine.json`](../configs/inference/retest-machine.example.json). From the model directory:

```bash
bash scripts/infer.sh --settings machine.json --dry-run
```

The case path is relative to the machine file. Use `--case other.json` to change
the input for one run. The case's forcing field selects the mode: `forcings` for
a single forecast, `rollout_forcings` for a multi-step forecast. For example:

```json
{"inputs":"inputs.nc","target_template":"target_template.nc","rollout_forcings":"rollout_forcings.nc"}
```

The public rollout defaults to 40 dependent six-hour leads, three warmup calls,
one device and TF32/HF32. For a different length, set `--steps` and supply
that many forcing leads. H100 defaults
to Native and the baseline model layout. C550, BW1101, S5000, 910C and 810E
use the domestic model layout and default to FlagGems. Pass `--backend native`
for a comparison. The model identifier for Hygon inference is `BW1101`.
The public rollout writes a prediction NetCDF and a JSON report. Smoke and
single-step forecast retain their existing inputs, worker and Markdown report.

For the five-platform retest, follow the [inference measurement guide](inference-retest.md) for absolute and H100-relative MFU, final-frame accuracy and paired device coverage.

[Platform defaults](../configs/platforms.json) select the operator list by model
and workload. All five domestic TF32/HF32 rollout profiles use
[one operator configuration](../configs/flaggems/inference/graphcast_rollout.yaml).
Start with `ops`, append the backend's ordered list from
`additional_ops_by_backend` (or `default`), then apply `exclude_ops_by_backend`.
Every selected operator must register. All five profiles require the same eight
frontend calls in the rollout log: the seven model operators in `ops` and the
feedback `mul`. The 810E (`ptg`) profile also checks all 15 registrations for
historical comparison. This diagnostic uses the same counters, lists missing
calls and is reported separately from the eight required calls and device coverage.
The 910C TF32 profile uses a batch-one, two-dimensional view for feedback Mul.
The 810E order and sources match the [historical candidate](../../../docs/graphcast-inference-operator-coverage-20261021.md)
with implementation files pinned to the 173 snapshot. Its historical device
coverage was 13 of 14 Native operator types. Current coverage requires a paired device trace.
To reproduce the seven-operator selection on 173, pass
`--flaggems-config configs/flaggems/inference/810e_np26_inference.yaml` from the GraphCast directory.
The 810E Native and FlagGems backends use the same CF-unit forcing time decoder. The shared default and seven-operator 810E control both enable model-scoped LayerNorm routing.
Existing 810E commands that name `810e_rollout.yaml` can use that path as an alias.
Other precisions default to the ordinary inference list, including its
810E AddMM exclusion. For a deliberate comparison, pass `--flaggems-config`;
it replaces the operator selection. Supply the actual implementation tree via
`--flaggems-source-root` or the machine setting `inference_flaggems_source_root`.

**Tracing an operator.** In a dry run, inspect
`platform_selection.requested_operators`, `required_observed_operators` and
`operator_sources` under the same key. The 810E rollout also lists
`historical_observed_operators`. After execution, its hit count and missing
names are in `report.json` under `runtime.flaggems_dispatch.historical_dispatch`.
The [source catalog](../configs/flaggems/sources/inference_sources.json) records upstream
revisions, project revisions and frozen snapshots by path and SHA-256.
The rollout report's `runtime.registered_operator_sources` identifies the registered
callable by ATen schema, module, file and digest. A pinned default checks the
registered file before model construction. Unmatched files retain their digest
and unresolved origin. The dispatch log records frontend hits. Actual device
coverage requires a separate matched Native and FlagGems device trace.

## FlagGems Profiles and Source Selection

Inference and training use independent checked-in profiles:

- `configs/flaggems/inference/graphcast_inference.yaml` controls the base inference operators.
- `configs/platforms.json` selects model-specific TF32 rollout lists.
- `configs/flaggems/training/graphcast_training.yaml` controls training-forward operators.

The base inference profile starts from one platform-independent seven-operator request:
`addmm`, `cat`, `native_layer_norm`, `index_add_`, `silu`, `index`, and `add`.
The base profile excludes PTG/810E `addmm` for FP32 correctness. It requires
7/7 on C550, BW1101, S5000 and 910C, and
6/7 on 810E with `addmm` left Native. Formal FlagGems runs record implementation
entry logs and refuse to publish unless every effective requested operator was
registered and observed. The training profile does not claim backward coverage.
Backward correctness and performance must be validated separately. A non-empty
`GRAPHCAST_FLAGGEMS_OPS` overrides the selected YAML profile.

The default 810E exclusion above preserves the previously accepted strict-FP32
route. The earlier seven-operator TF32 comparison used the RNE-v2 AddMM patch
from `flagos-common:zyx/flaggems-op-prcheck/patches/flaggems/wip-addmm`,
the compatible v5.3.5 runtime, and an explicit seven-op override when invoking
the autoregressive Python entry point:
`GRAPHCAST_FLAGGEMS_OPS=addmm,cat,native_layer_norm,index_add_,silu,index,add`.
Do not infer 7/7 from enabling FlagGems alone; check the observed dispatch report.

### Formal autoregressive inference

Round-1 performance uses the device-resident autoregressive runner rather than
the single-step quickstart path. The default is 40 dependent 6-hour leads, but
`--steps` accepts any positive count when the forcing asset contains exactly
that many frames. Warm-up is synchronized before timing and only the final
complete output is copied to the host.

```bash
GRAPHCAST_BACKEND=metax \
GRAPHCAST_FLAGOS_MODE=flaggems \
GRAPHCAST_FLAGGEMS_CONFIG=configs/flaggems/inference/graphcast_inference.yaml \
GRAPHCAST_FLAGGEMS_SOURCE_ROOT=/path/to/FlagGems \
GRAPHCAST_FLAGGEMS_RECORD_PATH=outputs/logs/flaggems-dispatch.log \
GRAPHCAST_STRICT_FLAGOS=1 \
python scripts/inference/run_operational_40step_inference.py \
  --platform c550 \
  --model-execution-profile domestic-v1 \
  --device cuda:0 \
  --config configs/inference/google_graphcast_operational_25km.yaml \
  --weights /assets/google_graphcast_operational_25km_compat_state.pt \
  --inputs /assets/inputs_official_forcings.nc \
  --rollout-forcings /assets/rollout_forcings_40step.nc \
  --target-template /assets/target_template.nc \
  --stats-dir /assets/stats \
  --output outputs/predictions/lead240.nc \
  --report outputs/reports/round1.json
```

Set `GRAPHCAST_FLAGOS_MODE=off` for the paired Native baseline. A run is not
performance evidence unless its JSON report records the requested step count,
finite output, expected source hashes, and `warmup_excluded_from_e2e=true`.

Use `--precision fp32` for strict FP32, `--precision tf32` for platform
TF32/HF32, or `--precision bf16` for BF16 autocast with FP32 state/feedback.
The same model-side profile remains active in all three modes. On S5000,
the TF32 request sets and checks both `torch.backends.musa.matmul.allow_tf32`
(when available) and `torch.backends.mudnn.allow_tf32`.
`domestic-v1` uses prevalidated static indices on S5000; only FlagGems enters
the operator's trusted-index scope. Native retains its ordinary index_add
implementation, with model-side static-buffer validation before/after rollout.

### Project fixed-baseline inference acceptance (5%)

`scripts/inference/diagnose_inference.py` is the project acceptance entry point
for FP32, TF32/HF32 and BF16. It ports the metric from the colleague handoff
`checkpoint_prediction_validation/diagnostic_package` (2026-06-10). It is **not**
a weather-skill assessment or an operator-level allclose test.

For each of U/V/P/T/Q/W and all 13 pressure levels, compute
`mean(abs(candidate-reference)) / mean(abs(reference)) * 100`, then take the
unweighted arithmetic mean of those 78 percentages. `P` means geopotential.
Both that overall mean and the geopotential 500 hPa percentage must be **strictly
less than 5%**, independently against **both** fixed references (JAX FP32 and
PyTorch GPU). The worst layer is reported, not a separate gate. No latitude
weights, standard-deviation normalization, pointwise MAPE, or averaging over
rollout steps is substituted. Percentages are compared before display rounding.

The supplied NPZ is an external ~550 MB asset, not a Git payload. Its checksum
and the original diagnostic's checksum are pinned in
`configs/inference/diagnostic_baseline_day10.json`. That manifest deliberately
starts as `unverified`: the original package lacks complete initialization and
input/checkpoint lineage. To produce formal acceptance, make a reviewed copy
with `provenance_status: verified` and fill:

- `provenance_evidence`: the reviewed source/conversion evidence;
- `initialization_time`: an ISO-8601 UTC timestamp without a timezone suffix;
- `lead_hours`: the actual NPZ reference lead (currently 240);
- `source.weights_sha256`, `inputs_sha256`, `rollout_forcings_sha256`,
  `target_template_sha256` and `source.normalization_stats`: the **approved
  equivalent PyTorch case's** identities, in the same shape as the runner's
  `report.json.source` (three normalization filenames mapped to `sha256`);
- `units`: the verified unit string for each of the six full variable names.

Do not simply bless the current candidate's source hashes: establish their
relationship to the reference-generation case first. Different encodings or
converted checkpoints need documented equivalence and an approved identity;
the evaluator never silently ignores a hash mismatch. An unverified reference
can produce trial metrics, but its status is `unverified_reference`, not passed.

Score existing runs offline, without allocating a device or rerunning inference:

For **newly rebuilt** references, use the [dual-reference workflow](../tools/inference_reference/README.md).
It audits original/converted weights, freezes one case, runs pinned official JAX
strict FP32 and H100 Torch Native eager strict FP32 independently, then qualifies
their agreement before acceptance. New metadata v2 separates provenance from
numerical qualification: a traceable but `unqualified` reference cannot pass a
candidate. Initialization, steps, step hours and selected lead remain configurable.
The historical reference and its unknown-lineage status are not overwritten.

```bash
python scripts/inference/diagnose_inference.py \
  --baseline /assets/graphcast_operational_25km_day10_uvptqw_baselines.npz \
  --baseline-metadata /assets/reviewed-diagnostic-baseline.json \
  --run-dir /results/c550-native-tf32 \
  --run-dir /results/c550-flaggems-tf32 \
  --output-dir /results/c550-tf32-acceptance
```

Each run directory must contain `prediction.nc` and its hash-binding
`report.json`. Repeat `--run-dir` for other platforms/precisions. The evaluator
selects the NPZ's physical lead, validates initialization, coordinates, units,
case identities and finite output, and fails closed on missing/invalid data.
It does not assume `time_index=39` or take the last frame blindly. The current
reference is at 240 h (40 dependent 6 h leads); future baselines may use another
positive horizon without changing the evaluator. The updated runner labels its
final prediction using the actual forcing valid time and rollout horizon,
rather than retaining the reusable target template's time. Historical files
with stale template times must have their provenance/time semantics resolved;
they are not silently relabeled by this evaluator.

Outputs are `summary.json` (terminal, binding the detailed CSV by hash) and
`details.csv` (156 reference/variable/level records per valid run). The summary
includes the four percentages, case/source/runtime/precision metadata and
observed core-op counts expressed as `7/7`, `6/7`, etc. Missing observation
evidence is `unverified`; configured operator lists are not counted as hits.
Operator coverage and 5% acceptance remain separate dimensions. A requested
TF32/HF32 mode is not by itself proof of the matrix instructions actually used.

Exit codes: `0` all runs passed; `1` numerical acceptance/nonfinite failure;
`2` invalid inputs, unverified reference, or publication error. Output
directories must be new. The runner's own `status: passed` describes successful
finite execution, **not** this project acceptance; use the diagnostic summary
for the latter.

To score automatically after a new run, use the existing environment-driven
`tools/bf16_inference/run_bf16_case.sh` (legacy name retained, now accepting
`PRECISION=fp32|tf32|bf16`) with:

```bash
export GRAPHCAST_ACCEPTANCE_BASELINE=/assets/graphcast_operational_25km_day10_uvptqw_baselines.npz
export GRAPHCAST_ACCEPTANCE_METADATA=/assets/reviewed-diagnostic-baseline.json
```

The hook runs after inference, retaining the model `rc` and separate
`diagnostic_rc`, `diagnostic.log`, and `acceptance/` outputs. It propagates a
nonzero diagnostic status. Omitting both variables keeps the existing execution
workflow. Offline scoring does not enter E2E or MFU timing. Each platform's
Native and FlagGems runs retain the same model execution profile. The TF32 entry
sets the backend's math controls, including `torch.backends.musa.matmul` on
TorchMUSA versions exposing it, while keeping persistent tensors FP32.

### Auxiliary drift and weather-skill diagnostics

The existing normalized-drift tools remain for debugging; their historical
thresholds and BF16 campaign summaries do not replace the fixed-baseline gate.
Training loss validation is outside this inference change.

For forecast diagnostics, add `--trajectory-output PATH` to both the Native and
candidate runs. This deliberately copies every physical lead to the host and
marks the run as ineligible for performance/MFU reporting. The existing script
name is retained for compatibility; neither capture nor evaluation requires 40
leads. `--steps=N` accepts any positive `N`, and the runner rejects a forcing
asset whose number of time frames differs from `N`.

Evaluate the resulting trajectories against real targets and a matching
climatology with the WeatherBench-style spherical area weighting:

```bash
python scripts/inference/evaluate_forecast_skill.py \
  --truth /assets/targets.nc \
  --native outputs/native-trajectory.nc \
  --candidate outputs/flaggems-trajectory.nc \
  --climatology /assets/climatology.nc \
  --stddev /assets/stats/stddev_by_level.nc \
  --output-json outputs/forecast-diagnostics.json \
  --output-netcdf outputs/forecast-diagnostics.nc
```

The diagnostic result contains every available lead and pressure level, Native
and candidate MSE/RMSE/MAE/bias, climatology-relative ACC, their deltas, and the
optional Native/candidate normalized drift. It also reports raw implementation
parity (`max_abs`, `mean_abs`, RMSE, relative L2 and allclose); use
`--raw-atol`/`--raw-rtol` to record the intended numerical tolerance without
turning that tolerance into a weather-skill decision. Trajectory files remain
lazy and only one variable/lead/level record is loaded at a time, so memory does
not grow with the complete autoregressive horizon. It validates variables,
coordinates, units and valid times before comparison. Aggregate RMSE is
`sqrt(mean(MSE over initialization times))`; it is not a single-case maximum.
Use multiple initialization times before making a weather-skill claim. Treat
the JSON as the terminal artifact: it binds the metrics NetCDF by SHA-256. The
rollout report similarly binds the prediction and optional trajectory hashes.

The formal runner uses one required platform/profile pair. `h100/baseline`
keeps concatenated edge projection, the configured edge chunks, no full-grid
fast path and inline `index_add`. `c550`, `bw1101`, `s5000`, `910c` and `810e`
must use `domestic-v1`, which selects factorized edge projection, 131072-edge
grid2mesh and mesh2grid chunks, the full-grid mesh2grid fast path and inline
`index_add` except for the S5000 static-index path described above. The mapping is identical for FP32 and BF16, and a mismatched pair
is rejected before model or device initialization. Native and FlagGems A/B runs
on one domestic platform use the same profile.

The established inference gather route remains
`GRAPHCAST_GATHER_MODE=advanced_index`; the model profile does not switch it to
`index_select` or replace FlagGems kernels. Retired experiments and low-level
model-option overrides (encoder/node factorization, aggregation-buffer reuse,
static/opaque operator boundaries and graph capture) are intentionally not
accepted by the formal runner. The report records the profile name, platform,
and every expanded model setting.

For an explicit historical variant comparison, run
`bash tools/prepare_flaggems_runtime.sh` to fetch the active internal manifest
and prepare matched `official` and `internal` source trees. Select one with
`GRAPHCAST_FLAGGEMS_VARIANT`; the resolved commits are recorded in
`third_party/flaggems-runtime/PROVENANCE.env`.
