# Shared platform adapters

Both `scripts/train.sh` and `scripts/infer.sh` read
[configs/platforms.json](../../configs/platforms.json). Register hardware there.

| Catalog entry | Purpose |
| --- | --- |
| `platforms.<family>.hardware` | Device type, runtime vendor, display name, visibility mask and allocator variable |
| `platforms.<family>.backend_aliases` | Legacy runtime names accepted through `GRAPHCAST_BACKEND` |
| `models.<model>` | Exact name, aliases, family, default operator backend, rollout name and default train/infer recipes |
| `recipes.training` and `recipes.inference` | Workload, operator policy and supported modes for each recipe |
| `default_family` | Training fallback when only the device type is known |

[common.py](common.py) checks the registry and builds lookup tables without
importing accelerator libraries. [platform_catalog.py](../platform_catalog.py)
resolves CLI and machine settings. An explicit backend wins. For inference,
a manual operator config selects FlagGems and the legacy mode environment
variable can override the model default when no explicit selection was made.

Family-only training, smoke and forecast keep generic defaults. Rollout may
use the family's configured fallback model. Hygon has no fallback model,
so specify `bw1101` for rollout. A vendor alias alone never selects a training
recipe. The pinned runtime still owns hardware probes and precision settings.
The catalog test compares its vendor profiles and legacy aliases against
[backend.py](../../src/graphcast_compat/backend.py), whose bytes are pinned by 910C.

[rollout.py](rollout.py) defines the projection and chunk settings for each
execution profile. Its registered TF32 flags also identify the routes recorded
in operator locks. Keep comparison YAML paths with their platform adapter.
A training recipe that supplies an archived manifest must pin its content hash.

| Model | Launch policy | Execution details |
| --- | --- | --- |
| C550 | [Training, resume and short8](c550.py) | [Source checks and scoped adapters](../training/c550.py) |
| BW1101 | [Training and sampling](bw1101.py) | [Runtime and input checks](../training/bw1101_diagnostic.py) |
| 810E | [Training defaults, inference allocation, LayerNorm and time decoding](ptg810e.py) | [Device probes](../inference/ppu_devices.py), [training routes](../training/ppu_810e.py) |
| S5000 | [Process limits and static indices](s5000.py) | [Pinned training worker](../training/pinned_formal38.py) |
| 910C | [Training defaults, V16 sampling and feedback flag](ascend910c.py) | [V16 execution](../training/ascend_v16.py), [default worker](../training/pinned_formal38.py) |

For a new model, register the model and its supported modes in the catalog.
Reuse a hardware family when possible. Add a module only for behavior that
differs. Bind training plans in the [runner table](../training/training_runners.py)
and rollout options in [rollout.py](rollout.py). Keep device probes and model
imports out of preview. Training applies platform defaults, topology settings,
then explicit overrides. Worker paths, model math and operator versions remain
owned by the existing workers and pinned recipes.

Run both commands from the GraphCast directory to inspect the selection.

```sh
bash scripts/train.sh --platform C550 --dry-run
bash scripts/infer.sh --platform C550 --smoke --dry-run
```

Compare the launch command, environment, input paths, operator selection and
source hashes. A preview cannot establish device coverage or performance.
Both integration locks cover this directory and the catalog. After changing
integration code, export a new lock to a fresh path with `--write-operator-lock`
and the verified source tree. Keep the previous lock with its original checkout.
