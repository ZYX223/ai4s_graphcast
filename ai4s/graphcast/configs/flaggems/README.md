# GraphCast operator configuration

Start with [platforms.json](../platforms.json) to see the defaults for a model.
Use the directories below when editing a configuration.

| Directory | What to edit |
| --- | --- |
| [training](training/) | Training allowlists, model-specific routing, scoped adapters and their required source identities. The [course recipes](../training/) reference these policies through `operator_runtime`. |
| [inference](inference/) | [Single forecast](inference/graphcast_inference.yaml), [rollout](inference/graphcast_rollout.yaml) and the [810E comparison](inference/810e_np26_inference.yaml). The 810E rollout alias shares the regular rollout list. |
| [sources](sources/) | [Training repositories](sources/training_sources.json), [frozen workers](sources/training_worker_sources.json), [runtime corrections](sources/training_runtime_v540_corrections.json) and [inference implementations](sources/inference_sources.json). Platform policies also pin their own overlays and manifests. |
| [locks](locks/README.md) | Reference selections, GraphCast integration digests and complete portable FlagGems file hashes for verification on another host. |

For offline preparation from the [public FlagGems source branch](https://github.com/ZYX223/FlagGems/tree/zyx/graphcast-operator-sources), see
[the reproduction commands](locks/README.md#optional-offline-reproduction-from-two-git-repositories).
[reproduction.json](sources/reproduction.json) maps each existing reference to
a fixed commit. Its source layers select the actual files fetched from the official repository and the Fork.

YAML lists requested operators. Actual device coverage requires a trace.
Keep the relative links in this directory when copying the project. Old commands,
pinned modules and historical manifests use these paths. Edit only the target file.
Paths inside archived worker manifests refer to their original trees.

Follow the [preparation commands](../../README.md#prepare-the-selected-operator-sources-cpu-only).
Keep previously exported locks with their original checkout.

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
commits in [reproduction.json](sources/reproduction.json). Keep the prescribed
worker mount for BW1101. Source verification alone does not certify a device.
