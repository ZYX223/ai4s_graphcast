"""Content identities for the accepted C550 CP36, whose contract stored absolute paths."""

import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from training.training_profile import ROOT, digest, load_profile


def accepted_cp36_inputs():
    profile, runtime = load_profile("c550-c03e")
    inputs = profile["input_sha256"]
    return {
        "checkpoint": profile["cp36_resume_sha256"],
        "config": inputs["config"],
        "corpus_index": inputs["corpus"],
        "stats": dict(inputs["stats"]),
        "shards": profile["cp36_training_shards_sha256"],
        "operator_config": digest(ROOT / runtime["operator_config"]),
    }


def check_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"C550 CP36 input content changed: {path}")


def check_training_inputs(config, corpus_index, stats_dir, locks):
    check_file(config, locks["config"])
    check_file(corpus_index, locks["corpus_index"])
    for name, expected in locks["stats"].items():
        check_file(Path(stats_dir) / name, expected)
    # Resolve the exact ordered shard paths the trainer opens, including symlinks.
    # The index bytes were just matched to the frozen index (including the
    # relative shard names). Resolve them relative to the real manifest, as
    # load_training_corpus_index does, without importing Torch in --check-profile.
    manifest = Path(corpus_index).expanduser().resolve()
    shards = json.loads(manifest.read_text())["shards"]
    if len(shards) != len(locks["shards"]):
        raise ValueError("C550 CP36 training shard count changed")
    for shard, expected in zip(shards, locks["shards"], strict=False):
        check_file((manifest.parent / shard["path"]).resolve(), expected)


def check_cp36_assets(checkpoint, config, corpus_index, stats_dir):
    """Read-only launcher preflight; other checkpoints keep their own identity."""
    locks = accepted_cp36_inputs()
    path = Path(checkpoint).expanduser().resolve()
    fields = path.with_suffix(path.suffix + ".sha256").read_text().split()
    observed = digest(path)
    if not fields or fields[0] != observed:
        raise ValueError("training checkpoint SHA256 verification failed")
    if observed != locks["checkpoint"]:
        return False
    check_training_inputs(config, corpus_index, stats_dir, locks)
    return True


def contract_for_cp36(path, payload, current):
    if payload["cursor"]["global_optimizer_step"] != 36:
        return current
    locks = accepted_cp36_inputs()
    # The standard loader already authenticated the sidecar. Bind this historical
    # exception to the actual checkpoint bytes, never to a name, path or step alone.
    if digest(path) != locks["checkpoint"]:
        return current
    check_training_inputs(current["config"], current["corpus_index"], current["stats_dir"], locks)
    saved = payload["metadata"]["resume_contract"]
    runtime = current["operator_replacement"]["runtime"]
    check_file(runtime["flaggems_ops_config"], locks["operator_config"])
    if runtime.get("flaggems_source_root"):
        source = Path(runtime["flaggems_source_root"]).resolve()
        if (
            Path(runtime["flaggems_module_origin"]).resolve()
            != source / "src/flag_gems/__init__.py"
        ):
            raise ValueError("C550 CP36 loaded the wrong FlagGems module")
    # Compare only verified locations using the old spelling. The trainer keeps
    # its current locations (including when saving a new checkpoint).
    comparable = deepcopy(current)
    for key in ("config", "corpus_index", "stats_dir"):
        comparable[key] = saved[key]
    for key in ("flaggems_ops_config", "flaggems_source_root", "flaggems_module_origin"):
        comparable["operator_replacement"]["runtime"][key] = saved["operator_replacement"][
            "runtime"
        ][key]
    return comparable


@contextmanager
def relocated_cp36():
    from official_epoch_training_file_validation import resume_contract_paths

    token = resume_contract_paths.set(contract_for_cp36)
    try:
        yield
    finally:
        resume_contract_paths.reset(token)
