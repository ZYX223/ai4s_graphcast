"""GenCast 0.25-degree training schedule for the repeated-window experiment."""

import math


STEPS = 200
TIMING_WARMUP = 3
SEED = 20260828
PEAK_LR = 1e-4
LR_WARMUP = 5000
TOTAL_SCHEDULE_STEPS = 64000
BETA1 = 0.9
BETA2 = 0.999
EPSILON = 1e-8
WEIGHT_DECAY = 0.1
CHECKPOINT_SHA256 = "1633242c8039a43b56ecefb3f24aa1525a074c7a852b7e3e74bce1b80cddb2fc"
SAMPLE_MD5 = "a64ee6846182572a55d2a54d9c920834"


def learning_rate(update):
    """One-based update clock, with the published warmup and decay lengths."""
    if not 1 <= update <= TOTAL_SCHEDULE_STEPS:
        raise ValueError("Update is outside the GenCast stage-2 schedule")
    if update <= LR_WARMUP:
        return PEAK_LR * update / LR_WARMUP
    progress = (update - LR_WARMUP) / (TOTAL_SCHEDULE_STEPS - LR_WARMUP)
    return PEAK_LR * (1 + math.cos(math.pi * progress)) / 2


def metadata():
    return {
        "optimizer": "AdamW",
        "learning_rate_schedule": "GenCast 0.25-degree stage 2",
        "source": "https://arxiv.org/html/2312.15796v2#S4.A1",
        "peak_learning_rate": PEAK_LR,
        "learning_rate_warmup_steps": LR_WARMUP,
        "schedule_total_steps": TOTAL_SCHEDULE_STEPS,
        "warmup_clock": "one-based linear, from a fresh optimizer",
        "after_warmup": "cosine decay",
        "weight_decay": WEIGHT_DECAY,
        "beta1": BETA1,
        "beta2": BETA2,
        "epsilon": EPSILON,
        "unpublished_adam_parameters": "standard AdamW defaults",
        "optimizer_updates": STEPS,
        "timing_warmup_updates": TIMING_WARMUP,
        "first_learning_rate": learning_rate(1),
        "last_learning_rate": learning_rate(STEPS),
        "batch": 1,
        "unique_training_windows": 1,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "sample_md5": SAMPLE_MD5,
        "seed": SEED,
    }
