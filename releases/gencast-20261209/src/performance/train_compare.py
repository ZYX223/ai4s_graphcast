"""Compare complete official200 loss traces against the frozen T-H1 run."""
import math


def compare(candidate, reference):
    for doc in (candidate, reference):
        if (doc["status"] != "COMPLETED" or doc["steps"] != 200 or doc["final_optimizer_step"] != 200
                or doc["checkpoint_roundtrip_exact"] is not True
                or [row["update"] for row in doc["updates"]] != list(range(1, 201))):
            raise ValueError("Expected 200 consecutive updates and a verified checkpoint round trip")
    for key in ("optimizer_recipe", "sample_count", "warmup"):
        if candidate[key] != reference[key]:
            raise ValueError(f"Different training contract: {key}")
    gaps, magnitudes = [], []
    for actual, expected in zip(candidate["updates"], reference["updates"]):
        if actual["learning_rate"] != expected["learning_rate"]:
            raise ValueError(f"Different learning rate at update {actual['update']}")
        bw, nv = actual["loss"], expected["loss"]
        if not (math.isfinite(bw) and math.isfinite(nv)):
            raise ValueError(f"Non-finite loss at update {actual['update']}")
        gaps.append(abs(bw - nv))
        magnitudes.append(abs(nv))
    if not sum(magnitudes):
        raise ValueError("Zero reference loss denominator")
    error = 100 * sum(gaps) / sum(magnitudes)
    return dict(updates=200, reference="T-H1", interval_loss_error_pct=error, threshold_pct=5,
                passed=error <= 5)
