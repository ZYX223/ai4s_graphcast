"""Run one NP-102 H3 or regular3 trial inside the historical H3 image."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

from decoder_regular3 import install


FROZEN = Path("/aligned-wrapper/run_qk_jax060.py")
FROZEN_SHA = "d5ac91eb4eac1f98c897d317639ab6820b3a8b42d7d25f3233e6b361c1968e23"


def load_driver(steps):
    # The historical wrapper pins 30 in both its call and its acceptance checks.
    # The model's native 3-step diagnostic uses the same checkpoint and ERA5 input.
    data = FROZEN.read_bytes()
    if hashlib.sha256(data).hexdigest() != FROZEN_SHA:
        raise ValueError("H3 runner SHA changed")
    source = data.decode()
    if steps == 3:
        for old, new in (
            ("seed=20260828, steps=30", "seed=20260828, steps=3"),
            ("weather_steps=30", "weather_steps=3"),
            ('"--steps", "30"', '"--steps", "3"'),
            ('summary.get("steps") != 30', 'summary.get("steps") != 3'),
            ('len(summary.get("step_records", [])) != 30', 'len(summary.get("step_records", [])) != 3'),
            ("30-step contract failed", "3-step diagnostic contract failed"),
            ("30-step output incomplete", "3-step diagnostic output incomplete"),
        ):
            if source.count(old) != 1:
                raise ValueError("H3 diagnostic anchor changed: " + old)
            source = source.replace(old, new)
    driver = ModuleType("np102_h3_driver")
    driver.__file__ = str(FROZEN)
    exec(compile(source, str(FROZEN), "exec"), driver.__dict__)
    return driver


@contextmanager
def profile_steps(inference, trace_dir, selected):
    """Bracket each synchronized weather step separately to bound trace memory."""
    import jax
    previous_update = inference.Heartbeat.update
    active = None

    def update(heartbeat, phase, step=0):
        nonlocal active
        if phase == "rollout" and active == step:
            jax.profiler.stop_trace()
            active = None
        previous_update(heartbeat, phase, step)
        if phase == "rollout" and step + 1 in selected:
            path = trace_dir / ("step-%02d" % (step + 1))
            path.mkdir(parents=True, exist_ok=False)
            jax.profiler.start_trace(str(path))
            active = step + 1

    inference.Heartbeat.update = update
    try:
        yield
    finally:
        inference.Heartbeat.update = previous_update
        if active is not None:
            jax.profiler.stop_trace()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("h3", "regular3"), required=True)
    parser.add_argument("--steps", type=int, choices=(3, 30), required=True)
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--gate-sha", required=True)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    driver = load_driver(args.steps)
    if driver.sha(args.gate) != args.gate_sha:
        raise ValueError("Fresh per-card gate digest mismatch")
    # accepted_gate() still verifies the new UUID, JAX versions, runtime SHA,
    # native shapes, precision witnesses, and absence of an NVIDIA override.
    driver.EXPECTED_GATE_SHA = args.gate_sha
    import bw_vertex_anchor_adapter_060 as anchor
    original_anchor = anchor.install_bw_vertex_anchor
    audit = {"variant": args.variant, "weather_steps": args.steps,
             "receiver_trace_hits": 0, "decoder_fallbacks": 0, "frozen_runner_sha256": FROZEN_SHA}
    selected = {2} if args.steps == 3 else set(range(2, 31))

    @contextmanager
    def with_trial(denoiser, mesh, **kwargs):
        import jraph
        from gencast_jax import inference
        decoder = install(denoiser._DenoiserArchitecture, jraph.segment_sum, audit)
        with original_anchor(denoiser, mesh, **kwargs) as graph_report:
            with decoder if args.variant == "regular3" else nullcontext():
                with profile_steps(inference, args.run / "profiles", selected):
                    yield graph_report

    anchor.install_bw_vertex_anchor = with_trial
    sys.argv = [str(FROZEN), "--group", "QK", "--k4-policy", "pad32",
                "--run-dir", str(args.run), "--precision-gate", str(args.gate),
                "--expected-gpu-uuid", args.uuid, "--graph-cache-dir", "/aligned-graph-cache", "--execute"]
    try:
        result = driver.main()
        if result != 0:
            return result
        if args.variant == "regular3" and (not audit["receiver_trace_hits"] or audit["decoder_fallbacks"]):
            raise RuntimeError("Candidate receiver reduction was not confirmed")
        for step in sorted(selected):
            traces = list((args.run / "profiles" / ("step-%02d" % step)).rglob("*.xplane.pb"))
            if len(traces) != 1 or traces[0].stat().st_size == 0:
                raise RuntimeError("Missing or ambiguous step trace: " + str(step))
        audit["captured_steps"] = sorted(selected)
        driver.write(args.run / "trial.json", audit)
        return 0
    finally:
        anchor.install_bw_vertex_anchor = original_anchor


if __name__ == "__main__":
    sys.exit(main())
