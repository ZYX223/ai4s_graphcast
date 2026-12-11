"""Run the same-device rectangular qualification under the original card lock."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from gencast_pipeline.platforms.bw1100.resources import snapshot

card = int(sys.argv[1])
if os.environ.get("ROCR_VISIBLE_DEVICES") != str(card):
    raise ValueError("Visible HCU must match the physical resource guard")
with Path("/card.lock").open("rb") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for index in range(3):
        state = snapshot(card)
        print(json.dumps({"resource_preflight": state}), flush=True)
        if not state["passed"]:
            raise RuntimeError("HCU resource check did not pass")
        if index < 2:
            time.sleep(3)

    import jax
    import jax.numpy as jnp
    from h3_port.backend import RectangularBackend
    from h3_port.qualify_qk import qualify

    backend = RectangularBackend(jax, jnp, Path(__file__).resolve().parents[1] / "artifacts")
    print(json.dumps({"passed": True, "physical_hcu": card, "buckets": qualify(backend)}))
