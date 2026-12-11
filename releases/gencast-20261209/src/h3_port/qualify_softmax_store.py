"""Compare fused-store probabilities bit for bit against JAX RNE on captured block-00 Q/K."""
import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from h3_port import fused_softmax, reference_softmax
from h3_port.backend import RectangularBackend
from h3_port.rectangular import BUCKETS, canonical_qk, load_plan


@jax.jit
def compare(logits, mask):
    original = reference_softmax.apply(logits, mask)
    expected = jax.lax.reduce_precision(original, exponent_bits=8, mantissa_bits=10)
    candidate = fused_softmax.apply(logits, mask)
    bits = lambda p: jax.lax.bitcast_convert_type(p, jnp.uint32)
    return (jnp.count_nonzero(bits(expected) != bits(candidate)),
            jnp.all(jnp.isfinite(expected)), jnp.count_nonzero(candidate))


def main(run):
    capture = Path("/np104/np104-av-capture-r2")
    if not (capture/"block00/complete").exists():
        raise ValueError("Incomplete block-00 projections")
    expected_hash = {name: digest for digest,name in
                     (line.split() for line in (capture/"projections.sha256").read_text().splitlines())}
    inputs = []
    for name in ("block00/q.npy", "block00/k.npy"):
        path = capture/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash[name]:
            raise ValueError("Unexpected projection " + name)
        inputs.append(jax.device_put(np.load(path, allow_pickle=False)))
    q, k = inputs
    reference_softmax.register("/np104/softmax-build-r1")
    fused_softmax.register("/np104/softmax-rne-build-r1")
    backend = RectangularBackend(jax,jnp,"/aligned/h3_port/artifacts")
    _,_,groups = load_plan("/aligned/h3_port/assets/rect-plan")
    tiles = jnp.pad(q,((0,-q.shape[0]%512),(0,0),(0,0))).reshape(-1,512,4,128)
    rows = []
    for ids, keys, mask in groups:
        logits = canonical_qk(tiles[ids], k[keys], backend.batched_matmul)
        mismatches, finite, nonzero = jax.device_get(compare(logits, mask))
        row = dict(shape=list(logits.shape), elements=int(logits.size), mismatch_bits_elements=int(mismatches),
                   finite=bool(finite), nonzero=int(nonzero))
        rows.append(row)
        print(json.dumps(row), flush=True)
        (run/"probability-bitwise.json").write_text(json.dumps(rows,indent=2))
        if mismatches or not finite or not nonzero:
            raise ValueError("Fused RNE probabilities differ from the separate reference")
        del logits
    if {row["shape"][-1] for row in rows} != set(BUCKETS):
        raise ValueError("Incomplete bucket coverage")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
