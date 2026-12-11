"""One FlagTree program per attention row, with a shared mask across the four heads."""
import hashlib
import json
from pathlib import Path
import sys

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from safety_contracts import verify_null_scratch


@triton.jit
def gencast_masked_softmax_rne(X, Mask, Y, K: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    # Layout is [tile, head, query, key]; the mask is [tile, query, key].
    mask_row = row // 2048 * 512 + row % 512
    col = tl.arange(0, WIDTH)
    values = tl.load(X + row.to(tl.int64) * K + col, col < K, other=0.0)
    keep = tl.load(Mask + mask_row.to(tl.int64) * K + col, col < K, other=0)
    logits = tl.where(keep != 0, values * 0.08838834764831845, -1.e30)
    logits = tl.where(col < K, logits, -float("inf"))
    exps = tl.exp(logits - tl.max(logits, axis=0))
    probs = exps / tl.sum(exps, axis=0)
    # Preserve FP32 through normalization. Round to 10 fraction bits at the output;
    # on an exact tie the least significant retained bit selects the even neighbor.
    bits = probs.to(tl.uint32, bitcast=True)
    rounded = (bits + 0xfff + ((bits >> 13) & 1)) & 0xffffe000
    rounded = tl.where((bits & 0x7fffffff) > 0x7f800000, bits, rounded)
    tl.store(Y + row.to(tl.int64) * K + col, rounded.to(tl.float32, bitcast=True), col < K)


def build(root):
    for k in (4096,7168,7680,8192):
        source = ASTSource(gencast_masked_softmax_rne, {"X":"*fp32","Mask":"*u8","Y":"*fp32"},
                           constexprs=dict(K=k, WIDTH=triton.next_power_of_2(k)))
        compiled = triton.compile(source, target=GPUTarget("hip","gfx938",64),
                                  options={"num_warps":4,"num_stages":1})
        verify_null_scratch(compiled.asm["llir"], compiled.metadata.profile_scratch_size)
        code = compiled.asm["hsaco"]
        (root / f"softmax-{k}.hsaco").write_bytes(code)
        (root / f"softmax-{k}.json").write_text(json.dumps(dict(kernel=compiled.metadata.name, output_rne=True,
            shared=compiled.metadata.shared, sha256=hashlib.sha256(code).hexdigest())))
        print(k, compiled.metadata.name, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
