"""Logical Linear dimensions and the physical ABI seen by Triton and JAX."""
from typing import NamedTuple

VARIANTS = ("sw8", "tiny", "padded", "insw", "rebase", "slab", "outpad", "out64", "pair256", "pair128", "row_rne", "compact_rne", "padded_rne", "stream1024", "stream4096")


# Each tuple specifies row tile, column tile, K panel and waves per CTA.
# (stripe count, group of row tiles, serpentine traversal)
SCHEDULES = {
    "rowtile": (1, 1, False),
    "stripe4": (4, 8, False),
    "stripe8": (8, 8, False),
    "stripen": (8, 1, False),
    "snake": (1, 4, True),
}
MESH_TILES = {
    "shortm": (64, 128, 32, 4),
    "shortk": (128, 128, 16, 4),
    "shortmk": (64, 128, 16, 4),
    "compactwide": (64, 256, 16, 4),
    "flip128": (128, 128, 32, 4),
    "flipwide": (64, 256, 16, 4),
    "packk_lds": (128, 128, 32, 4),
    "packk_reg": (128, 128, 32, 4),
    "packn_reg": (128, 128, 32, 4),
    "addr128": (128, 128, 32, 4),
    "wide4": (128, 256, 32, 4),
    "wide8": (128, 256, 32, 8),
    "tall8": (256, 128, 32, 8),
    "midwide": (64, 256, 64, 4),
}
MESH_TILES.update({name: (128, 128, 32, 4) for name in SCHEDULES})
VARIANTS += tuple(MESH_TILES)


class LinearPlan(NamedTuple):
    name: str
    rows: int
    depth: int
    columns: int
    physical_k: int
    weight_columns: int
    output_columns: int
    tile: tuple
    round_in_kernel: bool
    rebase_rows: bool
    chunk_rows: int
    swizzle_b: bool


def plan_for(m, k, n, name):
    if min(m, k, n) <= 0 or name not in VARIANTS:
        raise ValueError("Invalid Linear shape or variant: {}".format((m,k,n,name)))
    if (k == 4) != (name == "tiny"):
        raise ValueError("K=4 uses the four-term FMA kernel")
    if name in MESH_TILES:
        if (m, k, n) != (327660, 1536, 512):
            raise ValueError("Mesh GEMM is qualified for the Operational edge projection")
        return LinearPlan(name, m, k, n, k, n, n, MESH_TILES[name][:3], False, name in SCHEDULES, 0, not name.startswith("flip"))
    if name in ("outpad", "out64") and n != 83:
        raise ValueError("Output padding is qualified for the decoder's 83 columns")
    if name in ("slab", "rebase") and (k,n) != (1536,512):
        raise ValueError("Row chunking and rebasing target the 1536 x 512 edge projections")
    if name in ("stream1024", "stream4096"):
        if k not in (1024, 1536) or n != 512:
            raise ValueError("Streaming RNE is qualified for the 512-column projections")
        return LinearPlan(name, m, k, n, k, n, n, (128, 128, 32), False, True, 0, True)
    if name in ("pair256", "pair128", "row_rne"):
        if (k, n) != (1536, 512):
            raise ValueError("Edge projections require K=1536, N=512")
        tiles = {"pair256": (64, 256, 32), "pair128": (128, 128, 32), "row_rne": (128, 128, 32)}
        return LinearPlan(name, m, k, n, k, n, n, tiles[name], True, True, 0, True)
    if name in ("compact_rne", "padded_rne"):
        if (k, n) != (512, 83):
            raise ValueError("Decoder requires K=512, N=83")
        columns = n if name == "compact_rne" else 128
        return LinearPlan(name, m, k, n, k, 128, columns, (128, 128, 32), True, False, 0, False)
    pad = name == "padded"
    padded_out = name in ("outpad", "out64")
    tile = (8,512,4) if name == "tiny" else (128,64 if name == "out64" else 128,32)
    if name == "tiny" and n != 512:
        raise ValueError("The small-K specialization expects 512 output columns")
    pk = ((k + 31)//32)*32 if pad else k
    pn = ((n + 127)//128)*128 if pad or padded_out else n
    return LinearPlan(name,m,k,n,pk,pn,pn if padded_out else n,tile,
                      name=="insw",name=="rebase",262144 if name=="slab" else 0,
                      name not in ("tiny","outpad","out64"))
