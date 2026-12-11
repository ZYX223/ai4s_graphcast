"""Set and verify MPOL_INTERLEAVE before exec; libc ABI, no JAX import."""

import ctypes, os, sys, json
from pathlib import Path


def node_ids(text):
    out = []
    for item in text.strip().split(","):
        if "-" in item:
            lo, hi = map(int, item.split("-"))
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(item))
    return out


nodes = node_ids(Path("/sys/devices/system/node/online").read_text())
lib = ctypes.CDLL("libnuma.so.1", use_errno=True)
lib.numa_allocate_nodemask.restype = ctypes.c_void_p
lib.numa_bitmask_setbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
lib.numa_bitmask_setbit.restype = ctypes.c_void_p
lib.numa_set_interleave_mask.argtypes = [ctypes.c_void_p]
mask = lib.numa_allocate_nodemask()
for n in nodes:
    lib.numa_bitmask_setbit(mask, n)
lib.numa_set_interleave_mask(mask)
mode = ctypes.c_int(-1)
maxnode = max(nodes) + 1
words = (ctypes.c_ulong * ((maxnode + 63) // 64))()
lib.get_mempolicy.argtypes = [
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.c_void_p,
    ctypes.c_ulong,
]
rc = lib.get_mempolicy(ctypes.byref(mode), words, maxnode, None, 0)
actual = [n for n in range(maxnode) if words[n // 64] & (1 << (n % 64))]
if rc or mode.value != 3 or actual != nodes:
    raise RuntimeError(
        "Actual NUMA interleave failed "
        + repr((rc, ctypes.get_errno(), mode.value, actual, nodes))
    )
print(
    json.dumps(
        {
            "numa_interleave_verified": True,
            "mode": mode.value,
            "nodes": actual,
            "pid": os.getpid(),
        }
    ),
    file=sys.stderr,
    flush=True,
)
os.execv(sys.argv[1], sys.argv[1:])
