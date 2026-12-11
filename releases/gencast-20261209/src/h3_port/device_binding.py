"""Resolve the admitted hy-smi card label using the actual HIP device PCI."""
import ctypes
import json
import os
from pathlib import Path
from h3_port.safety_contracts import check_pci


def physical_card():
    bus = ctypes.create_string_buffer(32)
    hip = ctypes.CDLL("libamdhip64.so")
    count = ctypes.c_int()
    if hip.hipGetDeviceCount(ctypes.byref(count)) or count.value != 1 or hip.hipDeviceGetPCIBusId(bus,32,0):
        raise RuntimeError("Expected a single HIP-visible BW1100")
    snapshot=json.loads(Path("/run-result/start-resources.json").read_text())
    index=int(os.environ["NP104_CARD"])
    check_pci(snapshot[f"card{index}"]["PCI Bus"].split()[0],bus.value.decode())
    return index


if __name__=="__main__":
    print("Verified physical card",physical_card(),flush=True)
