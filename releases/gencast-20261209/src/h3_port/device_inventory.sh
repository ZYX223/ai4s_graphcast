#!/usr/bin/env bash
set -euo pipefail
venv=${GENCAST_VENV:?}
prefix=${GENCAST_PREFIX:?}
image=${GENCAST_IMAGE:?}
ld=${GENCAST_LD:?}
docker run --rm --network none --runtime runc --device /dev/kfd --device /dev/mkfd --device /dev/dri --group-add video -v /opt/hyhal:/opt/hyhal:ro --mount "type=bind,src=$venv,dst=$prefix,readonly" -e "LD_LIBRARY_PATH=$ld" --entrypoint bash "$image" -c '
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
python - <<PYIN
import ctypes
hip=ctypes.CDLL("libamdhip64.so")
n=ctypes.c_int()
assert hip.hipGetDeviceCount(ctypes.byref(n))==0
for i in range(n.value):
    bus=ctypes.create_string_buffer(32)
    assert hip.hipDeviceGetPCIBusId(bus,32,i)==0
    print(i,bus.value.decode())
PYIN
'
