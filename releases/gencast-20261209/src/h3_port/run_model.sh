#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
card=${1:?Select an idle HCU from 0 to 7, 10, or 15}
tag=${2:?Choose a fresh run tag}
variant=${3:?baseline or candidate}
steps=${4:?3 or 30}
[[ "$variant" == baseline || "$variant" == candidate ]]
[[ "$steps" == 3 || "$steps" == 30 ]]
qk_impl=${5:?r8 or rocblas}
[[ "$qk_impl" == r8 || "$qk_impl" == rocblas ]]
profile=hipprof
[[ "$card" =~ ^([0-7]|10|15)$ && "$tag" =~ ^[a-z0-9][a-z0-9-]+$ ]]
[[ "$profile" == jax || "$profile" == hipprof || "$profile" == hipprof-probe ]]
run=${GENCAST_OUTPUT_ROOT:-$root/outputs}/$tag
mkdir "$run"
trap 'code=$?; printf "%s\n" "$code" >"$run/exit-code.txt"' EXIT
exec >"$run/run.log" 2>&1
ulimit -c 0
date -Is >"$run/started-at.txt"
sha256sum "$root/../release.json" >"$run/release.sha256"
/opt/hyhal/bin/hy-smi --showuse --showmeminfo vram --showbus --json >"$run/start-resources.json"
/opt/hyhal/bin/hy-smi --showpids >"$run/start-processes.txt"
venv=${GENCAST_VENV:?}
prefix=${GENCAST_PREFIX:?}
image=${GENCAST_IMAGE:?}
ld=${GENCAST_LD:?}
inner=/aligned/h3_port/short_inner.sh
bash h3_port/device_inventory.sh >"$run/hip-pci-order.txt"
rocr_id=$(python3 - "$run" "$card" <<'MAP'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
expected=json.loads((root/'start-resources.json').read_text())['card'+sys.argv[2]]['PCI Bus'].split()[0]
hits=[s.split()[0] for s in (root/'hip-pci-order.txt').read_text().splitlines() if len(s.split())==2 and s.split()[1].lower()==expected.lower()]
assert len(hits)==1
print(hits[0])
MAP
)
docker run --rm --name "$tag" --network none --runtime runc --cpus 16 --shm-size 16g --pid=host \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri --group-add video --cap-add SYS_NICE \
  --mount "type=bind,src=$GENCAST_LOCKS/gencast-hcu${card}.lock,dst=/card.lock,readonly" \
  --mount "type=bind,src=$venv,dst=$prefix,readonly" \
  --mount "${GENCAST_WEIGHTS_MOUNT:?}" --mount "${GENCAST_STATS_MOUNT:?}" \
  --mount "${GENCAST_DATASET_MOUNT:?}" --mount "${GENCAST_CANONICAL_MOUNT:?}" \
  --mount "type=bind,src=$GENCAST_KERNELS/qk-build,dst=/qk-build,readonly" -e GENCAST_QK_IMPL="$qk_impl" \
  -e NP104_CARD="$card" -e NP104_MODEL="$variant" -e NP104_STEPS="$steps" -v "$GENCAST_KERNELS/np104:/np104:ro" -v "$GENCAST_OVERLAY:/gencast-deps:ro" -v "$GENCAST_KERNELS/assets:/aligned/h3_port/assets:ro" -v "$GENCAST_KERNELS/artifacts:/aligned/h3_port/artifacts:ro" -v "$root:/aligned:ro" -v "$run:/run-result:rw" -w /aligned \
  -v "$root/gencast/infer/bw1100:/aligned/gencast/infer:ro" \
  -v "$root/gencast/infer/runtime/bw1100:/aligned/gencast/infer/runtime:ro" \
  -v "$root/audits/bw1100:/aligned/audits:ro" -v "$root/h3_port/qualify_flagtree_infer.py:/aligned/audits/qualify_flagtree.py:ro" -v /opt/hyhal:/opt/hyhal:ro \
  -e JAX_PLATFORMS=rocm -e XLA_MODE=native -e XLA_FLAGS=--xla_disable_hlo_passes=horizontal_loop_fusion \
  -e JAX_DEFAULT_MATMUL_PRECISION=highest -e JAX_ENABLE_COMPILATION_CACHE=false \
  -e JAX_THREEFRY_PARTITIONABLE=false -e JAX_DEFAULT_PRNG_IMPL=threefry2x32 \
  -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e ROCR_VISIBLE_DEVICES="$rocr_id" -e HIP_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=0 \
  -e "LD_LIBRARY_PATH=$ld" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e PYTHONPATH=/gencast-deps:/aligned \
  -e OPENBLAS_NUM_THREADS=8 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
  -e NUMPY_MADVISE_HUGEPAGE=0 \
  --entrypoint bash "$image" $inner "$card" /run-result "$profile"
