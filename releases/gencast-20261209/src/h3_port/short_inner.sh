#!/bin/bash
set -euo pipefail
cd /aligned
card=${1:?}
run=${2:?}
profile=${3:-jax}
exec 9</card.lock
flock -n 9
python - "$card" <<'PY'
import json
import sys
import time
from gencast_pipeline.platforms.bw1100.resources import snapshot

card = int(sys.argv[1])
for _ in range(3):
    state = snapshot(card)
    print(json.dumps({"resource_preflight": state}), flush=True)
    if not state["passed"]:
        raise SystemExit(20)
    time.sleep(3)
PY
python -m h3_port.device_binding
python -m h3_port.qualify_softmax_store "$run"
hipprof=(/public/software/compiler/dtk-26.04/bin/hipprof --hip-trace --trace-off --output-type 0)
if [[ "$profile" == hipprof-probe ]]; then
  "${hipprof[@]}" -o "$run/trace" python /aligned/h3_port/probe_hipprof.py
  exit
fi
printf '%s\n' '{"phase":"fp32_control_gate"}'
python /aligned/audits/raw_fp32_gate.py --project /aligned/gencast/model \
  --source-manifest /aligned/source-manifest.json --output-dir "$run/fp32" --hcu "$card" --run-gpu
printf '%s\n' '{"phase":"original_qk_gate"}'
library=/aligned/native/bw1100/flagtree/libgencast_flagtree_qk_ffi.so
compiled=/aligned/native/bw1100/flagtree/compile-a2
python /aligned/audits/qualify_flagtree.py --library "$library" --compiled-dir "$compiled" \
  --output "$run/selected/result.json"
mkdir -p "$run/candidate"
printf '{"phase":"rollout","variant":"%s","steps":%s}\n' "$NP104_MODEL" "$NP104_STEPS"
launcher=(python)
if [[ "$profile" == hipprof ]]; then
  launcher=("${hipprof[@]}" -o "$run/trace" bash /aligned/h3_port/record_child.sh "$run/child-exit-code.txt" python)
fi
profile_args=()
last=2
if [[ $NP104_STEPS == 30 ]]; then last=30; fi
for ((i=2;i<=last;i++)); do profile_args+=(--profile-step "$i"); done
"${launcher[@]}" /aligned/gencast/infer/rollout.py --group QK --hcu "$card" --run-dir "$run/candidate" \
  --asset-root /assets --library "$library" --compiled-dir "$compiled" \
  --fast-gate "$run/selected/result.json" --fp32-gate "$run/fp32/result.json" \
  --flagtree-qk on --deterministic off --steps "$NP104_STEPS" "${profile_args[@]}" --profiler "$profile" --run
if [[ "$profile" == hipprof ]]; then
  [[ $(cat "$run/child-exit-code.txt") == 0 ]]
fi
