"""Launch the release predictor with its exclusive card guard and per-frame accuracy output."""
import argparse
import json
from pathlib import Path
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('delivery', type=Path)
p.add_argument('output', type=Path)
p.add_argument('card', type=int)
a = p.parse_args()
release = a.delivery / 'releases/graphcast-20261129'
sys.path.insert(0, str(release / 'src'))
from graphcast_bench.delivery.catalog import resolve_plan, read, verify_artifact
from graphcast_bench.delivery.cli import verify_source
from graphcast_bench.delivery.devices import select, admit
from graphcast_bench.delivery.replay_container import Session

plan = resolve_plan(release, 'bw1100', 'operational-025deg-13l-b1', 'infer-full40')
verify_source(release)
card, = select('bw1100', 1, [a.card])
a.output.mkdir(parents=True)
lock = read(release / 'configs/artifacts.lock.json')
for relative in set(plan['artifacts'].values()):
    verify_artifact(a.delivery, relative, lock['artifacts'][relative],
                    manifest_name=lock.get('manifests',{}).get(relative,'manifest.json'),
                    cache_dir=a.output.parent/'.verification-cache')
env = read(a.delivery / plan['artifacts']['environment'] / 'manifest.json')
s = Session(release, plan, env, a.output, card)
mounts = [(s.linear,'/probe','ro'),(s.engine/'inference','/experiment','ro'),
          (s.engine/'validation','/validation','ro'),(s.assets['model']/'weights.npz','/weights.npz','ro'),
          (a.output,'/out','rw'),(Path(__file__).resolve().parent,'/accuracy','ro')]
variables = read(s.config/'inference-env.json')
variables.update(ROCR_VISIBLE_DEVICES=str(a.card), EXPECTED_PCI=card['pci'],
                 PYTHONPATH='/release/src:/release/third_party/graphcast:/probe:/experiment:/validation')
try:
    command = s.command(a.output,mounts,variables,['/accuracy/capture.py','bw1100'],True,'/probe')
    for attempt in range(5):
        try:
            s.launch(a.output, command)
            break
        except RuntimeError as error:
            if ('Cannot establish GPU ownership' not in str(error) or attempt == 4
                    or (a.output/'output.log').exists()):
                raise
            print('Admission deferred:', error, flush=True)
            time.sleep(10)
finally:
    s.restore_owner()
