"""GPU36 rootless Docker uses one verified PCI device and the matching host driver."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument('delivery', type=Path)
p.add_argument('output', type=Path)
p.add_argument('card', type=int)
a = p.parse_args()
release = a.delivery/'releases/graphcast-20261129'
sys.path.insert(0, str(release/'src'))
from graphcast_bench.delivery.cli import verify_source
from graphcast_bench.delivery.devices import admit, select
from graphcast_bench.platforms.environment import XLA_FLAGS

verify_source(release)
card, = select('h100', 1, [a.card])
a.output.mkdir(parents=True)
def read_output(*args):
    return subprocess.check_output(args, universal_newlines=True).strip()
manifest = json.loads((a.delivery/'environments/h100/tf32-v1/manifest.json').read_text())
image = json.loads(read_output('docker','inspect','--type=image','gencast-h100-selfcontained:7c32a64'))[0]
if image['Id'] not in (manifest['image'], manifest['image_config_digest']):
    raise ValueError('H100 image identity mismatch')
pci = card['pci']
fields = dict(row.split(':',1) for row in (Path('/proc/driver/nvidia/gpus')/pci/'information').read_text().splitlines() if ':' in row)
if fields['GPU UUID'].strip() != card['uuid']:
    raise ValueError('PCI and UUID disagree')
python = manifest['python']
cmd = ['docker','run','--rm','--pull=never','--runtime','runc','--network','none','--shm-size=8g',
       '--entrypoint',python,'--workdir','/tmp']
for dev in ('/dev/nvidia'+fields['Device Minor'].strip(),'/dev/nvidiactl','/dev/nvidia-uvm'):
    cmd += ['--device',dev]
mounts = [(release,'/release','ro'),(a.delivery/'data','/materials','ro'),
          (a.delivery/'environments/h100/tf32-v1/deps','/minimal/deps','ro'),
          (Path(__file__).resolve().parent,'/accuracy','ro'),(a.output,'/out','rw')]
driver = read_output('nvidia-smi','-i',str(a.card),'--query-gpu=driver_version','--format=csv,noheader')
for lib in ('libcuda.so.1','libnvidia-ml.so.1','libnvidia-ptxjitcompiler.so.1','libnvidia-nvvm.so.4','libnvidia-gpucomp.so.'+driver):
    mounts.append(((Path('/usr/lib/x86_64-linux-gnu')/lib).resolve(strict=True),'/probe-driver/'+lib,'ro'))
for src,dst,mode in mounts:
    cmd.extend(['-v',f'{src}:{dst}:{mode}'])
engine = '/release/src/graphcast_bench/engines/operational_h100'
oldenv = dict(entry.split('=',1) for entry in image['Config']['Env'])
env = dict(HOME='/tmp',PYTHONDONTWRITEBYTECODE='1',XLA_FLAGS=XLA_FLAGS,JAX_PLATFORMS='cuda',
           CUDA_VISIBLE_DEVICES=card['uuid'],XLA_PYTHON_CLIENT_PREALLOCATE='false',
           PYTHONPATH='/release/src:'+engine+'/frozen/third_party/graphcast:/minimal/deps',
           DEVICE_INFO=json.dumps(card),LD_LIBRARY_PATH='/probe-driver:'+oldenv.get('LD_LIBRARY_PATH',''),
           GRAPHCAST_VARIANT='shifted_mesh',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
for k,v in env.items():
    cmd += ['-e', k+'='+v]
cmd += [image['Id'],engine+'/clone3_compat_exec.py','--',python,'-Bu','/accuracy/capture.py','h100']
(a.output/'launch.json').write_text(json.dumps(cmd,indent=2))
(a.output/'admission.json').write_text(json.dumps(admit('h100',[card]),indent=2))
subprocess.run(cmd, check=True)
