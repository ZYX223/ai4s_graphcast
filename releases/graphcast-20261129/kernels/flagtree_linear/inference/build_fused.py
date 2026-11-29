"""Compile GraphCast Triton kernels offline in the BW1100 delivery environment."""
import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    selection = args.selection.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent
    runtime = Path('/recovery/graphcast-delivery/environments/bw1100/operational-v1')
    manifest = json.loads((runtime / 'manifest.json').read_text())
    cmd = ['docker', 'run', '--rm', '--network=none', '--user', f'{os.getuid()}:{os.getgid()}',
           '-v', f'{source}:/source:ro', '-v', f'{selection}:/selection.json:ro',
           '-v', f'{output}:/output', '-w', '/source']
    for item in manifest['mounts']:
        cmd.extend(['-v', f"{runtime / item['source']}:{item['target']}:ro"])
    env = dict(manifest['environment'], HOME='/tmp', TRITON_CACHE_DIR='/tmp/cache', PYTHONDONTWRITEBYTECODE='1')
    for key, value in env.items():
        cmd.extend(['-e', f'{key}={value}'])
    cmd.extend(['--entrypoint', manifest['python'], manifest['image'], '-u', '/source/build_kernels.py',
                '--selection', '/selection.json', '--output', '/output'])
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
