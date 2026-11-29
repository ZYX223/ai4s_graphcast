"""Assemble the tested in-container paths from the release and its locked materials."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

from .catalog import read
from .replay_guard import run_exclusive


def overlay(source, target):
    """Copy immutable inputs into a private, writable run. Never overwrite a file."""
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir()):
        dest = target/path.name
        if path.is_dir():
            overlay(path, dest)
        elif dest.exists():
            raise ValueError("Duplicate payload " + str(dest))
        else:
            shutil.copyfile(str(path), str(dest))


class Session:
    def __init__(self, release, plan, environment, output, device):
        self.release = release
        self.output = output
        self.device = device
        self.environment = environment
        self.bundle = release.parents[1]
        self.assets = {k:self.bundle/v for k,v in plan['artifacts'].items()}
        self.config = release/'configs/runtime/bw1100_replay'
        self.engine = release/'src/graphcast_bench/engines/bw1100_replay'
        self.linear = output/'runtime/linear'
        overlay(self.assets['linear'], self.linear)
        overlay(release/'kernels/flagtree_linear/interface', self.linear)
        overlay(self.config/'linear', self.linear)

    def command(self, stage, mounts, env, args, gpu=False, cwd='/experiment'):
        # Container-visible paths are part of the JAX cache key and FFI build receipts.
        runtime = self.environment
        command = ['docker','run','--rm','--network=none','-w',cwd]
        if gpu:
            name = hashlib.sha256(str(stage.resolve()).encode()).hexdigest()[:18]
            command += ['--name','gc-replay-'+name,'--device=/dev/kfd','--device=/dev/dri',
                        '--security-opt=seccomp=unconfined','--shm-size=1g']
        common = [(self.release, '/release', 'ro'), (self.bundle/'data','/materials','ro'),
                  (self.assets['reference'],'/reference','ro')]
        common += [(self.assets['environment']/item['source'], item['target'], 'ro') for item in runtime['mounts']]
        for host, inside, mode in common + mounts:
            if not host.exists():
                raise FileNotFoundError(str(host))
            command += ['-v',str(host)+':'+inside+':'+mode]
        variables = dict(runtime['environment'], HOME='/tmp', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
        variables.update(env)
        for key,value in variables.items():
            command += ['-e',key+'='+str(value)]
        return command+['--entrypoint',runtime['python'],runtime['image'],'-Bu']+args

    def launch(self, stage, command):
        from .replay import write
        write(stage/'launch-command.json', command)
        code = run_exclusive(command, stage, [self.device], self.release)
        if code:
            raise RuntimeError("GPU worker exited {}. See {}".format(code,stage/'output.log'))

    def validate(self, stage, command):
        with (stage/'validation.log').open('a') as log:
            code = subprocess.call(command,stdout=log,stderr=subprocess.STDOUT)
        if code:
            raise RuntimeError("Validation exited {}. See {}".format(code,stage/'validation.log'))

    def restore_owner(self):
        # The container writes checkpoints as root. Return only this job's new output to the caller.
        subprocess.run(['docker','run','--rm','--network=none','-v',str(self.output)+':/job',
                        '--entrypoint','/bin/chown',self.environment['image'],'-Rh',
                        '{}:{}'.format(os.getuid(),os.getgid()),'/job'],check=True)
