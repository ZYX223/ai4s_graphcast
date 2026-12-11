"""Run the model imports and QK CPU contracts in the BW1100 image, without device mounts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gencast_pipeline import delivery as d
from gencast_pipeline.platforms.bw1100.environment import DRIVER_LD

def main():
    d.OUTPUT.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="cpu-check-", dir=d.OUTPUT))
    run.chmod(0o750)
    command = ["docker", "run", "--rm", "--network", "none", "--cpus", "4",
               "--user", f"{os.getuid()}:{os.getgid()}", "-w", "/aligned"]
    mounts = [(d.SOURCE, "/aligned"), (d.SOURCE / "gencast/train/bw1100", "/aligned/gencast/train"),
              (d.SOURCE / "gencast/infer/runtime/bw1100", "/aligned/gencast/infer/runtime"),
              (d.SOURCE / "audits/bw1100", "/aligned/audits"), (d.ENVIRONMENT/"conda-env", d.PREFIX),
              (d.OVERLAY, "/gencast-deps"), (Path("/opt/hyhal"), "/opt/hyhal")]
    for source, target in mounts:
        command += ["--mount", f"type=bind,src={source},dst={target},readonly"]
    command += ["--mount", f"type=bind,src={run},dst=/aligned/outputs/audits",
                "-e", "JAX_PLATFORMS=cpu", "-e", "CUDA_VISIBLE_DEVICES=", "-e", "ROCR_VISIBLE_DEVICES=",
                "-e", "HIP_VISIBLE_DEVICES=", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/tmp",
                "-e", "PYTHONPATH=/gencast-deps:/aligned:/aligned/gencast/model/src/third_party/weathernext",
                "-e", "LD_LIBRARY_PATH="+DRIVER_LD, "--entrypoint", d.PREFIX+"/bin/python", d.IMAGE]
    print(run, flush=True)
    commands = [
        ("model", ["-c", """import json, jax, jaxlib, numpy, scipy, trimesh, zarr, optax
from importlib.metadata import version
from graphcast import gencast, denoiser, sparse_transformer
actual = {m.__name__: m.__version__ for m in (jax, jaxlib, numpy, scipy, trimesh)}
expected = {'jax':'0.6.0', 'jaxlib':'0.6.0', 'numpy':'1.26.3', 'scipy':'1.14.1', 'trimesh':'4.5.3'}
assert actual == expected, actual
assert jax.default_backend() == 'cpu'
print(json.dumps(dict(packages=actual, flagtree=version('flagtree'), backend=jax.default_backend())))"""]),
        ("rectangular", ["-m", "unittest", "h3_port.tests.test_port"]),
        ("training", ["/aligned/audits/train/runtime_contract.py", "--runtime-root",
                      "/aligned/gencast/infer/runtime", "--real-jax"]),
    ]
    for name, arguments in commands:
        with (run/(name+".log")).open("w") as log:
            result = subprocess.run(command + arguments, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"CPU check failed: {run}/{name}.log (exit {result.returncode})")
    print("CPU checks passed", run)

if __name__ == "__main__":
    main()
