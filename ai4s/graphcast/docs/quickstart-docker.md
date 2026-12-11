# Docker compatibility commands

Run from `ai4s/graphcast`. These commands preserve the original container
workflow. For the six current model recipes use the [public entry](../README.md)
in a prepared environment. The Docker images below have their own dependencies.

Use `./quickstart docker --help` for the legacy options. Older commands without
the `docker` prefix still work. Adding `--dry-run` describes the probe without
detecting hardware, downloading data or contacting Docker. The smoke test calls
`scripts/infer.sh --smoke` inside the container and keeps the legacy output paths.
On 810E this also uses the public entry's allocation checks. The training probe
uses the historical SGD worker. Its timings do not qualify for formal training MFU.

## Usage

```
./quickstart docker [MODE] [OPTIONS...]
```

### Modes

| Command | Action | Docker | Typical time |
|---------|--------|--------|-------------|
| `./quickstart` | **Inference** (default) | Auto | ~30 sec |
| `./quickstart infer` | Inference only | Auto | ~30 sec |
| `./quickstart train` | Legacy SGD probe (4-GPU, 3 steps) | Auto | ~1-10 min |
| `./quickstart all` | Inference and legacy SGD probe | Auto | ~2-15 min |
| `./quickstart container-only` | Start container, nothing else | Auto | ~5 sec |

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--rm` | off | Remove Docker container after execution |
| `--image IMAGE` | platform default | Custom Docker image |
| `--devices a,b,c,d` | auto-detect | Comma-separated GPU/NPU IDs (e.g. `0,1,2,3`) |
| `--steps N` | 3 | Legacy probe steps, not formal optimizer updates |
| `--flagos-mode MODE` | `off` | `flaggems` to enable FlagGems |
| `--flaggems-ops OPS` | platform profile | Optional comma-separated override |
| `--flaggems-config PATH` | inference/training profile | Operator profile override |
| `--flaggems-variant NAME` | `installed` | `installed`, `official`, or `internal` |
| `--flaggems-src PATH` | - | Explicit FlagGems source root override |
| `--data-source PATH` | — | Accepted for compatibility only. Place extracted files under `data/` to skip download. |

### Auto-Detection

quickstart probes for `nvidia-smi`, `npu-smi`, `rocm-smi`, or PPU `nvidia-smi`
to identify the four platforms listed below, then selects 4 free devices (lowest IDs
with < 5 GB memory). S5000 and C550 currently use the canonical manual entry points
inside their prepared containers; their model and FlagGems routing remain in this same
repository.

| Platform | Image | Container name |
|----------|-------|---------------|
| NVIDIA H100 | chenwei/graphcast_flaggems5.0.2 | `qs_graphcast_nvidia` |
| Ascend 910C | chenwei/graphcast_flaggems5.3.0rc2 | `qs_graphcast_ascend` |
| Hygon (HIP) | chenwei/graphcast_flaggems5.0.2 | `qs_graphcast_hygon` |
| PPU-ZW810E | chenwei/graphcast_flaggems5.3.0rc2_verified_5op | `qs_graphcast_ppu` |

### Examples

```bash
# Quick environment check
./quickstart

# Inference only, cleanup container after
./quickstart --rm infer

# Just start the container, don't run anything
./quickstart container-only

# Training with specific GPUs
./quickstart train --devices 4,5,6,7 --steps 10

# Enable the legacy training probe profile
./quickstart train --flagos-mode flaggems

# Compare matched upstream and internal optimized runtimes
bash tools/prepare_flaggems_runtime.sh
./quickstart infer --flagos-mode flaggems --flaggems-variant official
./quickstart infer --flagos-mode flaggems --flaggems-variant internal

# Explicit operators remain available as a debugging override
./quickstart infer --flagos-mode flaggems --flaggems-ops "index,addmm"
```

## Data

The Docker helper auto-downloads data on first run from:
```
https://github.com/yuk1n4/ai4s_graphcast/releases/download/v1.0-data-25km/graphcast_25km_data.tar.gz
```

Or download manually:
```bash
curl -LO https://github.com/yuk1n4/ai4s_graphcast/releases/download/v1.0-data-25km/graphcast_25km_data.tar.gz
tar -xzf graphcast_25km_data.tar.gz
```

Archive contents (~1 GB):
```
data/
├── cases/operational_25km/   # inputs.nc, targets.nc, forcings.nc
├── stats/                    # normalization statistics
├── checkpoints/              # pretrained weights (137 MB)
└── wheelhouse/               # offline Python packages (Ascend + PPU)
```
