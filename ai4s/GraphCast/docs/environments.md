# GraphCast 训推环境

同一型号的训练和推理共用一套环境。优先使用平台已配好的驱动、运行库、PyTorch 和编译器。通用依赖和平台补丁只需准备一次，模型与 [FlagGems 源码](../configs/operators/README.md)独立更新。已有匹配环境可直接进入[复现流程](reproduction.md)。

## 平台软件版本

| 平台 | 架构 | Python | 运行库 | PyTorch 发行包 | Triton 模块 | FlagTree 发行包 |
| --- | --- | --- | --- | --- | --- | --- |
| C550 | x86_64 | 3.12.11 | MACA 3.8.1 | 2.10.0+metax3.8.1.0 | 3.6.0 | 厂商 Triton |
| BW1101 | x86_64 | 3.10.12 | DTK 26.04 | 2.10.0+das.opt1.dtk2604.2606151054.g98b1a8 | 3.6.0 | 0.6.0+hcu.git46341ffa |
| 810E | x86_64 | 3.12.3 | PPU | 2.10.0 | 3.5.0 | 厂商 Triton |
| S5000 | x86_64 | 3.10.12 | MUSA 4.3.5 | 2.9.0 | 3.6.0 | 0.6.0+mthreads3.6 |
| 910C | aarch64 | 3.11.15 | CANN 9.0.0 | 2.10.0 | 3.5.1 | 0.6.0+ascend3.5.317f15a |

H100 参考环境使用 PyTorch `2.10.0a0+b558c986e8.nv25.11` 和 CUDA 13.0。使用 Native，无需准备 FlagGems。重建 H100 训练时需在可写的 Linux 源码目录中安装 NumPy、setuptools、Python 头文件及 C 编译器，然后运行 `python tools/build_h100_pool.py build_ext --inplace`。

## 平台依赖

驱动为实测版本。FlagTree 自带 Triton 模块，使用它的平台无需再安装 Triton。优先预装额外依赖。若平台环境只读，按[平台配置](../configs/platforms.json)中 `mounts` 的目标路径挂载对应文件。

| 型号 | 参考驱动 | 配置要求 |
| --- | --- | --- |
| C550 | KMD 3.3.12 | 使用 MACA 配套的 Triton 发行包 `3.6.0+metax3.8.1.0`。 |
| BW1101 | 6.4.0-V1.7.0c | 宿主机提供 hyhal，HCU 编译器需带[两份 XF32 补丁](#海光-xf32)。Torch 导入版本为 `2.10.0`。 |
| 810E | alixpu 2.1.1-rbd225061717 | 厂商 Triton 发行包 `3.5.0+gitcc5446cf`，设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`。 |
| S5000 | 3.3.5-server | `torch_musa` 2.9.0 导入版本为 `2.9.0+571893f`。从 [FlagTree 索引](https://resource.flagos.net/repository/flagos-pypi-hosted/simple/flagtree/)获取上表构建，设置 `FLAGTREE_BACKEND=mthreads`。仅覆盖率采集需要平台提供 MUPTI 1.0.8 并设置 `LD_PRELOAD=/mupti/libmupti.so.1.0`。 |
| 910C | 26.2.rc1 | `torch_npu` 2.10.0、`pybind11` 3.0.4，Torch 导入版本为 `2.10.0+cpu`。向环境提供方获取上表指定构建的 FlagTree wheel 或安装目录，通用 `0.6.0+ascend3.5` 构建有差异。加载 CANN 环境，`TORCH_DEVICE_BACKEND_AUTOLOAD` 训练设为 0，推理设为 1。 |

## 补装 Python 依赖

以下命令适用于五个国产平台，将 `platform` 改为[目标型号](../README.md#预览启动计划)，从启动计划提取实测版本。未锁定的包沿用 [requirements.txt](../requirements.txt) 的范围。

```bash
set -eo pipefail
platform=c550
deps="$HOME/graphcast-deps/$platform"
mkdir -p "$deps"
bash scripts/train.sh --platform "$platform" --dry-run | jq -e '.reference_environment' > "$deps/env.json"
jq -er '.packages | to_entries[] | "\(.key)==\(.value)"' "$deps/env.json" > "$deps/versions.txt"
python3 -m pip install --target "$deps/python" -r requirements.txt -r "$deps/versions.txt"
export PYTHONPATH="$deps/python${PYTHONPATH:+:$PYTHONPATH}"
```

离线安装时给 pip 加 `--no-index --find-links /path/to/wheels`。首次安装用空目录，后续任务只需将同一目录下的 `python` 加入 `PYTHONPATH`。使用已有挂载包时，按对应任务预览的 `reference_environment` 加载 `setup_script`，将 `path_prepend` 和 `pythonpath` 分别加到 `PATH` 和 `PYTHONPATH` 开头，并应用 `env`。这些字段由平台任务配置，启动器仅展示要求。

## 海光 XF32

向环境提供方获取 `compiler_hcu.py` 和 `hcu_xf32_lowering.py`。将 `XF` 指向补丁目录，按下列命令校验，再按 `mounts` 中的同名目标路径挂载。已预装时直接校验后端目录。

```bash
jq -r '.models.BW1101.reference_environment.sha256 | to_entries[] | "\(.value)  \(.key)"' configs/platforms.json |
  (cd "$XF" && sha256sum -c -)
```

在分配到设备的环境中确认 Triton 接受 TF32 请求。

```bash
python3 - <<'PY'
from triton.compiler.compiler import make_backend
from triton.runtime import driver
target = driver.active.get_current_target()
assert "tf32" in make_backend(target).parse_options({}).allowed_dot_input_precisions
PY
```
