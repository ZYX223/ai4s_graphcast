# GraphCast 训推环境

五个国产平台各用一份本地镜像，训练、推理和覆盖率采集共用。镜像已包含通用 Python 依赖和平台补丁。模型和 [FlagGems 源码](../configs/operators/README.md)在镜像外独立更新。

## 选择镜像

| 平台 | 本地镜像 | 参考驱动 | 任务设置 |
| --- | --- | --- | --- |
| C550 | `zyx-local/graphcast:c550-py-e36f2af` | KMD 3.3.12 | 训推共用镜像内的 MACA 3.8.1 和配套 Triton。 |
| BW1101 | `zyx-local/graphcast:bw1101-py-e36f2af` | 6.4.0-V1.7.0c | 只读映射 `/usr/local/hyhal:/opt/hyhal`。XF32 补丁已内置。 |
| 810E | `zyx-local/graphcast:810e-py-e36f2af` | alixpu 2.1.1-rbd225061717 | 镜像已设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`。 |
| S5000 | `zyx-local/graphcast:s5000-py-e36f2af` | 3.3.5-server | 内置 FlagTree 和 MUPTI 1.0.8。仅采集覆盖率时预加载 MUPTI。 |
| 910C | `zyx-local/graphcast:910c-py-e36f2af` | 26.2.rc1 | 按 `mounts` 只读映射驱动、固件及安装信息。内置指定版 FlagTree 和 pybind11 3.0.4。 |

`zyx-local/graphcast` 是节点本地标签，尚未发布到镜像仓库。若任务平台已预置镜像，选择对应型号后直接核对镜像 ID。新节点可向平台管理员申请完整镜像归档。以下命令以 C550 为例。

```bash
# 源节点导出完整镜像并生成校验文件
docker image save -o graphcast-c550.tar zyx-local/graphcast:c550-py-e36f2af &&
  sha256sum graphcast-c550.tar > graphcast-c550.tar.sha256
```

将两个文件传至目标节点，在同一目录校验后导入。

```bash
sha256sum -c graphcast-c550.tar.sha256 && docker image load -i graphcast-c550.tar
```

增量构建包只含 Dockerfile、依赖及校验清单，不能直接用 `docker image load` 导入。需按随包说明使用相同的基础镜像重建。重建后镜像 ID 可能变化，需另行记录并核对环境。

在已加载完整镜像的宿主机上，用 Bash、Python 3.10+ 和 `jq` 从 `ai4s/GraphCast` 目录核对镜像 ID。将 `platform` 改为[目标型号](../README.md#预览启动计划)。

```bash
set -eo pipefail
platform=c550
ref=$(bash scripts/train.sh --platform "$platform" --dry-run | jq -e '.reference_environment')
image=$(jq -er '.image' <<<"$ref")
test "$(docker image inspect "$image" --format '{{.Id}}')" = "$(jq -er '.tested_image_id' <<<"$ref")"
jq '{image, tested_image_id, mounts}' <<<"$ref"
```

在平台任务中选择核对过的镜像并分配设备。启动器只展示[部署配置](../configs/platforms.json)，不创建容器。`mounts` 只列额外的宿主运行库和驱动文件。保留镜像自带的 `PYTHONPATH`，无需另装或挂载 Python 包。模型、算子、数据和输出目录见[复现指南](reproduction.md)。

## Python 依赖

**使用预置镜像时跳过安装。** 仅在独立环境做 CPU 工具检查时，可用 `python -m pip install -r requirements.txt`。这份[通用依赖](../requirements.txt)采用 BW1101 的 Python 3.10 环境中实测的 11 个包版本，PyTorch 单独安装。

重建国产平台环境时，先在宿主机从[平台清单](../configs/platforms.json)导出该型号训推共用的固定版本。以 C550 为例。

```bash
set -eo pipefail
platform=c550
mkdir -p runs
bash scripts/train.sh --platform "$platform" --dry-run |
  jq -er '.reference_environment.packages | to_entries[] | "\(.key)==\(.value)"' > "runs/requirements-$platform.txt"
```

将生成的文件复制到目标构建环境，执行 `python -m pip install -r requirements-c550.txt`。其他型号替换 `platform` 和文件名。保留厂商镜像的 PyTorch、设备插件和编译器。安装后按[复现指南](reproduction.md#2-核对运行环境)分别检查训推环境。

## 平台软件版本

| 平台 | 架构 | Python | 运行库 | PyTorch 发行包 | Triton 模块 | FlagTree 发行包 |
| --- | --- | --- | --- | --- | --- | --- |
| C550 | x86_64 | 3.12.11 | MACA 3.8.1 | 2.10.0+metax3.8.1.0 | 3.6.0 | 厂商 Triton |
| BW1101 | x86_64 | 3.10.12 | DTK 26.04 | 2.10.0+das.opt1.dtk2604.2606151054.g98b1a8 | 3.6.0 | 0.6.0+hcu.git46341ffa |
| 810E | x86_64 | 3.12.3 | PPU | 2.10.0 | 3.5.0 | 厂商 Triton |
| S5000 | x86_64 | 3.10.12 | MUSA 4.3.5 | 2.9.0 | 3.6.0 | 0.6.0+mthreads3.6 |
| 910C | aarch64 | 3.11.15 | CANN 9.0.0 | 2.10.0 | 3.5.1 | 0.6.0+ascend3.5.317f15a |

H100 参考环境使用 PyTorch `2.10.0a0+b558c986e8.nv25.11` 和 CUDA 13.0。使用 Native，无需准备 FlagGems。重建 H100 训练时需在可写的 Linux 源码目录中安装 NumPy、setuptools、Python 头文件及 C 编译器，然后运行 `python tools/build_h100_pool.py build_ext --inplace`。

## 海光 XF32 校验

如需检查镜像内的两份编译器补丁，可在已分配海光设备的容器中执行。

```bash
set -eo pipefail
XF=/usr/local/lib/python3.10/dist-packages/triton/backends/hcu
jq -r '.models.BW1101.reference_environment.sha256 | to_entries[] | "\(.value)  \(.key)"' configs/platforms.json |
  (cd "$XF" && sha256sum -c -)
python3 - <<'PY'
from triton.compiler.compiler import make_backend
from triton.runtime import driver
target = driver.active.get_current_target()
assert "tf32" in make_backend(target).parse_options({}).allowed_dot_input_precisions
PY
```
