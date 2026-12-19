# GraphCast 五平台训推环境

每个型号的训练、推理和覆盖率采集共用一个基础镜像。[平台注册表](../configs/platforms.json) 的 `models.<型号>.reference_environment` 记录各平台的复现环境。维护版本和挂载时只改这里。启动器按型号、任务和采集模式合并配置，这些字段供创建任务时使用。启动器不负责拉取镜像、挂载目录或安装软件。

## 1. 查看部署配置

在 `ai4s/GraphCast` 运行以下预览，无需设备和真实输入。示例使用 Bash 和 `jq` 提取 JSON，也可直接查看 `--dry-run` 的 `reference_environment`。`platform` 可选 `c550`、`bw1101`、`810e`、`s5000`、`910c`。

```bash
set -o pipefail
platform=c550
case_file=configs/workloads/inference/retest-case.example.json
bash scripts/train.sh --platform "$platform" --dry-run | jq -e '.reference_environment' > train-env.json
bash scripts/infer.sh --platform "$platform" --case "$case_file" --dry-run | jq -e '.reference_environment' > infer-env.json
bash scripts/infer.sh --platform "$platform" --case "$case_file" --mode coverage --dry-run | jq -e '.reference_environment' > infer-coverage-env.json
jq '{image, runtime, versions, mounts, pythonpath, env}' train-env.json infer-env.json
```

训练采集时在训练命令的 `--dry-run` 前加 `--mode coverage`，将输出另存为 `train-coverage-env.json`。预览文件可在宿主机生成并交给部署人员。

| 预览字段 | 使用方法 |
| --- | --- |
| `image_source`、`image`、`tested_image_id` | 在线按仓库摘要拉取，离线按实跑节点的本地 ID 定位导出源 |
| `architecture`、`driver`、`runtime`、`python` | 对照架构、当时的宿主驱动、用户态运行库和 Python。驱动值仅供复现参考 |
| `versions`、`imported_versions`、`packages` | 对照厂商包和通用依赖。FlagTree 提供 Triton 时，`triton` 指模块版本。`imported_versions` 只列与发行包不同的导入版本 |
| `mounts`、`sha256` | 键为依赖名或宿主机绝对路径，值为容器内的只读挂载目标。按同名摘要校验海光补丁 |
| `pythonpath`、`env` | 按数组顺序将目录加到已有 `PYTHONPATH` 前面。将 `env` 传给对应的容器任务，保留调度器的设备分配 |

## 2. 取得镜像

在有仓库权限的宿主机读取该平台的预览。四个平台使用固定的仓库清单摘要。910C 目前仅有本地标签和镜像 ID，走离线导入。

```bash
image=$(jq -er .image train-env.json)
if [ "$(jq -er .image_source train-env.json)" = registry ]; then
  docker pull "$image" && docker image inspect "$image" --format '{{.Id}} {{json .RepoDigests}}'
fi
```

**C550**　发布镜像与实跑镜像的配置和七个解压层一致，封装格式不同。按 `image` 指定的发布摘要拉取并记录本机 ID，不能要求它等于实跑节点的 `tested_image_id`。异机拉取权限尚未验证，仓库不可用时可离线导入。

**910C**　按 `tested_image_id` 向平台管理员取得包含 PyTorch、torch_npu 和 CANN 的完整 ARM64 镜像，使用下方命令离线导入。`image` 是本地标签，不能用 CANN 基础镜像代替。

**离线导入**

在来源节点按 ID 导出，将归档、校验文件和对应的 `train-env.json` 一同传输。在相同架构的目标节点核对归档摘要，导入后记录本机 ID。平台只接受仓库地址时，需由有权限的管理员导入后提供仓库摘要。

```bash
# 来源节点
id=$(jq -er .tested_image_id train-env.json)
docker image save -o graphcast-image.tar "$id" &&
  sha256sum graphcast-image.tar > graphcast-image.tar.sha256

# 目标节点，使用 docker load 返回的本机 ID 或标签启动
sha256sum -c graphcast-image.tar.sha256 &&
  docker image load -i graphcast-image.tar
```

## 3. 挂载和安装依赖

按调度器的分配使用一张卡或一个 910C 单芯，容器共享内存参考值为 8 GiB。模型输入和算子源码可只读挂载，输出和编译缓存目录需可写。

| 平台 | 设备和环境设置 |
| --- | --- |
| C550 | 分配同一张卡的 DRI card、render 与 mxcd。训推共用镜像内的 PyTorch 2.10、Triton 3.6 和 MACA 3.8.1。挂到 `/inputs` 的依赖包须包含 `training-profile-20261101/private-deps` 和 `deps`，前者提供 SQLAlchemy |
| BW1101 | 透传 kfd、mkfd 和已分配的 DRI 设备。项目依赖挂到 `/deps`，宿主机 hyhal 挂到 `/opt/hyhal`。按 `mounts` 挂载[两份 XF32 编译补丁](../configs/operators/README.md#海光-xf32)，按 `sha256` 校验，容器内仅暴露逻辑卡 0 |
| 810E | 裸机分配后启动容器，透传 `/dev/alixpu_ctl`、`/dev/alixpu` 与分配的 `/dev/alixpu_ppuN`。项目依赖挂到 `/deps`。单卡映射后设 `CUDA_VISIBLE_DEVICES=0` |
| S5000 | 用 mthreads 运行时和 `MTHREADS_VISIBLE_DEVICES` 选卡。`/deps` 下保留 `flagtree-0.6.0` 和 `graphcast-deps`，外置 FlagTree 优先于镜像内的 Triton。采集时额外挂载 `/mupti`，按预览设置 `LD_PRELOAD`，正式计时不预加载 |
| 910C | 用 ascend 运行时透传单芯和驱动，容器内设 `ASCEND_RT_VISIBLE_DEVICES=0`。分别挂载 `/training-deps/{matrix,flagtree,graphcast}`。先用 `source` 加载 `setup_script`，再将 `path_prepend` 和 `pythonpath` 放到 PATH、PYTHONPATH 首位。`TORCH_DEVICE_BACKEND_AUTOLOAD` 训练为 0，推理为 1 |

810E 推理在多卡环境下自动选卡时，需要读取宿主 PID 表和 `ppu-smi`，并共享 `/run/lock` 或 `GRAPHCAST_810E_LOCK_DIR` 指定的锁目录。单卡任务沿用已分配的设备。

向平台管理员提供型号、`tested_image_id` 和第 1 节的环境预览，索取对应架构和 Python 版本的依赖包及 SHA-256。宿主驱动由节点提供。外置 FlagTree、海光补丁和 MUPTI 随平台环境交付，模型和 FlagGems 仓库均不含这些文件。已有实跑节点时，可按下例仅打包依赖目录，保留相对路径。

```bash
# 来源节点，以 S5000 为例，deps 指向该平台两个依赖目录的父目录
tar -C "$deps" -cf graphcast-deps.tar flagtree-0.6.0 graphcast-deps
sha256sum graphcast-deps.tar > graphcast-deps.tar.sha256

# 传输上述两个文件，目标节点选用新目录，解压后只读挂到 /deps
sha256sum -c graphcast-deps.tar.sha256 &&
  mkdir "$dest" && tar -xf graphcast-deps.tar -C "$dest"
```

需要重建通用 Python 依赖时，在目标镜像内使用对应任务的预览和同架构离线 wheel 目录 `WHEELS`。`packages` 固定实跑时可查到的发行包版本，其余包沿用[通用依赖清单](../requirements.txt)的范围。以下示例生成独立目录，保留厂商 PyTorch 和编译器。此步骤只替代通用依赖目录，平台补丁、编译器和设备库仍按上表准备。

```bash
set -euo pipefail
: "${WHEELS:?}"
deps=$(mktemp -d)
jq -er '.packages | to_entries[] | "\(.key)==\(.value)"' train-env.json > "$deps/versions.txt"
python -m pip install --no-index --find-links "$WHEELS" --target "$deps/python" \
  -r requirements.txt -r "$deps/versions.txt"
echo "$deps/python"
```

在完成设备映射的容器内用 [validate.py](reproduction.md#2-核对运行环境) 核对实际加载的运行库和外置算子。

H100 参考环境使用 PyTorch `2.10.0a0+b558c986e8.nv25.11` 和 CUDA 13.0。使用 Native，无需准备 FlagGems。重建 H100 训练时需在可写的 Linux 源码目录中安装 NumPy、setuptools、Python 头文件及 C 编译器，然后运行 `python tools/build_h100_pool.py build_ext --inplace`。

## 4. 只读挂载 FlagGems

将模型目录挂到 `/model`，锁定的 FlagGems 导出目录挂到 `/runtime/FlagGems`，两者只读。训练、推理和覆盖率采集共用这份源码。把 `machine.json` 和 `rollout.json` 放在同一个配置目录，挂到 `/config`。为 `/out` 分配独立的可写目录，输入和参考包按[数据清单](reproduction.md#1-按清单准备文件)挂载。

**宿主机准备**　在 `ai4s/GraphCast` 下执行。`machine.json` 的 `flaggems_source_root` 使用容器内路径 `/runtime/FlagGems`。默认在线准备。离线时，设置 `FLAGGEMS_REPO` 指向已有固定提交的本地 Fork。

```bash
set -euo pipefail
platform=c550
rev=$(jq -er '.flaggems | [ .[] ] | unique | select(length == 1) | .[0]' configs/operators/sources.json)
ops="${XDG_CACHE_HOME:-$HOME/.cache}/flagos/FlagGems-$rev"
export_args=()
if [[ ! -d "$ops" && -n "${FLAGGEMS_REPO:-}" ]]; then
  export_args=(--offline --reproduction-repo "$FLAGGEMS_REPO")
fi
bash scripts/prepare.sh train --platform "$platform" "${export_args[@]}" --flaggems-source-root "$ops"
source_mounts=(--mount "type=bind,src=$PWD,dst=/model,readonly"
               --mount "type=bind,src=$ops,dst=/runtime/FlagGems,readonly")
```

将 `"${source_mounts[@]}"` 加到容器参数，作业输出用 `--output-dir` 指定到 `/out` 下。在平台任务中填写相同的映射。如果宿主机与计算节点不共享目录，先把两份快照放到节点可见的存储。固定模型提交请使用独立的干净目录，避免运行期间改动共享文件。

**容器内核对**　在 `/model` 下执行。下面的例子假设配置文件只读挂在 `/config`。若预览返回 `pending`，先核对挂载。验收时应看到两侧均为 `verified`，且路径、提交和包摘要一致。

```bash
bash scripts/train.sh --settings /config/machine.json --output-dir /out/train --dry-run > /out/train-plan.json
bash scripts/infer.sh --settings /config/machine.json --output-dir /out/infer/r1 --dry-run > /out/infer-plan.json
jq -es 'length == 2 and all(.[]; .operator_release.source_verification == "verified") and
  ([.[].operator_release | [.source_root, .public_sources.commit, .public_sources.package_sha256]] | unique | length == 1)' /out/train-plan.json /out/infer-plan.json
```

**更新和回退**　算子优化先固定 Fork 提交，在模型仓库同步更新[源码锁](../configs/operators/sources.json)中的训推提交、来源映射和包摘要。用新的模型快照和新导出目录启动下一批任务，保留旧目录供回退。`--flaggems-source-root` 可以切换目录，仍会检查源码内容。仅源码变化时可以沿用环境镜像。依赖编译器、运行库或镜像内补丁的改动，需要重新核对相应平台镜像。

预览只验证配置与源码一致性。实际性能、精度和设备覆盖率仍需按[训练说明](../scripts/training/README.md)和[复现指南](reproduction.md)采集。
