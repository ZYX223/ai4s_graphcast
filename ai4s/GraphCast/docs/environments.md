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
| `image_source`、`image`、`tested_image_id` | 区分仓库地址与本地标签。用实跑镜像 ID 核对导入结果 |
| `architecture`、`driver`、`runtime`、`python` | 对照架构、当时的宿主驱动、用户态运行库和 Python。驱动值仅供复现参考 |
| `versions`、`imported_versions`、`packages` | 对照厂商包和通用依赖。FlagTree 提供 Triton 时，`triton` 指模块版本。`imported_versions` 只列与发行包不同的导入版本 |
| `mounts`、`sha256` | 键为依赖名或宿主机绝对路径，值为容器内的只读挂载目标。按同名摘要校验海光补丁 |
| `pythonpath`、`env` | 按数组顺序将目录加到已有 `PYTHONPATH` 前面。将 `env` 传给对应的容器任务，保留调度器的设备分配 |

## 2. 取得镜像

在有仓库权限的宿主机读取该平台的预览。四个平台使用固定的仓库清单摘要。910C 目前仅有本地标签和镜像 ID，走离线导入。

```bash
image=$(jq -er .image train-env.json)
id=$(jq -er .tested_image_id train-env.json)
if [ "$(jq -er .image_source train-env.json)" = registry ]; then
  docker pull "$image" && docker image inspect "$image" --format '{{.Id}}'
fi
```

**C550**　发布清单 `1a10a6cc5674` 使用 Docker gzip 压缩层，实跑清单 `5f618159fbec` 使用 OCI 未压缩层。两份清单引用相同的配置对象 `3b88af756b79`，七个解压层的 DiffID 逐一相同。部署时使用登记的发布摘要，记录目标节点的实际 ID。仓库不可用时可按下方方法导出实跑镜像。

**910C**　实跑镜像 `bc62ea649867` 在 [Ascend CANN](https://quay.io/repository/ascend/cann) 的 `9.0.0-a3-ubuntu22.04-py3.11` ARM64 镜像上增加了含 PyTorch 2.10 和 torch_npu 2.10 的一层。完整镜像目前只确认了本地标签，精确复现需导出完整镜像。

**离线导入**

在来源节点按 ID 导出，将归档、校验文件和对应的 `train-env.json` 一同传输。在相同架构的目标节点导入。平台只接受仓库地址时，需由有权限的管理员导入后提供仓库摘要。

```bash
# 来源节点
id=$(jq -er .tested_image_id train-env.json)
docker image save -o graphcast-image.tar "$id" &&
  sha256sum graphcast-image.tar > graphcast-image.tar.sha256

# 目标节点，导入后可直接按 ID 启动
id=$(jq -er .tested_image_id train-env.json)
sha256sum -c graphcast-image.tar.sha256 &&
  docker image load -i graphcast-image.tar &&
  test "$(docker image inspect "$id" --format '{{.Id}}')" = "$id"
```

## 3. 挂载和安装依赖

按调度器的分配使用一张卡或一个 910C 单芯，容器共享内存参考值为 8 GiB。模型输入和算子源码可只读挂载，输出和编译缓存目录需可写。

| 平台 | 设备和环境设置 |
| --- | --- |
| C550 | 分配同一张卡的 DRI card、render 与 mxcd。训推、Native 对照及采集共用镜像内的 PyTorch 2.10、Triton 3.6 和 MACA 3.8.1，项目依赖只读挂载到 `/inputs`。保留镜像自带的 Python 和 MACA 路径 |
| BW1101 | 透传 kfd、mkfd 和已分配的 DRI 设备。训推共用 hyhal 及[两份 XF32 编译补丁](../configs/operators/README.md#海光-xf32)，容器内仅暴露逻辑卡 0 |
| 810E | 裸机分配后启动容器，透传 `/dev/alixpu_ctl`、`/dev/alixpu` 与分配的 `/dev/alixpu_ppuN`。单卡映射后设 `CUDA_VISIBLE_DEVICES=0` |
| S5000 | 用 mthreads 运行时和 `MTHREADS_VISIBLE_DEVICES` 选卡。让外置 FlagTree 优先于镜像内的 Triton。采集按相应预览挂载 MUPTI 并设置 `LD_PRELOAD`，正式计时不预加载 |
| 910C | 用 ascend 运行时透传单芯和驱动，容器内设 `ASCEND_RT_VISIBLE_DEVICES=0`。先用 `source` 加载 `setup_script`，再将 `path_prepend` 和 `pythonpath` 分别放到 PATH、PYTHONPATH 首位。`TORCH_DEVICE_BACKEND_AUTOLOAD` 按任务设置，训练为 0，推理为 1 |

810E 推理在多卡环境下自动选卡时，需要读取宿主 PID 表和 `ppu-smi`，并共享 `/run/lock` 或 `GRAPHCAST_810E_LOCK_DIR` 指定的锁目录。单卡任务沿用已分配的设备。

优先复用同架构、同 Python 版本的项目依赖目录。向环境提供方取得预览中对应的目录及补充文件。外置的 FlagTree、海光两份编译补丁和设备运行库随平台环境交付，模型和 FlagGems 的 Git 仓库不包含它们。用下面的方法打包和校验。仅复制该平台的依赖子目录，保留相对路径，避免带入数据和模型权重。

```bash
# 来源节点，以 S5000 为例，deps 指向该平台两个依赖目录的父目录
tar -C "$deps" -cf graphcast-deps.tar flagtree-0.6.0 graphcast-deps
sha256sum graphcast-deps.tar > graphcast-deps.tar.sha256

# 传输上述两个文件，目标节点选用新目录，解压后只读挂到 /deps
sha256sum -c graphcast-deps.tar.sha256 &&
  mkdir "$dest" && tar -xf graphcast-deps.tar -C "$dest"
```

`packages` 记录能查到发行包元数据的项目依赖。C550 的 SQLAlchemy 由 `private-deps` 提供。需要重建通用 Python 依赖时，在独立目录内按[通用依赖清单](../requirements.txt)安装，按预览核对实际版本，保留厂商 PyTorch 和编译器。`requirements.txt` 定义通用依赖的兼容范围，复现实测环境时以平台记录的具体版本为准。

在完成设备映射的容器内用 [validate.py](reproduction.md#2-核对运行环境) 核对实际加载的运行库和外置算子。

H100 参考环境使用 PyTorch `2.10.0a0+b558c986e8.nv25.11` 和 CUDA 13.0。使用 Native，无需准备 FlagGems。重建 H100 训练时需在可写的 Linux 源码目录中安装 NumPy、setuptools、Python 头文件及 C 编译器，然后运行 `python tools/build_h100_pool.py build_ext --inplace`。

## 4. 开发阶段外置 FlagGems

五个平台的开发镜像保留厂商运行库、编译器、项目 Python 依赖和平台补丁。将模型目录连同 `configs/operators/sources.json` 挂到 `/model`，将锁定的 FlagGems 导出目录挂到 `/runtime/FlagGems`，两者只读。训练、推理和覆盖率采集共用这份源码。已有镜像使用第 3 节的依赖挂载，已打入镜像的依赖无需重复挂载。

**宿主机准备**　在固定模型提交的 `ai4s/GraphCast` 下执行。按机器填写 `machine.json` 和 `rollout.json`，`flaggems_source_root` 保持为容器内路径 `/runtime/FlagGems`。以下 Bash 示例从本地 Fork 离线导出，`FLAGGEMS_REPO` 指向包含固定提交的 Git 仓库。已有目录时直接校验，首次在线准备也可省略离线参数。

```bash
set -euo pipefail
platform=c550
rev=$(jq -er '.flaggems | [ .[] ] | unique | select(length == 1) | .[0]' configs/operators/sources.json)
ops="${XDG_CACHE_HOME:-$HOME/.cache}/flagos/FlagGems-$rev"
export_args=()
if [[ ! -d "$ops" ]]; then
  export_args=(--reproduction-repo "$FLAGGEMS_REPO")
fi
bash scripts/prepare.sh train --platform "$platform" --offline "${export_args[@]}" --flaggems-source-root "$ops"
mkdir -p outputs
source_mounts=(--mount "type=bind,src=$PWD,dst=/model,readonly"
               --mount "type=bind,src=$ops,dst=/runtime/FlagGems,readonly")
```

将 `"${source_mounts[@]}"` 加到容器参数，另给 `/model/outputs` 和作业输出目录提供可写空间。在平台任务中填写相同的映射。如果宿主机与计算节点不共享目录，先把两份快照放到节点可见的存储。固定模型提交请使用独立的干净目录，避免运行期间改动共享文件。

**容器内核对**　在 `/model` 下执行。下面的例子假设配置文件只读挂在 `/config`。若预览返回 `pending`，先核对挂载。验收时应看到两侧均为 `verified`，且路径、提交和包摘要一致。

```bash
bash scripts/train.sh --settings /config/machine.json --dry-run > /out/train-plan.json
bash scripts/infer.sh --settings /config/machine.json --dry-run > /out/infer-plan.json
jq -es 'length == 2 and all(.[]; .operator_release.source_verification == "verified") and
  ([.[].operator_release | [.source_root, .public_sources.commit, .public_sources.package_sha256]] | unique | length == 1)' /out/train-plan.json /out/infer-plan.json
```

**更新和回退**　算子优化先固定 Fork 提交，在模型仓库同步更新[源码锁](../configs/operators/sources.json)中的训推提交、来源映射和包摘要。用新的模型快照和新导出目录启动下一批任务，保留旧目录供回退。`--flaggems-source-root` 可以切换目录，仍会检查源码内容。仅源码变化时可以沿用环境镜像。依赖编译器、运行库或镜像内补丁的改动，需要重新核对相应平台镜像。正式交付可把验收通过的两份快照固化进镜像，沿用相同路径和启动命令。

预览只验证配置与源码一致性。实际性能、精度和设备覆盖率仍需按[训练说明](../scripts/training/README.md)和[复现指南](reproduction.md)采集。
