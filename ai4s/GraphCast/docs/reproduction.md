# GraphCast 数据准备与验收

五个国产平台先在宿主机[选择并核对镜像](environments.md#选择镜像)。H100 使用 [Native 环境](environments.md#平台软件版本)。模型仓库在镜像外，示例在可写的 `ai4s/GraphCast` 目录执行，输出写入 `runs/` 和 `reports/`。已有计时和覆盖率记录时，可直接[复核三项指标](#4-复核三项指标)。

## 1. 按清单准备文件

六个平台使用相同的目录结构。请向项目数据管理员申请目标节点上 `GraphCast-data/` 的只读访问权限，或获取[两份离线包](#从离线包解压)。数据与模型源码分开存放。

```text
GraphCast-data/
├── data/
│   ├── corpora/          # 训练索引
│   ├── official_era5/    # 训练分片
│   ├── inference/        # 推理输入、目标模板和预报强迫场
│   ├── stats/            # 归一化统计量
│   └── weights.pt        # 训练和推理共用的初始权重
└── reference/h100/
    ├── training/         # 训练 v2 的逐步 loss 和两轮性能记录
    └── inference/        # 三轮 40 步推理报告和末帧
```

训练使用 2017 年 1 月 1 至 7 日的 ERA5 分片。推理使用 2021 年 1 月 1 日 00、06 时两个输入时次。两者共用 `weights.pt`，原始 GraphCast 权重采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可，详见[权重配置](../configs/workloads/inference/google_graphcast_operational_25km.yaml)。仅重建 H100 推理基准时需要[双参考校准](../tools/inference_reference/README.md)。

### 直接使用已解压目录

在宿主机将示例路径替换为包含 `data/` 和 `reference/` 的目录，跳过解压步骤，直接[准备配置与算子源码](#准备配置与算子源码)。

```bash
export GC_ROOT=/path/to/GraphCast-data
```

### 从离线包解压

将下表两份归档放入宿主机的 `$HOME/graphcast-archives/`。归档名中的 `2104a5c` 标识本批数据对应的模型版本。

| 归档 | 解压目录 | 文件清单与解压后大小 |
| --- | --- | --- |
| `graphcast-inputs-2104a5c.tar.gz` | `data/` | [9 个文件](../configs/assets/inputs.json)，7.40 GiB |
| `graphcast-h100-2104a5c.tar.gz` | `reference/h100/` | [16 个文件](../configs/assets/h100.json)，约 988 MiB |

在宿主机的 `ai4s/GraphCast` 下按[仓库清单](../configs/assets/SHA256SUMS)校验归档，再解压到新目录。解压需要约 8.37 GiB 可用空间。

```bash
set -euo pipefail
archives="$HOME/graphcast-archives"
checks="$PWD/configs/assets/SHA256SUMS"
(cd "$archives" && sha256sum -c "$checks")
GC_ROOT=$(mktemp -d "$HOME/GraphCast-data.XXXXXX")
tar -xzf "$archives/graphcast-inputs-2104a5c.tar.gz" -C "$GC_ROOT"
tar -xzf "$archives/graphcast-h100-2104a5c.tar.gz" -C "$GC_ROOT"
echo "$GC_ROOT"
```

### 准备配置与算子源码

在宿主机的模型目录复制两份配置。

```bash
cp -n configs/machine.example.json machine.json
cp -n configs/workloads/inference/retest-case.example.json rollout.json
```

将 `machine.json` 的 `platform` 改为目标型号。五个国产平台在宿主机执行以下命令，导出训练、推理共用的固定版 FlagGems。将 `$HOME/graphcast-ops` 只读挂载到容器内的 `/runtime/FlagGems`，保留 `machine.json` 的 `flaggems_source_root` 默认值。另见[离线导出](../configs/operators/README.md#获取与加载)。H100 使用 Native，跳过此步。

```bash
bash scripts/prepare.sh train --settings machine.json --flaggems-source-root "$HOME/graphcast-ops"
```

### 只读挂载与校验

两种数据准备方式共用以下挂载参数。启动容器时，在设置 `GC_ROOT` 的终端将这两项加到 `docker run` 的镜像名之前，或在平台任务中配置对应的只读挂载。

```bash
-v "$GC_ROOT/data:/data:ro" \
-v "$GC_ROOT/reference/h100:/reference/h100:ro"
```

保留训练索引与分片的相对路径。使用随包参考结果时，无需重跑 H100。

在容器内核对两份清单中每个文件的大小和 SHA-256。默认挂载下应返回 `status=verified` 和 `count=25`。若使用其他挂载点，同步修改两份配置中的路径和下方的 `--reference`。

```bash
python3 tools/validate.py inputs --settings machine.json --reference /reference/h100
```

## 2. 核对运行环境

保留镜像的 `PYTHONPATH`。仅 910C 需在容器内先执行以下两行，并在每条训练命令前加 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，推理命令前加 `TORCH_DEVICE_BACKEND_AUTOLOAD=1`。环境核对和覆盖率采集也按对应任务设置。

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export PATH="/usr/local/python3.11.15/bin:$PATH"
```

在各任务的实际环境中执行。

```bash
python3 tools/validate.py env --settings machine.json --task train
python3 tools/validate.py env --settings machine.json --task infer
```

`env` 检查 Python、发行包、模块导入版本和 FlagGems 来源。五个国产平台应返回 `passed: true`、`source_verification: verified`，确认 `flaggems` 来自外置目录。H100 仅报告 PyTorch 导入信息。`image` 显示配置的标签，实际镜像 ID 在宿主机核对。加 `--dry-run` 只预览配置。

## 3. 生成正式结果

### 计时（六个平台）

以下命令在 `machine.json` 选定的平台上运行一次 38 步训练和三轮 40 步推理。使用随包 H100 参考结果时，只在待验收的国产平台上运行。若在 H100 上运行训练，先按[环境说明](environments.md#平台软件版本)编译训练扩展。

```bash
set -e
bash scripts/train.sh --settings machine.json --output-dir runs/train
for i in 1 2 3; do
  bash scripts/infer.sh --settings machine.json --output-dir "runs/infer/r$i"
done
```

**H100 Native 到此结束。** H100 无需采集 FlagGems 覆盖率或执行第 4 节的候选验收。重建 H100 推理参考时另按[校准流程](../tools/inference_reference/README.md)生成基准。

### 独立覆盖率采集（五个国产平台）

S5000 仅在下面两条命令前加 `LD_PRELOAD=/mupti/libmupti.so.1.0`。910C 的训练采集会将 Native 对照的外层重算输入暂存到 CPU，降低长预报窗口的显存占用。FlagGems 采集和正式计时均不启用此设置。

```bash
bash scripts/train.sh --settings machine.json --mode coverage --output-dir runs/train-coverage
bash scripts/infer.sh --settings machine.json --mode coverage --output-dir runs/infer-coverage
```

覆盖采集默认在相邻目录查找匹配的 Native 轨迹，未命中时重新采集。用 `--fresh-native` 强制重采，或用 `--reuse-native DIR` 指定已有采集目录。复用后保留原目录。

## 4. 复核三项指标

仅适用于 C550、BW1101、810E、S5000 和 910C。两条命令均以 `/reference/h100` 中的冻结结果为基准。

```bash
python3 tools/validate.py train --run runs/train --reference /reference/h100 \
  --coverage runs/train-coverage --output reports/train
python3 tools/validate.py infer --run runs/infer --reference /reference/h100 \
  --coverage runs/infer-coverage --output reports/infer
```

| 任务 | `--run` 目录内容 | `--coverage` 目录内容 |
| --- | --- | --- |
| 训练 | `metrics/`、`summary.json` | `capture.json` 和采集轨迹 |
| 推理 | 同版本的 `r1/`、`r2/`、`r3/` | `native/trace`、`flaggems/trace` |

计时与采集的输入、精度、执行策略和算子选择须一致。训练启动记录 `operator_identity`、推理报告 `runtime.operator_release` 中的提交和源码包 SHA-256 须匹配[版本锁](../configs/operators/sources.json)。保留原始轨迹供摘要校验。

910C 采集需确保 `msprof` 在 `PATH` 中。保留 `flaggems/trace/msprof.db` 及 `capture.json` 中的 SHA-256，供离线关联 `MIX_AIC` 设备任务与 JIT 源码。无法确认的项目保留待核对状态。人工核对时 `--rules` 必须绑定对应轨迹。

| 指标 | 训练 | 推理 |
| --- | --- | --- |
| 相对 H100 的 MFU ≥ 80% | 原模型计算量除以 38 步端到端总耗时和设备峰值，含首步及预热。对照 v2 两轮平均 11.2142% | 取三轮 40 步端到端耗时中位数计算 MFU，对照冻结的 H100 三轮结果 |
| 精度误差 | 对齐 H100 v2 首轮每一步 loss，38 个绝对相对误差等权平均 ≤ 5% | 三轮末帧与 H100 三轮末帧交叉比较，九组的整体误差和 Z500 误差均须 < 5% |
| 实际算子覆盖率 > 80% | R1 至 R12 逐个达标，报告最低窗口 | 独立采集的完整 40 步窗口达标 |

覆盖率以 Native 设备算子类型为分母，核实的 FlagGems 命中或等量替代为分子，混合路由计一次，完整接管率单列。仅采 R1、R5、R12 属于试采。

每次使用新的 `--output`。`summary.json` 给出汇总，`accuracy/summary.json` 保存逐步或逐组误差，`audit/coverage/` 保存设备核对结果。省略 `--coverage` 时只核对性能与精度，`metrics_passed` 给出这部分结论，`coverage.acceptance_status` 为 `unverified`，总结果 `passed` 为 `null`。有完整证据且三项达标时 `passed` 才为 `true`。

退出码 `0` 表示所请求的检查通过或预览成功，`1` 表示未达标或覆盖窗口不全，`2` 表示输入、依赖或证据无效。`--dry-run` 只预览，不写验收报告。
