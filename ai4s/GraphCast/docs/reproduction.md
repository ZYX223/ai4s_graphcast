# GraphCast 数据准备与验收

先在宿主机[选择并核对镜像](environments.md#选择镜像)。模型仓库在镜像外，示例在可写的 `ai4s/GraphCast` 目录执行，输出写入 `runs/` 和 `reports/`。已有计时和覆盖率记录时，可直接[复核三项指标](#4-复核三项指标)。

## 1. 按清单准备文件

将 `git rev-parse HEAD` 的结果和下表两份清单交给项目数据交付方，申请同一版 GraphCast Operational 0.25° 输入包和 H100 参考包的只读访问权限。仓库未提供这两份固定数据包的公开下载地址。清单按相对路径记录字节数和 SHA-256。

| 清单 | 建议挂载点 | 内容 |
| --- | --- | --- |
| [inputs.json](../configs/assets/inputs.json) | `/data` | 9 个文件，约 7.40 GiB。训练与推理共用权重和三份归一化统计量 |
| [h100.json](../configs/assets/h100.json) | `/reference/h100` | 16 条路径，约 988 MiB。训练 v2 精度与性能记录、三轮推理报告及末帧 |

输入包括 2017 年 1 月 1 至 7 日的 ERA5 训练分片和 2021 年 1 月 1 日 00、06 时的推理输入。保留训练索引与分片的相对路径，使用清单中的 PyTorch 权重 `weights.pt`。仅重建 H100 推理基准时需要[双参考校准](../tools/inference_reference/README.md)。

可直接按表中路径只读挂载。需要本地副本时，先将 `GRAPHCAST_DATA_SOURCE` 和 `GRAPHCAST_H100_SOURCE` 分别指向含 `corpora/` 和 `training/` 的共享目录，再按清单复制。

```bash
set -euo pipefail
: "${GRAPHCAST_DATA_SOURCE:?}" "${GRAPHCAST_H100_SOURCE:?}"
dest=$(mktemp -d "$HOME/graphcast-assets.XXXXXX")
echo "$dest"
mkdir "$dest/data" "$dest/h100"
jq -r 'keys[]' configs/assets/inputs.json | rsync -aL --files-from=- "$GRAPHCAST_DATA_SOURCE/" "$dest/data/"
jq -r 'keys[]' configs/assets/h100.json | rsync -aL --files-from=- "$GRAPHCAST_H100_SOURCE/" "$dest/h100/"
```

若使用本地副本，将 `$dest/data` 和 `$dest/h100` 按表中路径挂载。在模型目录复制两份配置。

```bash
cp -n configs/machine.example.json machine.json
cp -n configs/workloads/inference/retest-case.example.json rollout.json
```

将 `machine.json` 的 `platform` 改为目标型号。五个国产平台在宿主机执行以下命令，导出训练、推理共用的固定版 FlagGems。将 `$HOME/graphcast-ops` 只读挂载到容器内的 `/runtime/FlagGems`，保留 `machine.json` 的 `flaggems_source_root` 默认值。另见[离线导出](../configs/operators/README.md#获取与加载)。H100 使用 Native，跳过此步。

```bash
bash scripts/prepare.sh train --settings machine.json --flaggems-source-root "$HOME/graphcast-ops"
```

在容器内核对文件。若使用其他挂载点，同步修改两份配置中的路径。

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

计时与采集分开运行。S5000 仅在下面两条 `--mode coverage` 命令前加 `LD_PRELOAD=/mupti/libmupti.so.1.0`，使用镜像内置的 MUPTI。计时进程不加载它。

```bash
set -e
bash scripts/train.sh --settings machine.json --output-dir runs/train
for i in 1 2 3; do
  bash scripts/infer.sh --settings machine.json --output-dir "runs/infer/r$i"
done
bash scripts/train.sh --settings machine.json --mode coverage --output-dir runs/train-coverage
bash scripts/infer.sh --settings machine.json --mode coverage --output-dir runs/infer-coverage
```

覆盖采集默认在相邻目录查找匹配的 Native 轨迹，未命中时重新采集。用 `--fresh-native` 强制重采，或用 `--reuse-native DIR` 指定已有采集目录。复用后保留原目录。

## 4. 复核三项指标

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
