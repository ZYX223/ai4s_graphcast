# GraphCast 数据准备与离线验收

在 `ai4s/GraphCast` 目录下使用现有的[平台镜像和依赖](environments.md)。五个国产平台共用[固定提交的 FlagGems](../configs/operators/sources.json)，H100 使用 Native。`tools/validate.py` 只做环境和文件检查、复核已有结果，不启动训练或推理。

## 1. 按清单准备文件

将 `git rev-parse HEAD` 的结果和下表两份清单交给项目数据交付方，申请同一版 GraphCast Operational 0.25° 输入包和 H100 参考包的只读访问权限。仓库未提供这两份固定数据包的公开下载地址。清单按相对路径记录字节数和 SHA-256。

| 清单 | 建议挂载点 | 内容 |
| --- | --- | --- |
| [inputs.json](../configs/assets/inputs.json) | `/data` | 9 个文件，约 7.40 GiB。训练与推理共用权重和三份归一化统计量 |
| [h100.json](../configs/assets/h100.json) | `/reference/h100` | 16 条路径，约 988 MiB。训练 v2 精度与性能记录、三轮推理报告及末帧 |

输入包包含 2017 年 1 月 1 至 7 日的 ERA5 训练分片和 2021 年 1 月 1 日 00、06 时的推理输入。必须使用清单中的 PyTorch 权重 `weights.pt`，原始 NPZ 权重不能直接替换。已有共享目录可直接按表中路径挂载。需要本地副本时，在宿主机设置 `GRAPHCAST_DATA_SOURCE` 和 `GRAPHCAST_H100_SOURCE`，分别指向包含 `corpora/` 和 `training/` 的共享目录。以下 Bash 命令仅复制清单中的文件。

```bash
set -euo pipefail
: "${GRAPHCAST_DATA_SOURCE:?}" "${GRAPHCAST_H100_SOURCE:?}"
dest=$(mktemp -d "$HOME/graphcast-assets.XXXXXX")
echo "$dest"
mkdir "$dest/data" "$dest/h100"
jq -r 'keys[]' configs/assets/inputs.json | rsync -aL --files-from=- "$GRAPHCAST_DATA_SOURCE/" "$dest/data/"
jq -r 'keys[]' configs/assets/h100.json | rsync -aL --files-from=- "$GRAPHCAST_H100_SOURCE/" "$dest/h100/"
python tools/validate.py inputs --data "$dest/data" --reference "$dest/h100"
```

核对返回 `verified` 后，分别将 `$dest/data` 和 `$dest/h100` 只读挂载到下列位置。

```text
/data/
  corpora/era5_2017-01-01_07_train.json
  official_era5/era5_2017-01-01_07_graphcast_operational_pretrain.nc
  weights.pt
  stats/{diffs_stddev_by_level,mean_by_level,stddev_by_level}.nc
  inference/{inputs,target_template,rollout_forcings}.nc
/reference/h100/
  training/loss/metrics/segment_00000001.{jsonl,start.json}
  training/performance/{rebuilt-v2,rebuilt-repeat}/{metrics/,summary.json}
  inference/h100-reference.json
  inference/accuracy/summary.json
  inference/{r1,r2,r3}/{prediction.nc,report.json}
```

训练索引用相对路径定位 ERA5 分片，保留索引原文。`training/loss/metrics` 与 `training/performance/rebuilt-v2/metrics` 的两份文件内容相同，可用硬链接。现有 H100 推理参考已校准，直接复核国产平台时只需上述参考包。

```bash
cp -n configs/machine.example.json machine.json
cp -n configs/workloads/inference/retest-case.example.json rollout.json
python tools/validate.py inputs --data /data --reference /reference/h100
```

将 `machine.json` 的 `platform` 改为具体型号。已有目录布局不同的机器可修改两个 JSON 的路径，改用 `python tools/validate.py inputs --settings machine.json --reference /reference/h100` 核对实际路径。此方式需填齐训推配置，权重分开存放时会检查两份。可只传 `--reference` 校验参考包，或省略它只验输入。

## 2. 核对运行环境

五个国产平台在可写目录执行 `bash scripts/prepare.sh train --settings machine.json`，或按[源码准备说明](../configs/operators/README.md#获取与加载)在宿主机导出并挂载 FlagGems。训练和推理共用一份源码。按平台设置环境变量。下列四条命令均为预览。要在目标镜像内核对实际依赖，只去掉前两条 `validate.py env` 命令中的 `--dry-run`。后两条去掉该参数会启动计算。

```bash
python tools/validate.py env --settings machine.json --task train --dry-run
python tools/validate.py env --settings machine.json --task infer --dry-run
bash scripts/train.sh --settings machine.json --output-dir runs/train --dry-run
bash scripts/infer.sh --settings machine.json --output-dir runs/infer/r1 --dry-run
```

`env` 复用启动器的配方和源码检查。实际检查会导入运行库，区分安装包版本与模块版本，并核对 FlagGems 导入路径。H100 未登记厂商包版本，只报告 PyTorch 导入信息。镜像标识、驱动和设备分配仍需在作业平台核对。预览的 `pending` 表示尚未验证源码。

## 3. 生成正式结果

复核已有结果时跳至第 4 节。以下命令用于五个国产平台。计时与覆盖率使用相同的配置和输入，独立启动。模型只读挂载时，将第 3、4 节的 `machine.json` 换成 `/config/machine.json`，`runs/` 和 `reports/` 换成可写的 `/out/runs/` 和 `/out/reports/`。

```bash
set -e
bash scripts/train.sh --settings machine.json --output-dir runs/train
for i in 1 2 3; do
  bash scripts/infer.sh --settings machine.json --output-dir "runs/infer/r$i"
done
bash scripts/train.sh --settings machine.json --mode coverage --output-dir runs/train-coverage
bash scripts/infer.sh --settings machine.json --mode coverage --output-dir runs/infer-coverage
```

覆盖采集默认在相邻目录查找匹配的 Native 轨迹，未命中时重新采集。用 `--fresh-native` 强制重采，或用 `--reuse-native DIR` 指定已有采集目录。复用后保留原目录。短测和恢复见[训练说明](../scripts/training/README.md)。只有更新 H100 推理基准时才需要[双参考校准](../tools/inference_reference/README.md)。

## 4. 复核三项指标

```bash
python tools/validate.py train --run runs/train --reference /reference/h100 \
  --coverage runs/train-coverage --output reports/train
python tools/validate.py infer --run runs/infer --reference /reference/h100 \
  --coverage runs/infer-coverage --output reports/infer
```

训练 `--run` 指向含 `metrics/` 和 `summary.json` 的目录，`--coverage` 指向含 `capture.json` 的采集根目录。合并验收时核对计时和采集的源码、算子注册记录、输入、精度和执行策略，并校验采集时保存的 Native 与 FlagGems 文件摘要。

推理 `--run` 指向包含 `r1/`、`r2/`、`r3/` 的目录，`--coverage` 指向同时含 `native/trace` 和 `flaggems/trace` 的目录。三轮计时的版本记录也须一致。

训推各自核对计时与 FlagGems 采集的算子选择摘要、Fork 提交和源码包 SHA-256。训练记录在启动文件的 `operator_identity`，推理记录在报告的 `runtime.operator_release`。提交和源码包须匹配[仓库版本锁](../configs/operators/sources.json)。旧记录缺少这些证据时，省略 `--coverage` 可单独核对性能和精度。

910C 采集需加载 CANN 环境，确保 `msprof` 在 `PATH` 中。Native 和 FlagGems 分别在各自的 `trace/` 目录导出，模型目录可只读。采集器将当前 FlagGems 进程唯一匹配的数据库保存为 `flaggems/trace/msprof.db`，并在 `capture.json` 记录 SHA-256。离线核对用它关联 `MIX_AIC` 设备任务和带源码证据的 JIT 调用，无法确认时保留待核对状态。人工核对可加 `--rules`，规则须绑定对应轨迹。

| 指标 | 训练 | 推理 |
| --- | --- | --- |
| 相对 H100 的 MFU ≥ 80% | 原模型计算量除以 38 步端到端总耗时和设备峰值，含首步及预热。对照 v2 两轮平均 11.2142% | 取三轮 40 步端到端耗时中位数计算 MFU，对照冻结的 H100 三轮结果 |
| 精度误差 | 对齐 H100 v2 首轮每一步 loss，38 个绝对相对误差等权平均 ≤ 5% | 三轮末帧与 H100 三轮末帧交叉比较，九组的整体误差和 Z500 误差均须 < 5% |
| 实际算子覆盖率 > 80% | R1 至 R12 逐个达标，报告最低窗口 | 独立采集的完整 40 步窗口达标 |

覆盖率以 Native 设备算子类型为分母，核实的 FlagGems 命中或等量替代为分子，混合路由计一次，完整接管率单列。训练只采 R1、R5、R12 不能完成验收。性能计时不使用采集运行。

每次使用新的 `--output`。`summary.json` 给出汇总，`accuracy/summary.json` 保存逐步或逐组误差，`audit/coverage/` 保存设备核对结果。省略 `--coverage` 时只核对性能与精度，`metrics_passed` 给出这部分结论，`coverage.acceptance_status` 为 `unverified`，总结果 `passed` 为 `null`。有完整证据且三项达标时 `passed` 才为 `true`。

退出码 `0` 表示所请求的检查通过或预览成功，`1` 表示未达标或覆盖窗口不全，`2` 表示输入、依赖或证据无效。`--dry-run` 只预览，不写验收报告。
