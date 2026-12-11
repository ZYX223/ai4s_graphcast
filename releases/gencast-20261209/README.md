# GenCast · BW1100 与 H100 · 2026-12-09

固定 0.25°、13 层、batch=1，seed=20260828。当前发布目录用于独立复现。推理沿用 12 月 6 日的 R8／rocBLAS QK 实现，训练沿用 11 月的 smoke6 和 official200。两条推理路径都是显式选择的矩形 QK 实现，整网使用 XLA native。训练 T-B2 的 FlagTree QK 与推理 R8 是不同实现。

## H100 优化版推理

从本 release 进入统一入口，`--platform h100` 选择 GPU45 的 H3 优化版。单卡运行，使用与冻结参考相同的官方权重、ERA5 输入、静态图和 seed 20260828。QK 为 JAX HIGH，AV 为 TF32×3。矩形 Attention、打包 QKV 和 gather 前节点投影均来自该版。

```bash
./scripts/run.sh --platform h100 --workload infer-short3 --plan
./scripts/run.sh --platform h100 --workload infer-full30 --plan
./scripts/run.sh --platform h100 --check
```

`--plan` 在普通 CPU 主机上即可列出三个阶段的命令、容器挂载、H100 参考和结果位置。`--check` 校验源码和冻结材料。正式运行需要已分配的空闲 H100、支持 NVIDIA GPU 的 Docker、[配置](configs/h100.json) 中指定的镜像，以及 GPU45 配套的 CUDA JAX 0.6.0 环境。将 venv 放在交付根目录的 `environments/h100/gencast-jax060-v1/venv060/`，或用 `GENCAST_H100_VENV` 指向它。镜像和 venv 需在目标机单独准备。原 GPU45 实验使用 `/data/zyx/gencast-np102-20261202/materials/gencast-G1-jax060-20261030/venv060`。

```bash
./scripts/run.sh --platform h100 --workload infer-short3 --devices 0 --work "$HOME/gencast-work"
```

执行时先在所选物理卡做 QK 精度检查，再启动 [H3 推理入口](src/gencast/infer/h100/h3/run_rect_av_x3_h3.py)，最后与冻结 H100 输出比较。3 步比 +12、+24、+36h，30 步比 +360h。终端打印 `Results:` 和 `Session log:`。运行目录里的 `run/output/prediction.zarr` 是预测，`run/profiles/` 保存第 2 步或第 2～30 步的 trace，`vs-h100/summary.json` 给出精度。H100 训练的 T-H1 参考继续供 BW1100 official200 比较。

## BW1100 运行

BW1100 的 `--list`、`--plan` 和正式运行均使用 `environments/bw1100/wheel-20261109-v1/conda-env/bin/python`，并读取该环境的 `artifact-metadata.json`。先从服务器配齐材料；仅克隆源码时可预览上面的 H100 推理计划。

在 BW1100 进入发布目录。用与 GraphCast 相同的参数选择平台、工作量、物理卡和个人工作目录。四种工作量均使用单卡。

```bash
cd /recovery/graphcast-delivery/releases/gencast-20261209
./scripts/run.sh --list
./scripts/run.sh --check
WORK="$HOME/gencast-work"
CARD=0   # 示例。实际运行前选择空闲的物理卡
./scripts/run.sh --platform bw1100 --workload infer-short3    --devices "$CARD" --work "$WORK" --qk r8       --plan
./scripts/run.sh --platform bw1100 --workload infer-full30    --devices "$CARD" --work "$WORK" --qk rocblas  --plan
./scripts/run.sh --platform bw1100 --workload train-smoke6    --devices "$CARD" --work "$WORK" --qk rocblas  --plan
./scripts/run.sh --platform bw1100 --workload train-official200 --devices "$CARD" --work "$WORK" --qk flagtree --plan
```

`--plan` 输出 JSON，可核对 QK、步数、卡号、H100 参考、输出位置和底层命令。它不申请设备、不建运行目录。**去掉 `--plan` 即正式执行**，届时必须指定一张卡。`--work` 默认是 `$HOME/gencast-work`，应位于交付包外，由执行人持有且可写。每次运行会生成独立的 run ID。

| 工作量 | 支持的 QK（首项为默认） | 核对内容 |
| --- | --- | --- |
| `infer-short3` | `r8`、`rocblas` | 3 个预报步，对比 H100 的 +12、+24、+36h，第 2 步取 GPU active |
| `infer-full30` | `r8`、`rocblas` | 30 个预报步，对比 +360h，第 2～30 步取 GPU active |
| `train-smoke6` | `rocblas` | 6 次参数更新，检查 loss、梯度和 checkpoint |
| `train-official200` | `flagtree`、`rocblas` | 200 次参数更新，对比 H100 T-H1 的区间 loss 误差（阈值 5%） |

推理支持物理卡 0～7、10、15。训练支持 0～15，并在执行时核对物理 PCI 和 HIP 序号。两者都要通过原有的资源检查并获取公共卡锁。先短测，再运行对应的长程工作量。旧的位置参数入口仍可用，例如 `./scripts/run.sh short3 --card 0 --qk r8 --tag short3-a1` 默认预览，显式加 `--execute` 才运行。

## 运行输出

启动时打印 `Results:` 和 `Session log:`。结果目录是 `<work>/runs/gencast-20261209/<run-id>/`。终端与 `host.log` 同步显示进度，底层启动器的输出在 `worker.log`。

| 阶段 | 终端输出 | 结果目录内的原始文件 |
| --- | --- | --- |
| 推理 | 逐步显示 `step i/N`、预报时效和 rollout 秒数。结束时显示实际 QK、采样步平均 GPU active、对 H100 的整体和 Z500 误差 | `<run-id>/run.log`、`<run-id>/verified-gpu-active.json` |
| 训练 | 逐次显示 `update i/N`、loss 和同步更新时间。结束时显示平均更新时间；official200 另给出对 H100 的区间 loss 误差 | `train_bw1100_QK_*/runs/<run-id>/output/{metrics.jsonl,summary.json}`；official200 的 `vs-h100-loss.json` 在该 run 的根目录 |
| 失败 | 显示失败退出码和日志路径 | `worker.log`；推理查 `<run-id>/run.log`，训练分阶段日志在 `train_bw1100_QK_*/logs/` |

训练的同步更新时间包含设备计算完成前的等待。推理 GPU active 从 HIP trace 计算。official200 的区间误差为 `Σ|loss_BW − loss_H100| / Σ|loss_H100| × 100%`。

## 逐时效精度复核

`infer-full30` 默认核对 +360 h 末帧。阶段报告从固定种子、同一集合成员的 BW1100 R8 与 GPU45 冻结 H3 完整 Zarr 预报中读取 +12～+360 h，每个时效分别计算整体和 Z500 相对 MAE，30/30 个时效均小于 5%。复算全部时效需要双方完整的 30 步输出。[复算命令](../../experiments/forecast-accuracy-20261210/README.md) · [30 个时效的结果](../../results/forecast-accuracy-20261210/evidence/gencast-full30/leads.csv)

## 材料与代码

| 从交付根目录定位 | 用途 |
| --- | --- |
| `releases/gencast-20261209/configs/bw1100.json` | 路径、镜像和冻结静态图的 SHA |
| `releases/gencast-20261209/src/gencast/{model,infer,train}` | 共用模型、BW1100 推理和训练实现 |
| `releases/gencast-20261209/src/{h3_port,qk_r8,gencast_pipeline}` | 推理优化、R8 源码与训练启动逻辑 |
| `data/models/gencast-025deg-13l/v1/{weights.npz,stats/}` | 训推共用的预训练权重和 4 份归一化统计 |
| `data/cases/gencast-025deg-13l-b1/v1/{dataset/,static-graphs/shared/}` | ERA5 输入和冻结静态图 |
| `data/runtime/gencast-bw1100-20261206/` | 已编译的 QK／softmax、矩形分桶、数值检查用的 Q/K 输入 |
| `environments/bw1100/{wheel-20261109-v1,gencast-jax1109-v1}/` | 共用运行环境及 GenCast 固定依赖；共用环境的归档依赖同级 `operational-v1/` |
| `v1/inference/short3` · `v1/inference/full30` | 优化版 H100 H3 的冻结输出。3 步独立运行比 +12、+24、+36h，30 步比 +360h 末帧 |
| `v1/training/official200` | H100 T-H1 的 200 次训练更新，按对应 update 比 loss |
| `results/gencast-np120-20261209/` | 本次归集、校验记录与 GPU 复验范围 |

GPU45 的 H100 推理参考使用矩形 Attention、打包 QKV、AV 的 TF32×3 以及 gather 前的节点投影。独立的 30 步同卡性能对照中，第 2～30 步平均 GPU active 为原 H3 **69.248 秒/步**、优化版 **24.760 秒/步**。服务器上的推理配置审计见 `v1/inference/full30/precision-audit.json` · [同卡对照原始记录](../../results/material-layout-20261209/gpu45-h3-pair30.json)

上表 `v1/` 相对于服务器的 `references/h100/gencast-025deg-13l-b1/`。模型用 `manifest.json`，case 用 `layout-manifest.json`，H100 参考用 `v1/manifest.json`。`--check` 校验清单和材料 SHA，`--plan` 的 `materials` 显示实际宿主机路径。训推将同一份 `weights.npz` 只读挂载为官方文件名 `/assets/params/GenCast 0p25deg <2019.npz`，用于校验冻结 H100 参考。

`release.json` 登记源码和运行材料的 SHA。宿主机使用随包 Python 3.10。容器使用源实验镜像 ID 和本机 HYHAL 驱动，配置和源码只读挂载。迁机时按表复制所需目录，再核对本机驱动、设备映射和实际使用的公共卡锁。

## 核对环境与静态图

从发布目录用随包解释器运行 CPU 检查。检查会导入模型，验证矩形 QK shape 和训练梯度规则；成功及失败日志写入独立运行目录。

```bash
../../environments/bw1100/wheel-20261109-v1/conda-env/bin/python -B scripts/check_cpu.py
```

拥有原静态图读取权限的账号在 BW1100 执行以下命令。仅导入 `graph-cache.json` 和 `graph-arrays.npz`，根据训练和推理共用的两个冻结 SHA 校验，已有同一文件时可重复执行。随后运行材料检查。

```bash
python3 scripts/import_graph.py
./scripts/run.sh --check
```
