# GraphCast 训练与推理 · 2026-11-29

本版在 BW1100 单卡运行官方 JAX GraphCast Operational，固定 0.25°、721 × 1440 网格、13 个气压层、batch=1。BW1100 使用 FlagOS JAX `fl_only` 和 RNE＋XF32；精度参考为冻结的 H100 TF32（`h100-earth-tf32-20261103-v1`）。

在服务器交付根目录，静态图位于 `data/cases/operational-025deg-13l-b1/v1/static-graphs/`，推理和训练分别读取 `inference/` 和 `training/`。优化版 H100 参考在 `references/h100/operational-025deg-13l-b1/v1/`，按单步、40 步推理和 38 次训练分目录；同级 `original-v1/` 保存原版对照。清单及 SHA 见 [artifacts.lock.json](configs/artifacts.lock.json)。

## 在 BW1100 上运行

```bash
cd /recovery/graphcast-delivery/releases/graphcast-20261129
python3 scripts/verify_delivery.py --platform bw1100 --plans
bash scripts/run.sh --platform bw1100 --workload infer-full40 --plan
```

以上命令检查代码、材料和执行计划。实际运行时，指定已分配的物理卡号，以及本账号在交付目录外可写、有足够空间保存 trace 和 checkpoint 的工作目录。从下表选择工作负载，下面以完整推理为例。

```bash
read -r -p '物理卡号: ' CARD
read -r -p '工作目录（绝对路径）: ' WORK
WORKLOAD=infer-full40
bash scripts/run.sh --platform bw1100 --devices "$CARD" --work "$WORK" --workload "$WORKLOAD"
```

| 固定预设 | 实际工作量 | 从终端打印的 `Results:` 目录查看 |
|---|---|---|
| `infer-single` | 3 轮单步预测，逐轮对照 H100 的 +6 h 输出 | `single/verified.json` |
| `infer-full40` | 自带上述单步检查，通过后再做 3 轮独立 40 步预测；每轮预热 5 步后重置，比较 +240 h 末帧 | `full40/verified.json` |
| `train-full38` | h1 更新 16 次，h2～h12 各更新 2 次；每次平均两个 microbatch 的梯度，再更新一次参数 | `full38-result.json`、`updates.csv`、`compile-wall.json` |

## 逐时效精度复核

标准 `infer-full40` 验收 +240 h 末帧。阶段报告另外在 BW1100 和 GPU36 H100 各自预热、重置起报、滚动 40 步并保存每一帧，逐时效比较 +6～+240 h 的整体及 Z500 相对 MAE。40/40 个时效均小于 5%。逐帧写盘用于精度复核，性能沿用标准三轮计时。[采集与复算命令](../../experiments/forecast-accuracy-20261210/README.md) · [40 个时效的结果](../../results/forecast-accuracy-20261210/evidence/graphcast-all40/leads.csv)

## 与 11 月 14 日版相比

| | 11 月 14 日 | 11 月 29 日 |
|---|---|---|
| 推理 | 84 个逻辑 Linear 的矩阵乘走 rocBLAS | 三段 GNN 的首个 Edge Linear 复用节点投影，共 18 处。按 shape 路由到 Triton，每个预测步执行 120 次 GEMM |
| 训练 | RNE＋XF32 的 rocBLAS GEMM，按预测长度准备梯度程序 | 保留每次更新的工作定义。Linear 混用 rocBLAS 和 Triton，复用节点投影，优化反向归约和两处 Edge LayerNorm backward。h1～h11 从 JAX 缓存加载，h12 加载已校验的 AOT 程序，各阶段共享 FlagTree 缓存 |
| 入口与材料 | 两平台均从 `scripts/run.sh` 进入各自的 Operational 实现 | 同一入口，BW1100 的三个固定预设走新版。自定义 `infer`、`train` 和 H100 沿用原实现。模型、输入、硬件环境和 H100 参考沿用原材料，增加 Linear 内核与训练缓存两组材料 |

历史实测中，BW1100 的 40 步 GPU active 三轮中位数从 **47.709 s** 降至 **29.637 s**，38 次训练 GPU active 合计从 **1,908.94 s** 降至 **1,350.99 s**。推理取本版交付入口复验，训练取完整 38 次原始实验；本版交付入口另复验了 h1 的 16 次更新。两版在不同日期采样。指标、误差和计时边界见[结果对照](docs/RESULTS.md)。

## 顺着代码读

1. [run.sh](scripts/run.sh) → [delivery.py](scripts/delivery.py) → [cli.py](src/graphcast_bench/delivery/cli.py)。[catalog.py](src/graphcast_bench/delivery/catalog.py) 按平台和预设选择实现与材料；BW1100 固定预设进入 [replay.py](src/graphcast_bench/delivery/replay.py)。
2. **推理**从 [predictor.py](src/graphcast_bench/engines/bw1100_replay/inference/predictor.py) 注册 Triton Linear 并加载官方模型。按数据流阅读 [Grid→Mesh 编码器](src/graphcast_bench/engines/bw1100_replay/inference/encoder_projection.py) → [16 层 mesh 处理器](src/graphcast_bench/engines/bw1100_replay/inference/projection.py) → [Mesh→Grid 解码器](src/graphcast_bench/engines/bw1100_replay/inference/decoder_projection.py)。[rollout.py](src/graphcast_bench/inference/rollout.py) 把本步预测送入下一步。[Triton Linear 源码](kernels/flagtree_linear/inference/linear_kernels.py)
3. **训练**从 [stage.py](src/graphcast_bench/engines/bw1100_replay/training/stage.py) 选择 horizon、缓存和上一阶段 checkpoint。每个 horizon 的显存比例由[固定预设](configs/cases/operational-025deg-13l-b1.json)解析，见 `--plan` 中的 `training_memory_fractions`。[persistent_worker.py](src/graphcast_bench/engines/bw1100_replay/training/persistent_worker.py) 安装缓存检查、编译计时和解码器 LayerNorm，再通过训练入口的 `install_policy` 安装 Linear 路由及节点投影，进入[训练主循环](src/graphcast_bench/training/runner.py)。逐阶段检查梯度、实测 kernel 和对应更新的 loss，38 次结束后由 [final_report.py](src/graphcast_bench/engines/bw1100_replay/validation/final_report.py) 汇总。

[环境与材料](docs/ENVIRONMENT.md) · [运行参数与日志](docs/RUN.md) · [38 次训练日程](docs/FULL38.md) · [版本与交付](docs/UPDATING.md)
