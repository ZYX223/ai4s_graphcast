# 曙光气象模型交付 · GraphCast 与 GenCast

本分支交付两个单卡用例，均为 0.25°、13 个气压层、batch=1。先选模型，再按平台准备权重、测试输入和运行环境。

| 模型 | BW1100 训练 | BW1100 推理 | H100 基线 |
| --- | --- | --- | --- |
| [GraphCast Operational · 20261129](releases/graphcast-20261129/README.md) | `train-full38`，38 次参数更新 | `infer-single`、`infer-full40`，每步 6 小时 | 优化版 TF32，支持训练与推理 |
| [GenCast · 20261209](releases/gencast-20261209/README.md) | `train-smoke6` 或 `train-official200`；200 次更新可选 FlagTree／rocBLAS QK | `infer-short3` 或 `infer-full30`，每步 12 小时，可选 R8／rocBLAS QK | 统一入口提供优化版 H3 推理；训练对照为冻结 T-H1 |

## 从源码查看运行计划

在仓库根目录执行。以下命令仅需宿主机 Python 3，无需 GPU。

```bash
python3 releases/graphcast-20261129/scripts/validate.py release releases/graphcast-20261129
bash releases/graphcast-20261129/scripts/run.sh --platform bw1100 --workload train-full38 --plan
bash releases/gencast-20261209/scripts/run.sh --platform h100 --workload infer-full30 --plan
```

GenCast 的 BW1100 启动器在 `--plan` 阶段也会加载随包 Python 和环境清单。以下命令在配齐材料的 BW1100 交付根目录执行。

```bash
bash releases/gencast-20261209/scripts/run.sh --platform bw1100 --workload infer-full30 --qk r8 --plan
bash releases/gencast-20261209/scripts/run.sh --platform bw1100 --workload train-official200 --qk flagtree --plan
```

正式运行时去掉 `--plan`，用 `--devices` 指定分配的物理卡，用 `--work` 指定个人工作目录。日志和输出见终端的 `Results:`。各模型 README 列有完整的启动命令和材料检查方法。

## 环境与材料

| 位置 | 内容与路径 |
| --- | --- |
| BW1100 | 交付根目录 `/recovery/graphcast-delivery/`。权重与统计在 `data/models/`，输入和静态图在 `data/cases/`，运行材料在 `data/runtime/`，海光环境在 `environments/bw1100/`。 |
| GPU36（H100） | 交付根目录 `/data/home/earth_1/zyx/sugon-weather-models/`。两个模型共用镜像；GenCast 另挂载 JAX 0.6.0 的 `venv060`。部署步骤见服务器上的 `environments/h100/GPU36.md`。 |
| SCNET | 历史 GraphCast 交付支持材料检查和离线复算。当前两模型的 GPU 复现范围分别以平台记录为准。[SCNET 复现说明](SCNET_REPRODUCE.md) |

GitHub 保存源码、配置、摘要与复算工具。运行所需的大文件从服务器按[GraphCast 材料清单](releases/graphcast-20261129/material-paths.txt)或 [GenCast 平台配置](releases/gencast-20261209/configs/bw1100.json)取得，保留目录层级。冻结参考在服务器的 `references/h100/<case>/<版本>/` 下分训练和推理。

## 精度与性能记录

| 模型 | 训练精度 | 推理精度 | 性能记录 |
| --- | --- | --- | --- |
| GraphCast | 38 次更新的逐次 loss 相对差均值 0.0996% | 40/40 个时效的整体与 Z500 相对 MAE 均小于 5%，整体最大 0.6692% | [38 次训练与 40 步推理](releases/graphcast-20261129/docs/RESULTS.md) |
| GenCast | 200 次更新的区间 loss 相对误差 0.003281% | 30/30 个时效的整体与 Z500 相对 MAE 均小于 5%，整体最大 2.0716% | [BW1100 与 H100 的 30 步对照](results/gencast-full30-20261209/summary.json) |

标准长程入口分别核对 +240 h 和 +360 h 末帧。12 月 10 日的报告逐时效比较同一起报、相同预训练权重的两端预报；GraphCast 保存 40 帧，GenCast 取固定种子的一个集合成员。[逐时效复算方法](experiments/forecast-accuracy-20261210/README.md) · [两模型训练 loss 明细](results/forecast-accuracy-20261210/evidence/training-final.json) · [GPU36 原始数据索引](results/forecast-accuracy-20261210/RESULTS-INDEX.md)

## 版本管理

交付分支为 `zyx/graphcast-delivery`。每个模型每周发布在 `releases/<模型>-YYYYMMDD/`；同周修订沿用目录名，通过 Git commit 和 `release.json` 的 SHA-256 定位。根目录的开发代码及早期 GraphCast release 保留作历史来源；本次运行请使用上表两个版本。
