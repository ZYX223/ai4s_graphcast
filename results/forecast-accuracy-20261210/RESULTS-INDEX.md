# GraphCast 与 GenCast 逐时效精度复核（2026-12-10）
GPU36 本目录保存两平台的完整预测与精度明细。GraphCast 预报 40 步（+6h 至 +240h），GenCast 预报 30 步（+12h 至 +360h）。
| 内容 | 相对路径 |
| --- | --- |
| GraphCast BW1100 独立运行、40 帧 NetCDF、审计与 trace | `graphcast/bw-04/` |
| GraphCast GPU36 H100 TF32 本轮 40 帧 | `h100-01/frames/` |
| GenCast BW1100 R8 完整运行、预测 Zarr 与 profile | `gencast/full30-delivery-20261209/` |
| GenCast GPU45 H100 冻结 30 步参考 | `gencast/accuracy-all-leads-20261210/reference/prediction.zarr/` |
| 逐时效、逐场误差 | `evidence/graphcast-all40/`、`evidence/gencast-full30/` |
| GraphCast +240h 相对原冻结 H100 TF32 的回归 | `evidence/anchor-bw/`、`evidence/anchor-h100/` |
| 原有训练 loss 的逐步对照及来源 | `evidence/training-final.json`、`training-inputs/` |
| 运行与离线复算脚本 | `validation/` |
| BW1100 源端 SHA-256 清单及 GPU36 校验记录 | `checksums/` |

GenCast 本轮使用固定 seed、单一集合成员。两模型推理复核使用同一预训练权重；训练 loss 来自已归档运行。GraphCast 冻结参考及此前正式交付见同级的 `../sugon-weather-models/`。运行记录中的原路径用于追溯，迁移后的预测数据按上表定位。
