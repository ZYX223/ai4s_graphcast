# GraphCast 和 GenCast 逐时效精度复核

对同一预训练权重的 H100 和 BW1100 独立预报逐时效配对。原始交付包提供模型、输入、归一化统计、设备检查和推理实现。逐帧写盘的运行仅供精度核验。训练后两份 checkpoint 的 1c 测试另行记录。

## GraphCast

在有环境材料的 BW1100 和 GPU36 上分别执行。选择已分配的空闲物理卡，输出目录必须是新目录。GPU36 使用该机已核实的单卡容器挂载方式。

```bash
python3 -B run_bw.py "$DELIVERY" "$WORK/bw-run" "$CARD"
python3 -B run_h100.py "$DELIVERY" "$WORK/h100-run" "$CARD"
```

每端预热 5 步，重置后独立预报 40 步，记录 +6h 至 +240h。复用交付版预测器和优化路径。每个 NetCDF 文件保留全部输出变量和实际气象时间。完整轨迹带有 40 行 SHA-256 清单，非零退出、缺帧或校验不符时不能报告全程通过。将同一轮两端的 frames 目录送到同一分析机。

```bash
python3 -B cpu_compare.py graphcast "$REF/frames" "$BW/frames" "$WORK/paired"
```

## GenCast

固定输入、权重、起报时刻、seed 和集合成员。完整对照需要双方含有全部 30 个时效数据块的 Zarr。冻结参考中只含 +360h 数据块的副本可供末帧对照。使用已有完整运行即可复算。

```bash
python3 -B cpu_compare.py gencast "$REF/prediction.zarr" "$BW/prediction.zarr" "$WORK/paired"
```

`cpu_compare.py` 在 BW1100 的 GenCast 镜像中执行纯 CPU 分析。已激活包含 NumPy、xarray、Zarr、NetCDF 后端的 Python 环境时，可用 `python compare_leads.py MODEL REF BW OUTPUT`。可用 `--hours 240` 等参数诊断某些时效，汇总中标为子集。

## 指标和输出

- `fields.csv` 每个时效逐场给出相对 MAE 和相对 L2，均以冻结配置下的 H100 为分母，单位为 %。相对 MAE 按绝对差总和除以参考绝对值总和，相对 L2 按差值范数除以参考场范数。GenCast 海温只比较两端掩码完全匹配的有效格点。
- `leads.csv` 每个时效汇总 6 个高空变量 × 13 层的平均相对 MAE、Z500、五场平均相对 MAE 和最大的单场相对 L2。五场取 Z500、T850、T2m、U10m 和 V10m。另列相对 L2 严格低于 5% 的场数，以便与 SFNO 的逐场复核方法对照。
- `summary.json` 列出逐时效记录、最差时效、通过数量和范围。项目内部回归线要求每个时效整体、Z500 两项都低于 5%；阶段线为两项均不超过 10%。单场 L2 单独报告。
- 训练用 `python3 -B compare_training.py DELIVERY GENCAST_BW_200_ROOT OUTPUT.json` 读取同编号更新的两端 loss。每步以该步 H100 loss 作分母，报告等权均值、最大值和步号，并保留区间误差供对照。零参考且候选非零的逐步误差记为无界，JSON 用 null 并单列更新编号。
