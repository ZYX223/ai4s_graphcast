# 训练诊断与恢复

数据准备、连续 38 步训练和三项指标验收见[复现指南](../../docs/reproduction.md)。在 `ai4s/GraphCast` 执行下列命令。先预览，确认输入、设备和输出目录后去掉 `--dry-run`。

## 八步短测

```bash
bash scripts/train.sh --settings machine.json --mode short8 --output-dir runs/short8 --dry-run
```

六个平台都支持 R1 × 3、R6 × 3、R12 × 2。R 表示单次训练更新的预报长度。第 1、4 步预热，另外 6 步用于估算。短测不保存检查点，预测 MFU 不能作为连续 38 步的实测值。

## 断点恢复

```bash
bash scripts/train.sh --settings machine.json --resume-checkpoint runs/train/checkpoints/step_00000036.pt \
  --output-dir runs/resume --dry-run
```

使用同平台、同配方的检查点及其 `.sha256` 文件，输出到新目录。上例仅执行第 37、38 步，恢复段不计入连续训练验收。

## 覆盖率试采

适用于五个国产平台的 FlagGems 配方。S5000 试采与[正式采集](../../docs/reproduction.md#3-生成正式结果)一样，需在命令前加 `LD_PRELOAD=/mupti/libmupti.so.1.0`。

```bash
bash scripts/train.sh --settings machine.json --mode coverage --coverage-pilot \
  --output-dir runs/pilot --dry-run
```

试采只核对 R1、R5、R12。正式验收去掉 `--coverage-pilot`，另用空目录收集全部 12 个窗口。仅需重新核对采集记录时，可单独运行以下命令。

```bash
python scripts/training/summarize_retest.py --capture runs/train-coverage --output reports/coverage
```

结果在 `coverage/coverage_summary.json` 和 `coverage/coverage_mapping.csv`。`audit-steps.json` 保留逐 R 的混合路由、等量替换和轨迹哈希。仅试采时，汇总退出码为 1，完整验收结论为 `null`。

## 训练日志

`START` 给出平台、配方和算子提交。每步的 `ΔH100%` 是与 H100 v2 对应步骤的 loss 误差。无法对齐时显示 `—`。`COMPLETED` 给出累计耗时。完整记录见 `summary.json`、`metrics/segment_*.jsonl` 和同名 `.start.json`。
