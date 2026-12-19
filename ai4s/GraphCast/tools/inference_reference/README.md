# 重建 H100 推理参考

仅更新基准时需要独立的 JAX 环境。常规验收直接使用[H100 参考包](../../docs/reproduction.md#1-按清单准备文件)。以下命令在 `ai4s/GraphCast` 执行，每次运行使用新的输出目录。

## 1. 审计权重

使用 CPU PyTorch 和[项目依赖](../../requirements.txt)，核对原始 JAX NPZ 与 PyTorch 权重的命名映射、线性层转置、FP32 类型和逐值一致性。

```bash
python scripts/inference/audit_reference_conversion.py \
  --jax-weights /assets/GraphCast_operational_25km.npz \
  --torch-weights /data/weights.pt \
  --output /evidence/new-reference/conversion.json
```

## 2. 冻结共享输入

用[输入清单](../../configs/assets/inputs.json)核对原始文件。将以下规格保存为 `/evidence/new-reference/case-spec.json`，路径改为实际文件。`converter` 指向生成审计记录的脚本。

```json
{
  "initialization_time": "2021-01-01T06:00:00",
  "steps": 40,
  "step_hours": 6,
  "lead_hours": 240,
  "repeatability_percent": 0.1,
  "assets": {
    "config": "/project/ai4s/GraphCast/configs/workloads/inference/google_graphcast_operational_25km.yaml",
    "jax_weights": "/assets/GraphCast_operational_25km.npz",
    "weights": "/data/weights.pt",
    "converter": "/project/ai4s/GraphCast/scripts/inference/audit_reference_conversion.py",
    "conversion": "/evidence/new-reference/conversion.json",
    "inputs": "/data/inference/inputs.nc",
    "rollout_forcings": "/data/inference/rollout_forcings.nc",
    "target_template": "/data/inference/target_template.nc",
    "stats/mean_by_level.nc": "/data/stats/mean_by_level.nc",
    "stats/stddev_by_level.nc": "/data/stats/stddev_by_level.nc",
    "stats/diffs_stddev_by_level.nc": "/data/stats/diffs_stddev_by_level.nc"
  }
}
```

输入为起报前 6 小时和起报时刻两帧，forcing 包含全部正时效，模板为首个正时效。三者的 `datetime(batch,time)` 应等于起报时间加 `time`，网格与气压层一致。数据变量采用 FP32，统计量可由 FP64 转入。模板可留空值，六个诊断变量的单位需可追溯。

若缺少时间或单位，先生成副本，再把规格中的路径改为副本路径。`metadata-spec.json` 的 `assets` 按输出文件名组织，每项提供 `path`、原文件 `sha256`、`datetimes`（batch/time 二维 ISO 时间）、`units`（变量到单位的映射）、`provenance.time_basis` 和 `provenance.unit_basis`。保留 `metadata_audit.json` 和原文件。

```bash
python tools/inference_reference/complete_metadata.py \
  --spec /evidence/new-reference/metadata-spec.json \
  --output-dir /evidence/new-reference/metadata-completed
```

冻结后两个引擎共用 `case/assets/` 中的材料。

```bash
python scripts/inference/inference_reference.py freeze \
  --spec /evidence/new-reference/case-spec.json \
  --output-dir /evidence/new-reference/case
```

## 3. 建立独立的 FP32 对照

JAX 环境使用 [GraphCast v0.2 固定源码](https://github.com/google-deepmind/graphcast/tree/08cf73625c9d12bd9aaa038868bcb2fe488f2a22)及其依赖。H100 使用 Native eager。两端各用独立进程执行两次，均为严格 FP32，不计入性能测试。可先给 JAX 命令加 `--check-only` 检查文件和版本。

```bash
set -e
for i in 1 2; do
  /envs/jax/bin/python scripts/inference/run_inference_reference.py \
    --case /evidence/new-reference/case --engine jax \
    --jax-source-root /sources/official-graphcast-v02 --device gpu:0 \
    --output-dir "/evidence/new-reference/jax-r$i"
  /envs/torch/bin/python scripts/inference/run_inference_reference.py \
    --case /evidence/new-reference/case --engine torch --device cuda:0 \
    --output-dir "/evidence/new-reference/torch-r$i"
done
```

## 4. 校准 H100 正式结果

在 H100 上将 `/config/machine.json` 的 `platform` 设为 `h100`，用相同输入执行三轮 Native TF32 推理。

```bash
for i in 1 2 3; do
  bash scripts/infer.sh --settings /config/machine.json --output-dir "/results/h100/r$i" || exit 1
done
```

按第 40 步（+240 小时）末帧对照。六个变量各十三层，逐项计算 `mean(abs(candidate-reference)) / mean(abs(reference)) × 100%`，78 项等权平均。整体和 Z500 误差均须满足同引擎复跑小于 0.1%（冻结前可收紧）、跨引擎小于 5%。只有 `qualification.status=qualified` 才可继续校准。

```bash
set -e
python scripts/inference/inference_reference.py qualify \
  --case /evidence/new-reference/case \
  --jax-run /evidence/new-reference/jax-r1 --jax-run /evidence/new-reference/jax-r2 \
  --torch-run /evidence/new-reference/torch-r1 --torch-run /evidence/new-reference/torch-r2 \
  --output-dir /evidence/new-reference/baseline

python scripts/inference/diagnose_inference.py \
  --baseline /evidence/new-reference/baseline/baseline.npz \
  --baseline-metadata /evidence/new-reference/baseline/baseline.json \
  --run-dir /results/h100/r1 --run-dir /results/h100/r2 --run-dir /results/h100/r3 \
  --output-dir /results/h100/accuracy
python scripts/inference/summarize_retest.py h100 --runs /results/h100
```

更新参考包前，先核对三轮 H100 Native 报告、校准结果与推理源码指纹，再同步更新[参考清单](../../configs/assets/h100.json)。
