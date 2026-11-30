# GraphCast 25 km 六平台推理复测交接

六台环境使用同一个 GraphCast 提交和同一组输入。H100 跑 Native 得到本轮分母，C550、BW1101、S5000、910C 和 810E 分别报告绝对 MFU、相对 H100 MFU、末帧精度及算子完整接管率。以下命令在模型目录 `ai4s/graphcast` 的 Bash 中执行。

## 1. 准备每台机器

- 使用该平台已有的 PyTorch 环境及一张空闲设备。复制[机器配置示例](../configs/inference/retest-machine.example.json)为 `machine.json`，把 `model` 改成对应型号，填写权重和统计量目录。国产平台的 `flaggems_root` 指向本次复测使用的 FlagGems 源码目录；H100 Native 可以省略这个字段。记录容器/环境版本、可见设备与实际源码身份。
- 复制[输入示例](../configs/inference/retest-case.example.json)为 `rollout.json`，填入初始场、目标模板和含连续 40 个六小时步的强迫场。相对路径按各自 JSON 所在目录解析。权重、三项归一化统计量、输入和两份精度参考使用项目冻结资产，指纹在[指标配置](../configs/inference/rollout_metrics.json)。权重、气象数据和参考数组需从项目资产目录取得。
- 各平台使用的算子、官方提交、项目补丁及历史快照文件指纹见[来源清单](../configs/flaggems/inference_sources.json)。使用已准备好的平台环境或按对应条目还原源码。部分实现以快照字节为准，私有源码和快照需有相应访问权限。启动入口会记录实际注册与导入的实现。
- 每台机器选定一个新的结果目录。设定当前容器中分配给本次运行的设备编号，并预览解析后的设备、算子和 40 步参数。路径示例请换成实际位置。

```bash
platform=810e                 # H100、C550、BW1101、S5000、910C 或 810e
device=0                      # 当前容器可见的设备编号，910C 使用一个逻辑芯片
base="results/np101/$platform"
baseline=/path/to/qualified/baseline.npz
metadata=/path/to/qualified/baseline.json
common=(--settings machine.json --platform "$platform" --physical-devices "$device"
        --mode rollout --case rollout.json)
bash scripts/infer.sh "${common[@]}" --dry-run
```

## 2. 各平台计时并检查末帧

H100 与五个国产平台都执行这一段。每轮使用一个独立进程，先预热 3 次，再连续推理 40 步。E2E 包含最后一次输出回传。性能轮关闭设备采样和全轨迹导出。

```bash
backend=flaggems
if [[ "$platform" == H100 ]]; then backend=native; fi
for run in 1 2 3; do
  bash scripts/infer.sh "${common[@]}" --backend "$backend" --output-dir "$base/r$run" || exit 1
done
python scripts/inference/diagnose_inference.py \
  --run-dir "$base/r1" --run-dir "$base/r2" --run-dir "$base/r3" \
  --baseline "$baseline" --baseline-metadata "$metadata" --output-dir "$base/accuracy"
```

每一轮的 240 小时末帧分别对比 JAX FP32 与 PyTorch GPU。每份参考的 78 个变量/层组合等权平均相对误差、Z500 相对误差均须严格低于 5%。逐轮结果见 `accuracy/summary.json`。

## 3. H100 执行一次，冻结本轮分母

```bash
python scripts/inference/summarize_retest.py h100 --runs "$base"
```

产物是 `$base/h100-reference.json`。同事异机汇总时，把它连同 `r1/report.json`、`r2/report.json`、`r3/report.json` 及 `accuracy/summary.json` 按原目录结构一起复制。脚本会复核 H100 设备名称、Native 模式、配置、输入、三轮报告和双参考诊断，并用三轮 E2E 中位数计算本轮 H100 MFU。

## 4. 各国产平台独立采集覆盖率，再出三项结果

```bash
for route in native flaggems; do
  bash scripts/infer.sh "${common[@]}" --backend "$route" \
    --output-dir "$base/$route" --coverage-dir "$base/$route/trace" || exit 1
done

h100_reference=/path/to/copied/H100/h100-reference.json
python scripts/inference/summarize_retest.py \
  --timing "$base/r1" "$base/r2" "$base/r3" --accuracy "$base/accuracy/summary.json" \
  --native "$base/native/trace" --flaggems "$base/flaggems/trace" \
  --h100-reference "$h100_reference" --output "$base/retest"
```

- **性能**　绝对 MFU（%）= 100 × 40 × 28.857094475776 TFLOP ÷ 三轮 E2E 中位秒数 ÷ 单设备峰值 TFLOP/s。相对 MFU（%）= 100 × 本平台绝对 MFU ÷ 本轮 H100 绝对 MFU，目标 ≥80%。H100 按 495，910C 单芯按 182.565，BW1101、810E 按项目约定值 170.3936、59.81。历史 H100 19.74808% 仅供显式选择 `--historical-h100` 的独立历史对照。
- **正确性**　汇总会把三轮诊断与各轮报告、预测文件和双参考的指纹逐一核对。
- **实际覆盖率**　同平台 Native 设备记录中产生计算的去重算子类型数为分母。FlagGems 完整接管的类型数为分子，要求严格超过 80%。部分接管单列；设备记录缺失或归属无法确认时保留待核。810E 两侧使用相同的强迫场时间解码。若融合归属须人工复核，可提供与两份原始轨迹指纹绑定的 `--rules reviewed.json`。

交付 `retest/summary.json`、`retest/coverage/coverage_mapping.csv` 及其引用的原始报告和设备记录。汇总会在证据完整时写出结果，即使指标未达标也能查看各项数值。进程返回 0 表示全部通过，1 表示存在未通过或待核指标，2 表示证据不满足输入要求。
