# GraphCast 0.25° 全球天气预报

本目录提供 GraphCast Operational 的 PyTorch 实现。训练从预训练权重开始，在固定 ERA5 样本上连续更新 38 步。推理以两帧气象场为输入，每次预报 6 小时，滚动 40 步至第 10 天。两项任务独立运行，共用初始权重。

在 `ai4s/GraphCast` 目录执行。正式运行前，向平台管理员申请目标型号的[预置镜像或完整镜像归档](docs/environments.md)。模型和 [FlagGems 源码](configs/operators/README.md)在镜像外单独准备。

六个平台共用同一套数据。目标节点已有 `GraphCast-data/` 时，直接[只读挂载](docs/reproduction.md#直接使用已解压目录)训推数据和 H100 参考结果。新节点也可以[从离线包解压](docs/reproduction.md#从离线包解压)。

## 预览启动计划

只需 Bash 和 Python 3.10 或更高版本。`--dry-run` 输出 JSON，不加载权重或启动计算。

```bash
bash scripts/train.sh --platform c550 --dry-run
bash scripts/infer.sh --platform c550 --case configs/workloads/inference/retest-case.example.json --dry-run
```

`--platform` 选择型号和配方，设备类型自动推导。验收每次使用一张卡或一个 910C 单芯。

| 型号 | `--platform` | `--device` | 默认后端 |
| --- | --- | --- | --- |
| NVIDIA H100 | `h100` | `cuda` | Native |
| 沐曦 C550 | `c550` | `cuda` | FlagGems |
| 海光 BW1101 | `bw1101` | `cuda` | FlagGems |
| 平头哥 PPU-ZW810E | `810e` | `cuda` | FlagGems |
| 摩尔线程 S5000 | `s5000` | `musa` | FlagGems |
| 昇腾 910C | `910c` | `npu` | FlagGems |

两个入口都支持[上游的 `--device` 参数](../docs/multi-platform-guide.md#writing-portable-model-code)。默认沿用调度器分配的设备，也可从已分配的设备中选卡，例如 `--platform 910c --device npu:2`。使用 `cuda` 时还需指定型号。通过 `PYTHON_BIN` 可指定启动器与执行进程共用的 Python 路径。

## 运行与验收

按[复现指南](docs/reproduction.md#准备配置与算子源码)准备 `machine.json` 和 `rollout.json`，核对运行环境后，单次训练和推理分别运行以下命令。

```bash
bash scripts/train.sh --settings machine.json
bash scripts/infer.sh --settings machine.json
```

五个国产平台的正式验收需要[一次训练、三轮推理和独立覆盖率采集](docs/reproduction.md#3-生成正式结果)。[validate.py](tools/validate.py) 核对相对 H100 的 MFU、精度和算子覆盖率。H100 仅运行 Native 基准，使用随包参考结果时无需重跑。

[训练短测与断点恢复](scripts/training/README.md) · [六平台实测记录](docs/results.md) · [源码说明](docs/training-source-provenance.md) · [Apache-2.0](../../LICENSE)

## 本地检查

```bash
python -m pytest -q tests/test_launch_matrix.py tests/test_launch_settings.py tests/test_validate.py
```
