# GraphCast 0.25° 全球天气预报

本目录提供 GraphCast Operational 的 PyTorch 实现。训练从预训练权重开始，在固定 ERA5 样本上连续更新 38 步。推理以两帧气象场为输入，每次预报 6 小时，滚动 40 步至第 10 天。两项任务独立运行，共用初始权重。

| 需要做什么 | 从哪里开始 |
| --- | --- |
| 准备镜像、设备和依赖 | [平台环境](docs/environments.md) · [平台配置](configs/platforms.json) |
| 获取算子并核对版本 | [FlagGems 安装与优化](configs/operators/README.md) · [版本锁](configs/operators/sources.json) |
| 准备数据、执行训推、验收结果 | [复现指南](docs/reproduction.md) · [训练短测与恢复](scripts/training/README.md) |
| 查看各版本的设备实测记录 | [六平台实测记录](docs/results.md) |
| 了解来源与许可 | [源码说明](docs/training-source-provenance.md) · [Apache-2.0](../../LICENSE) |

## 不用设备先看启动计划

从 `ai4s/GraphCast` 运行。预览只需 Python 3.10 或更新版本和 Bash。`--dry-run` 打印 JSON，不加载权重、不启动计算。

首次复现时，向平台管理员取得[镜像和外置依赖](docs/environments.md)，向数据交付方按[两份清单](docs/reproduction.md#1-按清单准备文件)取得输入和 H100 参考包，合计约 8.37 GiB。五个国产平台从[同一份 Fork](configs/operators/README.md)准备算子源码。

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

两个入口都支持 [上游指南](../docs/multi-platform-guide.md#writing-portable-model-code) 中的 `--device`。通常用 `machine.json` 指定型号并沿用调度器分配的设备。显式选卡只能从已分配的设备中选择，`--device 2` 等价于 `--physical-devices 2`。也可以把设备类型与卡号合写，例如 `--platform 910c --device npu:2`。`cuda` 对应四种型号，需要同时给出型号或机器配置。

六个平台都支持八步短测和断点恢复。五个国产平台可另采 Native 和 FlagGems 轨迹核对覆盖率。H100 只提供 Native 基准，无需做接管率验收。

启动器和执行进程使用同一个 Python 解释器。可用 `PYTHON_BIN` 指定其绝对路径，默认使用 `python3`。

## 正式入口

按照[复现指南](docs/reproduction.md)填写一次 `machine.json`，训练和推理都可以省略平台与卡号。默认训练运行 38 步，单次推理运行 40 步。

```bash
bash scripts/train.sh --settings machine.json
bash scripts/infer.sh --settings machine.json
```

正式验收按[复现指南](docs/reproduction.md#3-生成正式结果)运行一次训练和三轮独立推理，另行采集覆盖率。

[train.sh](scripts/train.sh) 调用[训练引擎](scripts/training/)，[infer.sh](scripts/infer.sh) 调用[推理执行器](scripts/inference/)。模型和数据处理在 [src/graphcast_compat](src/graphcast_compat/)，平台适配在 [scripts/platforms](scripts/platforms/)。用 [tools/validate.py](tools/validate.py) 离线核对 MFU、精度和算子覆盖率。

## 本地检查

使用 Python 3.10 或更新版本和 pytest。以下检查无需加速卡，覆盖六个平台的启动参数、算子来源和验收逻辑。

```bash
python -m pytest -q tests/test_launch_matrix.py tests/test_launch_settings.py tests/test_validate.py
```
