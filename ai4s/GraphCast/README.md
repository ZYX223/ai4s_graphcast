# GraphCast 0.25° 全球天气预报

本目录提供 GraphCast Operational 的 PyTorch 实现。训练从预训练权重开始，在固定 ERA5 样本上连续更新 38 步。推理以两帧气象场为输入，每次预报 6 小时，滚动 40 步至第 10 天。两项任务独立运行，共用初始权重。

| 需要做什么 | 从哪里开始 |
| --- | --- |
| 准备镜像、设备和依赖 | [平台环境](docs/environments.md) · [平台配置](configs/platforms.json) |
| 获取算子并核对版本 | [FlagGems 安装与优化](configs/operators/README.md) · [版本锁](configs/operators/sources.json) |
| 准备数据、执行训推、验收结果 | [复现指南](docs/reproduction.md) · [训练短测与恢复](scripts/training/README.md) |
| 查看最新测试和适用版本 | [六平台测试结果](docs/results.md) |
| 了解来源与许可 | [源码说明](docs/training-source-provenance.md) · [Apache-2.0](../../LICENSE) |

## 不用设备先看启动计划

从 `ai4s/GraphCast` 运行。`--dry-run` 打印 JSON，不加载权重或启动计算。实际运行前按复现指南准备数据和运行环境。

```bash
./quickstart train --platform c550 --dry-run
./quickstart infer --platform c550 --case configs/workloads/inference/retest-case.example.json --dry-run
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

两个入口都支持 [上游指南](../docs/multi-platform-guide.md#writing-portable-model-code) 中的 `--device`。通常用 `machine.json` 指定型号并沿用调度器分配的设备。在已分配的设备中选卡时，`--device 2` 等价于 `--physical-devices 2`。也可以把设备类型与卡号合写，例如 `--platform 910c --device npu:2`。卡号以当前环境为准。`cuda` 对应四种型号，需要同时给出型号或机器配置。

## 正式入口

按照[复现指南](docs/reproduction.md)填写一次 `machine.json`，训练和推理都可以省略平台与卡号。默认训练运行 38 步，单次推理运行 40 步。

```bash
./quickstart train --settings machine.json
./quickstart infer --settings machine.json
```

正式验收使用独立输出目录，推理起三个进程依次运行。覆盖率另行采集。

```bash
bash scripts/train.sh --settings machine.json --output-dir runs/train
for i in 1 2 3; do
  bash scripts/infer.sh --settings machine.json --output-dir "runs/infer/r$i" || exit 1
done
```

[quickstart](quickstart) 直接转发到 [train.sh](scripts/train.sh) 或 [infer.sh](scripts/infer.sh)。训练引擎在 [scripts/training](scripts/training/)，推理入口在 [scripts/inference](scripts/inference/)，模型和数据处理在 [src/graphcast_compat](src/graphcast_compat/)，平台适配在 [scripts/platforms](scripts/platforms/)。用 [tools/validate.py](tools/validate.py) 离线核对 MFU、精度和算子覆盖率。

## 本地检查

使用 Python 3.10 或更新版本和 pytest。以下检查无需加速卡，覆盖六个平台的启动参数、算子来源和验收逻辑。

```bash
python -m pytest -q tests/test_launch_matrix.py tests/test_quickstart.py tests/test_validate.py
```
