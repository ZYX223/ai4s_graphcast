# 训练脚本说明

已测 H100 Native eager TF32 优化快照、完整复现参数及源码哈希见
[固定训练 baseline（2026-10-12）](../../docs/training-native-baseline-20261012.md)。
最新三轮 MFU 中位数9.0133%，历史同源码10.0121%；两者不能混写。
历史单卡配置和当前默认分块设置分别列在下文。
不包含后续“两样本一起上传 GPU”或 CPU buffer 复用实验。

正式入口 `scripts/train.sh`、`run_training.py`、`train_official.sh`、`train_pipeline.sh` 均调用同一份
[训练引擎](run_official_epoch_training.py)（源提交 `b7667b4`）。更新循环、采样课程、断点和计时顺序仍在引擎内。
[epoch_arguments.py](epoch_arguments.py) 解析和校验底层参数，[epoch_reporting.py](epoch_reporting.py) 管理目录锁、状态、心跳和样本覆盖统计。样本覆盖与 FlagGems 算子覆盖分开计算。
C550 和 S5000 dual80-ln 的公开入口用 [public_engine_sources](training_profile.py) 将原引擎绑定到拆分后的三个固定文件。
C550 八步采样仍拦截同一入口。历史逐字节复现继续使用原提交和原锁。

训练专用 `training_model.py` 使用 canonical graph；推理模型、图默认值和
inference FlagGems YAML 保持原样。来源和适配见
[provenance](../../docs/training-source-provenance.md)。

参数、激活和 loss 保持 FP32；公开入口默认请求 TF32/HF32，使用现有 backend
设置 CUDA、NPU 和 MUSA 的实际开关。`--tensor-core disabled` 请求 strict FP32。
六个平台默认单卡 MP1/DP1。默认全局 batch 2、micro batch 1，共更新 38 步（6 次 R1 预热、10 次 R1、R2 至 R12 各 2 次）。H100 与 810E 单卡使用相同的[课程参数和输入校验值](../../configs/workloads/training/single_device_formal38.json)。首次训练使用原初始权重、ERA5 训练清单及统计量，恢复时使用训练检查点。
`--backend native` 使用所选平台的厂商 PyTorch 算子（例如 C550 的原生算子），
`--backend flaggems` 使用选定的 FlagGems 实现，算子后端与设备数量独立。
机器型号为 `c550` 时按模式自动选用 c03e，手动对照也可指定 `--recipe c550-c03e`；
历史逐字节复现仍使用固定提交的专用入口，单卡默认不替代完整配置。
必须满足 global batch 整除 `DP × 每 rank micro batch`；没有不满的最后一个
micro batch。推荐使用明确单位的参数：

| 含义 | 公开入口 | 底层 runner |
|---|---|---|
| 每次参数更新的全局样本数 | `--global-batch-size` | `--global-batch-size` |
| 每个 rank 一次前反向的样本数 | `--micro-batch-size-per-rank` | 全局 micro batch 除以 DP |
| 一次前反向所有 rank 的样本总数 | 每 rank micro batch 乘 DP | `--global-micro-batch-size` |

梯度累积次数 = global batch / (DP × 每 rank micro batch)，MP 不参与样本数计算。
默认 2/1/DP1 每次更新累积 2 次。
公开入口旧 `--micro-batch-size` 仍表示每 rank；底层旧 `--micro-batch-size`
仍表示全局，旧 `--batch-size` 仍表示一次更新的全局 batch。新旧别名不能同时传入，
不会采用后一个参数静默覆盖前一个。adapter 只向底层发送明确的全局参数。
dry-run 新增 `global_micro_batch_size/gradient_accumulation_steps`，保留
`canonical_micro_batch_size/accumulation_steps` 兼容字段；checkpoint schema 和字段不变。

## 训练启动时如何选择算子

从模型目录运行 `bash scripts/train.sh`。[平台索引](../../configs/platforms.json)列出六个平台、各自可选的命名配方和自动算子策略。加上 `--dry-run | jq '.platform_selection'` 可查看本次选择的型号、模式、请求的注册名和适配器。

S5000 的 dual80-ln 使用[已验收的 52 项清单](../../configs/operators/policies/training/s5000_dual80_ln_training.yaml)。C550、BW1101、S5000 的 0e8 对照和 910C 的默认配方引用[训练算子清单](../../configs/operators/policies/training/graphcast_training_full.yaml)。注册名在 YAML 中维护，各配方的 JSON 锁定 YAML 和平台实现。910C 的 `copy_` 通过局部适配器接入，启动时从全局注册项中移除。固定配方拒绝与该版本冲突的手动名单。通用配方可用 `--flaggems-ops` 或 `--flaggems-config` 做临时对照。

普通 FlagGems 单卡 TF32 训练会查[平台算子配置](../../configs/operators/policies/training/training_platform_operators.json)，其余组合沿用[原训练清单](../../configs/operators/policies/training/graphcast_training.yaml)。810E 的 `scoped_operators.ptg_clip` 另列梯度裁剪的六类算子，按实际输入条件触发。Native 直接使用厂商 PyTorch。

日常训练命令只写型号和模式。平台索引分别登记各模式当前启用的配方；预览保留具体实现名和源码校验值，便于复现。C550 的工作进程适配在 [c550.py](c550.py)，810E 在 [ppu_810e.py](ppu_810e.py)。共用训练引擎负责课程、梯度累积、优化器更新与检查点格式。

设备类型、可见卡变量和各型号的启动逻辑见[共用平台目录](../platforms/README.md)。

新增训练配置时，在索引的 `platforms.<平台>.training` 下登记。只调整算子路由用 `operator_policy`；需要固定课程、算子源码和执行方式时用 `recipes.<名称>`。配方的 `file` 指向参数文件，`modes` 的键是支持的动作，值对应[训练执行器](training_runners.py)。例如 c550-c03e 的 `train` 和 `resume` 共用训练执行器，`short8` 另接采样器。恢复仍用 `--resume-checkpoint`。推理专属设置放在同一平台的 `inference` 下。

| 平台 | 训练启动选项 | 实际选择 |
|---|---|---|
| 平头哥 810E | `--platform 810e` | 38 步单卡 TF32，自动加载[完整注册清单](../../configs/operators/policies/training/graphcast_training_full.yaml)、六类梯度裁剪算子和模型 LayerNorm 适配器 |
| 沐曦 C550 | `--platform c550` | train、resume、short8 自动选 c03e 的算子源码、梯度裁剪和 LayerNorm |
| 海光 BW1101 | `--platform bw1101` | train、short8、coverage 默认选 `bw1101-native-dw`，普通 MM 写回并对两组反向 dW 使用海光原生 MM |
| 摩尔线程 S5000 | `--platform s5000` | `s5000-dual80-ln`，从初始权重开始，MUSA TF32，52 项请求、混合矩阵路由和模型 LayerNorm 适配 |
| 昇腾 910C | `--platform 910c` | `910c-source-mm`，从初始权重开始，NPU HF32，35 项全局注册，同卡 copy 和模型 LayerNorm 局部适配 |
| H100 | `--platform h100` | 38 步单卡 TF32，Native 参考 |

810E 的机器配置提供 `flaggems_source_root`（173 已核验的 `source-rows`）、`corpus`、`stats_dir`、`initial_checkpoint`，路径示例见 [machine.example.json](../../configs/machine.example.json)。先预览，实际执行时去掉 `--dry-run`。

```bash
bash scripts/train.sh --settings machine.json --platform 810e --output-dir runs/ptg-01 --dry-run
```

预览中的 `operator_policy.name` 应为 `810e-clip-six`。实际启动先核验源码清单和可见设备，训练工作进程先安装梯度裁剪作用域，再安装 LayerNorm。`clamp`、`eq.Scalar`、`logical_or`、`reciprocal`、`_foreach_norm`、`_foreach_mul_` 只在符合条件的梯度裁剪调用中走实测实现。每次启动或恢复各自写入 `operator-reports/<本次标识>/`。此选择只调整算子路由，课程、分块、种子与 batch 仍由训练参数决定。

173 已有完整更新的实机记录为 R1 **33/40（82.50%）**，R2–R12 各 **33/41（80.49%）**。分子按能对应到 FlagGems 设备执行的算子种类去重，分母取同一 R 的原生对照，覆盖前向、重计算、反向和优化器。36 个注册名和裁剪报告中的调用数均不能直接作分子。新平台先在自己的硬件上核验实现和逐 R 覆盖，再登记对应平台配置；涉及固定课程和专用执行器时使用独立命名配方。

### 在新机器准备训练算子

进入模型目录 `ai4s/graphcast`，使用 Python 3.10+、Git，并确认账号能读取两个项目依赖仓库。准备工具按固定提交取文件，逐个核对 SHA256，再写入新的目标目录。设备驱动、厂商 PyTorch/Triton、训练数据、权重与计时缓存由机器环境提供。

| 型号 | 默认训练源码 | 其他可复现版本 |
|---|---|---|
| H100 | Native，使用基准环境的 PyTorch/CUDA 与 TF32 设置 | 无需准备 FlagGems |
| C550 | `c550-c03e` | `c550-parent` 可独立还原原父版 |
| BW1101 | `bw1101-native-dw` | `bw1101-mm-full-store`。两者共用 FlagGems 源码，反向 dW 的区别在运行包 |
| 810E | `810e-clip-six` | 梯度裁剪和 LayerNorm 由训练入口接入 |
| S5000 | `s5000-dual80-ln` | `s5000-0e8` 可显式选择作固定块宽 MM 对照 |
| 910C | `910c-source-mm` | `910c-v16-hybrid-mm` 另锁定模型及原生混合路由 |

以 C550 为例，先准备源码，再核对预览中的 `operator_release.reference_status` 为 `verified`。入口自动使用[仓库参考锁](../../configs/operators/locks/README.md)。换机器时使用同一版 GraphCast 和本机路径。做独立版本对照时仍可用 `--write-operator-lock` 导出，再用 `--operator-lock` 回放。

```bash
bash scripts/prepare.sh train --platform c550 --flaggems-source-root runtimes/c550
bash scripts/train.sh --platform c550 --flaggems-source-root runtimes/c550 --dry-run
```

对海光，另执行下列命令还原配方对应的八步与覆盖采集工具。生成目录包含 `model/`、`profile_device_adapter.py` 和两份 worker bundle。运行时显式传 `--diagnostic-runtime runtimes/bw-workers`。替换为旧配方时同步切换运行包。容器内按包内 `candidate-plan.json` 绑定原模型与源码路径，按 `config.json` 核对厂商编译器、模型与同源缓存。原设备映射脚本亦有[固定源码](https://github.com/ZYX223/ai4s_graphcast/blob/9173eacf463224fb80b6e6a3b3652bc59bef7892/ai4s/graphcast/tools/reproduction/worker_sources/bw1101/profile_device_adapter.py)。

```bash
python3 tools/prepare_flaggems_runtime.py --training-profile bw1101-native-dw --destination runtimes/bw
python3 tools/prepare_flaggems_runtime.py --training-diagnostics bw1101-native-dw --destination runtimes/bw-workers
```

清单保存在 [训练源码索引](../../configs/operators/provenance/training_sources.json)、[S5000 默认 Matrix90 配置](../../configs/operators/policies/training/s5000_matrix90.json)和 [910C 默认配置](../../configs/operators/policies/training/910c_source_mm.json)。同一份上游文件可以在多个平台复用。更新算子时登记新的固定提交和完整运行时清单，使用新目录重建后再更新相应平台配方。运行期覆盖率需由前向、反向及优化器的设备记录计算。

### S5000 和 910C 的正式训练配方

从模型目录预览：

```bash
bash scripts/train.sh --platform s5000 --dry-run
bash scripts/train.sh --platform 910c --dry-run
```

两端共用[单卡 38 步课程](../../configs/workloads/training/single_device_formal38.json)。`platform_selection` 展示全局名单和适配器，`training_profile` 展示源码清单、实际需要导入的 MM/LN 文件校验值和缓存来源。S5000 默认选 Matrix90。旧版可显式选 `--recipe s5000-dual80-ln` 或 `--recipe s5000-0e8`。910C 默认复现 108 的 formal38 round1 `source-mm`。

训练预览的 `operator_release.public_sources` 给出官方基线、各例外文件及 Fork 完整提交。[S5000 配方](../../configs/workloads/training/s5000_matrix90.json)绑定已测矩阵路由及固定图索引复用；[910C 配方](../../configs/operators/policies/training/910c_source_mm.json)保留原训练来源记录。分平台的实际取件清单见[版本映射](../../configs/operators/sources.json)。

```bash
python tools/prepare_flaggems_runtime.py --training-profile s5000-matrix90 \
  --destination /path/to/new-s5000-source
```

910C 将 `--training-profile` 换成 `910c-source-mm`，并指定独立的输出目录。两个平台都只需准备一次源码。

实际运行使用已配置对应 Torch、设备运行时和编译器的容器。在机器 JSON 中填写 `flaggems_source_root`、`initial_checkpoint`、`corpus`、`stats_dir`。源码目录须包含原 `retest-source-manifest.json`。用 `--check-profile` 可单独核验所选配方的完整源码清单及配置和输入文件。历史计时都复制过已预热的编译缓存；对照该计时时，在机器 JSON 填 `cache_seed` 指向本平台原缓存。省略后将使用独立冷缓存。设备掩码按当前容器设置。

这两份配方只登记了从初始权重开始的 train 模式。推理使用独立的推理清单。

### 910C V16 混合矩阵路由

显式选择 `910c-v16-hybrid-mm` 可启用 V16。旧配方 `910c-source-mm` 可用于对照。V16 在三个 AddMM 签名和两个 MM 签名上使用昇腾原生 functional 实现，型号、形状、步长、偏移、数据类型及 AddMM 系数共同决定是否命中。其余矩阵调用继续使用固定的 FlagGems 实现。配方按单逻辑芯片 **182.565 TFLOP/s** 计算 MFU。

```bash
bash scripts/train.sh --platform 910c --recipe 910c-v16-hybrid-mm --mode short8 --dry-run
```

V16 的算子源码用 `--training-profile 910c-v16-hybrid-mm` 准备，模型和适配器用 `python3 tools/prepare_flaggems_runtime.py --training-diagnostics 910c-v16-hybrid-mm --destination runtimes/v16-workers` 准备。将生成目录传给 `--diagnostic-runtime`。该目录含已核对的 `adaptation/` 和 `model/`，对应 [V16 原始锁](https://github.com/ZYX223/ai4s_graphcast/blob/9173eacf463224fb80b6e6a3b3652bc59bef7892/ai4s/graphcast/tools/reproduction/worker_sources/910c-v16-hybrid-mm/adaptation/provenance/training/ascend-v16-hybrid-mm/source-lock.json)。首次核验可加 `--check-profile`，核对模型、算子、初始权重、统计量和训练数据。

```bash
bash scripts/train.sh --platform 910c --recipe 910c-v16-hybrid-mm --mode short8 \
  --diagnostic-runtime /work/v16-package --flaggems-source-root /work/v15-r3-runtime \
  --corpus /data/corpora/era5_2017-01-01_07_train.json --stats /data/stats \
  --pretrained-checkpoint /data/weights.pt --output-dir /runs/v16-short8
```

`short8` 执行 R1、R1、R1、R6、R6、R6、R12、R12 八次更新。结束后用 `python3 scripts/training/ascend_v16_short8_audit.py /runs/v16-short8 /data/h100-short8/sparse-window.json` 比较同一批样本的逐步记录，计算整条 loss 的相对 L1 差和各 R 的平均耗时。配对耗时离散度与 R6 拟合误差均在 5% 以内时给出预测 MFU。

独立采集使用 `--mode coverage` 和新的输出目录，先预热一次，再记录 R1 至 R12 各一次完整更新。每个 R 的分母取同平台同负载 Native 设备记录。分子仅计有设备证据的 FlagGems 算子种类，五组走原生的调用按原生归属。切换默认前须逐 R 确认覆盖率严格大于 80%。

该模式顺序采集 V16 和 Native 两组，Native 的输出保存在 `native-control/`。在原 torch_npu 2.10 环境中运行下面的审计命令。审计复用训练器已经导出的 msprof 设备数据库，在副本上关联框架调用，逐 R 给出分子、分母、未覆盖项和未归属的任务。

```bash
python3 scripts/training/ascend_v16_coverage.py /runs/v16-coverage \
  --export-db --report /runs/v16-coverage/coverage-audit.json
```

<a id="c550-c03e-统一入口"></a>

## C550 训练

日常使用 `--platform c550`，或在机器配置填 `"platform": "c550"`。入口按型号和模式从[平台索引](../../configs/platforms.json)选择当前配方。版本对照时可显式指定 `--recipe c550-c03e`。
[机器配置](../../configs/machine.example.json)提供本机输入路径，显式 CLI 路径优先。恢复时 `--resume-checkpoint` 优先于机器配置中的初始权重。

当前配方包含以下内容。

| 文件 | 职责 |
|---|---|
| `configs/workloads/training/c550_c03e.json` | MP1/DP1、B2/micro1、seed27、6/10/22课程、分块、驻留与checkpoint策略 |
| `configs/operators/policies/training/c550_c03e.json` | 原验收版本的来源、算子 YAML 及 SHA256、梯度裁剪依赖。换机取件使用[公开源码版本锁](../../configs/operators/sources.json) |
| [graphcast_training_full.yaml](../../configs/operators/policies/training/graphcast_training_full.yaml) | 维护完整训练清单的 36 个注册名及其顺序。入口按配方生成 worker 使用的逗号分隔名单 |
| [training_profile.py](training_profile.py) | 公共配方解析、参数和算子名单校验 |
| [c550.py](c550.py) | C550 的启动参数、缓存目录、输入与源码预检、梯度裁剪和恢复适配 |
| `src/graphcast_compat/training_clip_routing.py` | 与原验收 ClipRouting 字节相同的作用域适配；没有修改算子数学 |

统一入口通过 [共用适配器](../../src/graphcast_compat/training_adapters.py) 执行同一训练引擎。
适配器按照验收时的顺序安装：先 Clip，再 LayerNorm；正常返回或抛出异常时按相反顺序还原。
已有验证命令仍可调用 `scripts/validation/run_training_with_native_io.py`，该脚本转发到同一实现。
MM、AddMM、index_select 和 LayerNorm 的计算内核由锁定的 FlagGems 源树提供。

C550 的训练、八步短测和 CP36 恢复统一从 [src/c550_c03e](../../src/c550_c03e/) 加载
`backend.py`、`autoregressive_inference.py` 和 `operator_profile.py`。三份文件逐字节取自
验收提交 `0a07f098c723753e7748ee920fb8c98709399720`。启动时按原清单校验，工作进程
在首次导入模型时再次核对这三份源码；`--check-profile` 的 `pinned_model_modules` 列出路径和 SHA256。
其他受保护文件继续从原目录校验。推理及其他平台按各自入口加载共用模块。

先在已有兼容环境中准备算子源码，见 [工具说明](../../tools/README.md#c550-c03e-training-runtime)。
使用原 Linux Python3.12 / Torch2.10.0+metax3.8.1.0 / MACA3.8.1 环境及已核资产；
不会自动安装依赖。下面路径均为执行环境中可访问的路径：

```bash
# 仅预览：不读大数据、不加载 Torch、不创建输出、不启动训练。
bash scripts/train.sh --platform c550 --dry-run

# 只读 CPU 预检：完整 FlagGems/计算源码，以及初值、模型配置、corpus和stats。
bash scripts/train.sh --platform c550 \
  --flaggems-source-root /runtime/FlagGems-c03e \
  --corpus /data/corpora/era5_2017-01-01_07_train.json --stats /data/stats \
  --pretrained-checkpoint /data/weights.pt --check-profile

# 实际运行：资源健康/无驻留进程、容器映射与大数据身份已核实后才执行。
# 7 是示例：填写当前执行环境中已核对的可见设备编号，不可盲用宿主编号。
bash scripts/train.sh --platform c550 \
  --physical-devices 7 --flaggems-source-root /runtime/FlagGems-c03e \
  --corpus /data/corpora/era5_2017-01-01_07_train.json --stats /data/stats \
  --pretrained-checkpoint /data/weights.pt --output-dir /runs/c550-c03e-new
```

最后一条默认执行38次更新；加 `--max-updates 3` 只停止在第3次更新，
课程身份不变。**`--max-updates 8` 是前8步R1，不是八步稀疏短测。**
测 R1/R6/R12 用下方的 `--mode short8`。[独立复现入口](../../tools/c550_reproduction/README.md) 仍可从固定提交运行。

要独立核对配方，在提交 `0a07f098` 的 `ai4s/graphcast/` 目录中执行以下两步。
按复现说明填写 `settings.json`，其中的模型目录指向该冻结检出，job 路径须尚未存在。

```bash
python tools/c550_reproduction/reproduce.py prepare full38 --settings settings.json --job /tmp/c550-ref-job
(cd /tmp/c550-ref-job && python run_full38.py candidate --prepare-only)
```

第一步展开模板，第二步校验源码和输入并写出 `candidate-prepared-plan.json`，两步都不启动训练。
对照该文件和统一入口 dry-run 的 `engine_argv`、算子列表及源码清单 SHA。
原模板的停止步数为 3，最终计划使用 38 并关闭 profiler；逐项核对应使用最终计划。

与命名配置冲突的 batch、seed、分块、平台、精度和算子覆盖参数会报错，
而不是静默覆盖。普通入口仍允许显式实验配置。源码必须由 CLI 明确指定，
不采用环境中遗留的另一份 FlagGems。各次输出下有独立的
`cache/{flaggems,triton,xdg}`；本入口默认冷缓存，不能直接套用历史暖缓存MFU。
需要严格历史缓存/CPU依赖/设备门禁复现时继续使用专用复现入口。

### BW1101 普通 MM 写回版

在原海光 HIP 容器的机器设置文件填写 `"platform":"bw1101"`、`flaggems_source_root`、`corpus`、`stats_dir` 和 `initial_checkpoint`。`diagnostic_runtime` 指向已有的 `bw1101-mm-full-store-20261117` 目录，默认配方从其同级的 `bw1101-dw-native-route-20261123/model-test/runtime` 加载已验证的原生 dW 运行包。运行包单独放置时，用 `--diagnostic-runtime <本次配方的运行包目录>` 指定。其中保留了经过 SHA256 核对的计时与覆盖率工具、原模型挂载和同源缓存。该配方绑定物理 0 卡及其已核 PCI 映射。当前 bootstrap 还会校验源码目录的绝对路径，容器中的挂载须与封存计划的 `new_source` 相同。

```bash
bash scripts/train.sh --settings machine.json --output-dir runs/bw-train-01 --dry-run
bash scripts/train.sh --settings machine.json --mode short8 --output-dir runs/bw-time-01 --dry-run
bash scripts/train.sh --settings machine.json --mode coverage --output-dir runs/bw-coverage-01 --dry-run
bash scripts/train.sh --settings machine.json --recipe bw1101-mm-full-store --mode short8 --dry-run
```

各模式分别需要新输出目录，可加 `--dry-run` 看配置，或加 `--check-profile` 只核对算子、模型、运行时和输入。统一入口生成单卡 batch 2 的训练参数，经对照后交给封存的海光数值实现。运行前在宿主检查进程、KFD 映射、显存与健康状态。

默认 `train` 使用原 6/10/22 课程，单卡 batch 2，连续更新 38 步，按原间隔 3 步保存检查点，最终权重写到 `run/final_checkpoint.pt`。三种模式绑定同一写回源码，完整训练和八步计时复用同源缓存。默认配方只把一阶 `AddmmBackward0` 中 M=512、N=1536、K=327660 或 131072 且满足已核布局与 TF32 条件的权重梯度乘法切到原生 MM，退出记录两组实际命中数。其余 MM 和 AddMM 沿用原写回版。三种模式均可显式传 `--recipe bw1101-mm-full-store` 复现旧版。

`short8` 在 R1、R6 和 R12 各取两个计时点。默认原生 dW 配方固定 8 步，离散度超限时预测不通过。旧写回版在第 7、8 步 R12 耗时离散度超过 5% 时允许第 9 步。通过曲线检查后在 `prediction.json` 查看 `conditional_h100_ratio_pct`。海光峰值暂按 170.3936 TFLOP/s，正式 MFU 仍需连续 38 步实测。

`coverage` 从同一初始权重单独执行一次预热和 R1 至 R12 各一次完整更新。退出后用原生设备轨迹和同口径 Native 分母核对实际覆盖，每个 R 都要求严格超过 80%。采集所得耗时不参与预测。

### C550 八步短测

在模型目录中预览当前训练入口的采样计划：

```bash
bash scripts/train.sh --settings machine.json --mode short8 \
  --output-dir runs/c550-short8-01 --dry-run
```

`machine.json` 的字段见 [示例](../../configs/machine.example.json)。
实际运行前，按原流程核实训练数据身份、容器、资源占用及设备映射；选择已核对的一张卡后去掉 `--dry-run`。
每次使用新的输出目录。统一入口沿用当前配方的独立冷缓存；对比历史暖缓存时需注明差异。

采样器只加载一次初值，执行 R1×3、R6×3、R12×2。R1 取第 2、3 步，R6 取第 5、6 步。
若第 7、8 步端到端耗时的差值除以两步均值超过 5%，追加一次 R12，改取第 8、9 步。
模型训练使用当前共用的 Clip、LayerNorm 适配器，采样规则与预测公式直接复用独立复现工具。

输出目录中，`launch-plan.json` 记录启动参数和采样预算，`sparse-window.json` 保存实际各步数据，
`prediction.json` 的 `curve_gate_passed`、`conditional_mfu_pct` 和
`conditional_h100_ratio_pct` 分别给出预测是否可用、预测 MFU 和相对 H100 的百分比。
预测未过门槛时两个条件指标为空。算子覆盖率需要单独的前反向及长 R 派发记录，正式 MFU 来自连续 38 步实测。

新训练与八步短测的 CPU 预检核对 corpus 清单；ERA5 数据本体沿用有效部署收据和 stat 核对。它不查询GPU占用，也不代替健康/PCI映射门禁。
新入口的 `clip-routes.json` 记录关键导入及作用域内调用，`layernorm-routing.json`
记录 LN 适配；两者不是全训练覆盖审计。实际规范化算子种类覆盖必须 **>80%**，
且包括反向与长R。dry-run/注册成功均保持 `coverage=unverified`、`training_mfu=null`。

### C550 从已验收 CP36 换目录恢复

在机器配置中将 `corpus`、`stats_dir`、`flaggems_source_root` 指向新位置。模型 YAML 默认取当前代码目录中的验收配置，也可用 `--config` 指定相同内容的新位置。检查点的 `.sha256` 文件须与检查点同目录，文件名为 `<检查点文件名>.sha256`。以下命令只核验本地文件：

```bash
bash scripts/train.sh --settings machine.json \
  --config /new/config/model.yaml --resume-checkpoint /new/checkpoints/step_00000036.pt \
  --check-profile
```

对于 SHA-256 为 `211b19a8…13935f` 的旧 CP36，预检逐字节校验模型配置、训练清单、三份统计量及清单指向的 ERA5 分片（约 5.9 GB）。移动数据目录时保留清单里的相对布局。算子配置和 FlagGems 源码也按验收版本校验。恢复命令显示 `--init-mode checkpoint`，由 `--resume-training-checkpoint` 加载完整训练状态。正式恢复沿用原训练参数、精度、优化器、采样游标和 RNG 校验；其他检查点继续使用自己的恢复合同。

CPU 预检和参数对照覆盖源码与启动配置。复现历史 MFU、CP36 恢复或 CP38 验证时，
按[独立复现说明](../../tools/c550_reproduction/README.md)使用固定 `0a07f098` 的 144 文件模型树。

## 顶层入口迁移

`scripts/train.sh` 现在进入正式训练，不再默认运行三步 SGD。
该顶层入口会拒绝旧 `STEPS/LR/OPTIMIZER/DEVICES/TRAIN_SCOPE`、旧 chunk/输出变量，
以及旧后端和 FlagGems 来源选择变量，防止旧环境被忽略后误跑新配方。
先清除这些旧变量，再使用明确的 CLI：

- `STEPS`：正式入口用 `--max-updates` 限制绝对 optimizer step；不等同于旧 SGD 配方。
- 旧 `DEVICES` 环境变量改用 `--physical-devices` 选择设备；单卡训练在进程内使用逻辑设备 0。
- FlagGems：用 `--platform/--backend/--flaggems-config/--flaggems-ops/--flaggems-variant`，
  不再通过顶层旧入口的 `GRAPHCAST_BACKEND/GRAPHCAST_FLAGOS_MODE` 等变量选择。
- `LR/OPTIMIZER/TRAIN_SCOPE`：不自动迁移；正式配方为完整模型、调度学习率和 AdamW。
  需要原行为时显式运行 `scripts/training/legacy/train_mp.sh`。

`PYTHON_BIN`、`GRAPHCAST_PLATFORM` 和厂商设备可见性变量继续支持。
`FLAGGEMS_RUNTIME_DEST` 和 `GRAPHCAST_FLAGGEMS_SOURCE_ROOT` 也继续传递：
前者选择 official/internal 的已准备运行库目录；后者显式选择源码，沿用现有 backend
优先于 variant 的规则，并在实际运行时记录为 custom。两者不是旧训练配方选项。
直接调用公开 Python 入口也应使用 CLI 选择配方和后端；不要沿用旧 Shell 配置。

日常单卡命令见上方[训练入口示例](#c550-训练)。

2026-09-09 在冻结源码 `ffd34d532cf27d3319e18b1a93b0418167b15d25` 上完成
910C 四逻辑设备 MP4/DP1 短测：完整模型、FP32 storage/HF32 请求、global
batch2/micro1、seed27、6/10/22 schedule 停在第3次更新。Native/FlagGems
均正常完成并保存 checkpoint，梯度有限、无 OOM；单设备最大分配显存分别
47.3426/52.5519 GiB。完整区间 loss 比值差异0.0010006925%，配方/起始状态/
数据/运行库证据可比，低于5%门槛。第三步两组 loss 均上升至约12.217，
因此这只是配对流程正确性短测，不是收敛、12-lead、MP2/DP2、多平台或天气
技能验收；未计算正式 MFU，也未把注册数当作实际调用覆盖。
训练 YAML 的6个选中接口注册成功且无跳过；本次未另跑调用观察器。
独立证据目录标识为 `gct9-0lraxY`，含冻结清单、原始 metrics/start sidecar、
checkpoint checksum、进程退出记录和 `diagnosis/loss.json`；数据和权重不入库。

`--platform` 支持具体型号 `h100/c550/bw1101/810e/s5000/910c`，也兼容原平台名 `metax/hygon/thead/mthreads/ascend910c`。
NPU/MUSA 可由 `--device-type` 推断；CUDA 兼容的海光、沐曦、平头哥须显式
指定 platform，避免被标成 H100。可设置 `GRAPHCAST_PLATFORM`。
`--devices` 为从 0 连续的逻辑卡号；`--physical-devices` 或厂商 visibility
变量选择物理卡。Hygon 用 `HIP_VISIBLE_DEVICES`，MUSA 用
`MUSA_VISIBLE_DEVICES`，Ascend 用 `ASCEND_RT_VISIBLE_DEVICES`；
所有 rank 必须看到完整卡组。运行环境须已安装匹配的厂商 Torch/工具链；
launcher 不修改环境安装、不同步源码、不选择部署目录。Shell 支持 `PYTHON_BIN`。

平台内存配置以 pinned source launcher 为基础。MP4 保留 manual gradient sync，
MP2 默认 DDP；DDP accumulation 把 forward/backward 包在 `no_sync`，
最后一个 micro batch 才同步，没有第二次手动梯度平均。MUSA 多设备反向
保留源串行执行；Ascend 默认 `ASCEND_LAUNCH_BLOCKING=1`。
Ascend MP4/DP1 使用 mesh split16、逐消息步 checkpoint、reentrant outer checkpoint；
不再在反向重算时同时保留16步的 chunk 输入。MP4/DP2 保留原 stage 策略。
MP2 使用源 README 验证示例的 split8、step、non_reentrant，并保留显式 CLI
覆盖。此 MP2 设置复用不代表本次已做 MP2 设备验收。chunk、stage placement、
prefetch/cache 和 checkpoint 开关见公开 `--help`；完整 source-native 参数见：

```bash
python scripts/training/run_official_epoch_training.py --help
```

### 六平台统一单卡配置

以下是早期单卡执行配置。H100 和 810E 当前使用上方链接的 38 步配置，其他型号的分块和缓存见各自配方。

- 外层 rollout checkpoint：`reentrant`，单步预测也启用。
- Mesh：16 个消息步均在同一设备，逐消息步 checkpoint。
- 完整 Grid→Mesh / Mesh→Grid stage checkpoint 均启用；内部 chunk 的
  checkpoint 仍为 `non_reentrant`，不是把所有 checkpoint 都改成 reentrant。
- edge / mesh edge chunk 均为 8192，grid node chunk 为 4096，loss chunk 为 65536。
- `gradient_sync=manual`；DP1 无跨 rank 梯度平均，仍按 global/micro batch 累积。
- 保持 FP32 storage 和 TF32/HF32 请求，默认拼接投影；不启用 BF16 或推理投影分解。

先检查 H100 Native 单卡短测配置（不启动训练）：

```bash
bash scripts/train.sh --platform h100 --max-updates 3 --dry-run
```

其它平台只需将 `--platform` 换为 `ascend910c/hygon/mthreads/metax/thead`。
实际运行时去掉 `--dry-run` 并提供 corpus、stats、checkpoint 和独立输出目录；
选择物理卡用 `--physical-devices`。`--backend flaggems` 仍使用既有训练 YAML，
不意味着训练算子已全部接管。显式 CLI 覆盖仍优先，例如
`--rollout-checkpoint-implementation non_reentrant`；当前项目拒绝
`--gradient-sync ddp` 与 `reentrant` 外层组合，不会静默更改 checkpoint 策略。

此配置来自冻结实验 `training-mp1-20260913-A9I4Ie`：910C 单逻辑 NPU、完整
25km 模型、global2/micro1、单步预测、3 次更新（其中2次非零学习率）。
Native/FlagGems 峰值已分配显存分别为 38.2293/42.5583 GiB，配对完整区间
loss 比值差异为 0.0049423%，通过现有 5% 短测门槛。冻结实验源码和证据保持原样；
本次只是将同一单卡策略接入六平台入口，其它五平台尚未做单卡设备验收。
不能据此宣称 global16、12-lead、收敛或训练后天气技能已经通过。

训练 edge chunk 的 checkpoint 包含原始边编码（首步）、节点 gather、跨设备
拷贝、cat 和 edge MLP；保存的是原始/上一消息步的边视图与共享节点引用，
不再保存大 cat 输入。该边界统一用于 chunked Grid→Mesh、Mesh 和 Mesh→Grid。
共享聚合 buffer 的 `index_add_` 留在 checkpoint 外，重算不会重复累加；多步
Mesh 的残差边状态仍保留。参数、FP32 storage、TF32/HF32 开关、FlagGems
调用路径和推理模型不变。`--mesh-checkpoint-granularity stage` 只覆盖 Mesh
的分组策略，不关闭上述 chunk 边界；此次未加入投影分解或其它模型优化。

2026-09-10 显存对照：910C、完整25km模型、FP32 storage/HF32请求、MP4/DP1、
global batch2/micro1、seed27，同一6/10/22 schedule停在第3次更新。
以下是每个逻辑设备的峰值已分配显存（GiB）；各设备峰值不一定同时发生，不能相加
推算单卡所需显存。分配历史无截断，重建峰值与四设备运行时计数逐一吻合。

| 方案 | 设备0 | 设备1 | 设备2 | 设备3 |
|---|---:|---:|---:|---:|
| Native 旧边界 | 3.5042 | 46.6715 | 21.6843 | 47.3426 |
| Native 仅逐消息步 checkpoint | 3.5042 | 15.1122 | 21.6843 | 47.3078 |
| Native 仅完整 edge chunk checkpoint | 3.5042 | 25.3305 | 21.6843 | 22.2530 |
| Native 两项组合 | 3.5042 | 13.6122 | 21.6843 | 22.2530 |
| FlagGems 两项组合 | 3.5042 | 13.7552 | 21.8067 | 25.7471 |

Native最高峰减少53.00%；FlagGems对比9月9日原配置52.5519 GiB减少51.01%。
同配置的完整chunk边界对照loss诊断差异0.00071094%，逐消息步配置下边界对照
差异0.00947797%；最终FlagGems/Native配对为0.00696260%，均通过现有5%门槛。
FlagGems源码树摘要与先前冻结版本一致，原6个接口注册、无跳过；未另采集调用覆盖，
不能把注册数等同于前/反向实际接管数。证据标识为
`training-memory-attribution-20260910-gMfZ3v`，含原始分配快照、阶段计数、冻结源码、
训练metrics和诊断JSON。此轮是显存/正确性短测，包含冷编译和观察器开销，不报正式
性能/MFU；尚未验收global batch16、12-lead、MP2、其它平台或训练后天气技能。

source-native 入口仍有 manifest schedule/HRES/validation/profiler 选项，调用时
自行设置 `GRAPHCAST_ACCELERATOR_TYPE`、`GRAPHCAST_BACKEND`、
`GRAPHCAST_PLATFORM_LABEL` 和设备可见性；DP1/DP2 均需 torchrun 提供进程组环境。
推荐使用公开 adapter 来应用平台策略。单独运行 source-native runner 默认 Native；
FlagGems 模式通过 `GRAPHCAST_FLAGOS_MODE=flaggems` 选择，其余仍使用
target `GRAPHCAST_FLAGGEMS_CONFIG/OPS/VARIANT` 变量和 training YAML。

公开入口采用 6/10/22 课程，三个阶段的学习率依次为 0→1e-3、1e-3→0 和 3e-7。R2 至 R12 各执行两次更新。`--max-updates` 只停止前缀，不改 schedule digest。
每次 optimizer update 从当前 rollout 可用 trajectory 中按 seed/update 有放回
抽样；不沿用旧引擎每 epoch 无放回顺序。完整 BPTT、变量/纬度/气压权重、
AdamW 和 global norm clip32、CPU prefetch/cache 均保留源实现。

旧 raw tensor state_dict 与 source `model_state/metadata` envelope 均可通过
`--pretrained-checkpoint` 做模型初始化，优化器和 sampler 从新 run 开始。
exact resume 需要 source schema3 checkpoint 和 checksum sidecar，保留 source
recipe/topology/路径 contract 校验；旧引擎 optimizer checkpoint 不作 exact resume。
源 contract 记录路径，并不对同路径数据/stats 的全部内容重新建立哈希；
不要把它描述为可移动路径或任意数据改动检测。checkpoint 文件和状态有完整性校验。
prefix stop 写 `checkpoints/step_XXXXXXXX.pt`；`final_checkpoint.pt` 在完成 recipe
时写出。日志为 `metrics/segment_XXXXXXXX.jsonl`；恢复创建下一个无重叠 segment，
最终化会重写该 segment，保留 source 格式。

恢复的 replacement identity 只包含稳定的 backend/op/version 策略，不包含
rank 卡号或进程录制路径。完整运行时证据和 cache 实测状态保存在
`processes/from_XXXXXXXX/rank_R/runtime.json`；immutable run_config 仅记录
cache 预算，重开数据产生的新预加载/校验耗时不会阻断恢复。
source-native validation 请求分变量/逐 lead loss；普通训练仍关闭这些诊断。

FlagGems 唯一 op 策略仍是 target training YAML，公开 config/ops/variant 参数
转发给现有 backend；training bridge 将 `layer_norm` 映射为实际注册名
`native_layer_norm`，验证所有选中 op 的注册证据，缺失则失败。
Native 不导入 FlagGems。metadata 保留 runtime profile/versions、注册名和导出函数
来源；注册和导出来源不等于实际 forward/backward 调用覆盖。

每次训练在 update 计时之前保存 `metrics/segment_XXXXXXXX.start.json`，
与同名 JSONL 绑定。它记录实际每 rank 参数/优化器指纹、数据 shard 的有序
内容哈希、三份 stats 和模型 config 哈希、source resume contract、变量权重、
内存/缓存策略及实际后端和精度。哈希会增加启动 I/O；不要在配对运行期间
修改数据。元数据不参与 source checkpoint 的 immutable resume identity。
恢复使用新 sidecar，旧段不会被覆盖；source 收尾重写 JSONL 不会丢失元数据。

```bash
python scripts/training/diagnose_training_loss.py /runs/flaggems \
  --baseline /runs/native --start-step 1 --end-step 3 \
  --output-json /runs/paired-loss.json
```

输入可以是 run 目录、metrics 目录或单个 segment JSONL；单文件自动读取
同名 `.start.json`。旧 start/update JSONL 和显式 metadata CSV 仍可读。
独立 reader 仅需 Python 标准库。必须提供完整区间，不能只比较历史交集；
每 update 的有放回 global/local 样本顺序、权重和时间来源必须一致。
正式对照取 `--start-step 1 --end-step 38`。参考使用已冻结的 H100 Native TF32 原始 segment 和起始清单，脚本校验两者 SHA-256。逐步计算 `100*abs(candidate-H100)/abs(H100)`，38 步等权平均 ≤5% 通过。两端同为零计 0%，参考为零而候选非零则该步差为无穷大。P95 取最近秩，同时列出最大值、步号和超限步数。较短区间只作诊断。
例如 reference `[2,4]`、candidate `[2.1,4.2]` 为 5% 通过，`[2.2,4.4]`
为 10% 失败。退出码 0=合格，1=合格配方但 loss 超阈值，2=不可比/证据缺失/
无效输入。Native reference 必须有禁用替换的实际 runtime 证据。
配对恢复段也必须有相同实际起始参数/优化器；分别演化后存在微小状态差异的
Native/FlagGems 恢复轨迹会保守拒绝，不推断共同 lineage 来放宽该条件。

调用观察是单独的实验，不能用于性能计时。先用公开入口 `--dry-run` 获取
完全相同的平台 environment 和 engine_argv，再在独立目录下替换启动目标：

```bash
# 导出 dry-run 中的 environment，包括训练 YAML/variant 与设备可见性。
# 以下值举例对应 Ascend；其他平台使用其实际 dry-run 值。
export GRAPHCAST_FLAGOS_MODE=flaggems GRAPHCAST_BACKEND=ascend
export GRAPHCAST_ACCELERATOR_TYPE=npu
python -m torch.distributed.run --standalone --nproc-per-node 1 \
  scripts/validation/trace_training_flaggems.py --trace-dir /runs/calls -- \
  <dry-run 的 engine_argv；使用新的 run-dir/save-checkpoint>
```

wrapper 通过 runpy 执行唯一 canonical runner，不建立新训练循环。
`FLAGOS_REPLACE=1` 单独设置不够；缺少 target FlagGems/backend 环境会失败。
`rank_R.jsonl` 按真实 AdamW update 保存 logger/function/device/source 路径和
logged function calls；启动调用标为 initialization 且 update=null，
forward、backward、checkpoint recompute、optimizer、unscoped 分开。
仅统计发出 GEMS 日志的函数，既不是 kernel 数，也不是全算子覆盖证明。
未完成的 optimizer update 不会产生已完成 update 证据。

loss 比较始终返回 `weather_skill=not_evaluated`。评估 trained checkpoint 的
天气能力，需要另行固定验证数据、lead、变量和统计口径，比较该 checkpoint
对应的输出；固定 pretrained 权重的推理参考不能直接当成已训练权重的数值
等价目标。历史 small-1deg JAX CSV 不作为默认 reference。本次不执行长天气评估。

性能计时默认不启用 profiler；`--profile-hotspots` 为独立诊断实验。
线性 FLOPs/recompute 估算沿用源定义，并不是完整算子 FLOPs。
默认 peak=0（unknown），MFU 为 null；显式正数必须提供 `--peak-tflops-source`，
来源字符串本身不是峰值已验证的证明。不默认使用 engineering peak，不声称天气技能。
`mfu_sys` 分母是明确给定的设备总峰值乘 compute wall time；`mfu_e2e` 使用
包含数据处理的端到端时间，`hfu_sys` 分子还计入估算的 recompute FLOPs。
profiler 的 kernel-busy 分母仅供另一次观测实验，不能与无 profiler 的计时混用。

## Mesh 投影分解实验（默认关闭）

`--mesh-edge-input-projection factorized --mesh-checkpoint-granularity step`
只改变 Mesh 边 MLP 的第一层：原权重按 edge/sender/receiver 切片，节点先投影，
各 edge chunk gather 后与边投影相加，bias 只加一次，再执行原 SiLU/Linear/LayerNorm。
Grid→Mesh、Mesh→Grid、参数键、优化器和 FlagGems 库不变；不是低秩近似。
节点投影仅在当前消息步内复用，不跨步或 optimizer update 缓存。chunk/stage
checkpoint 保留；推荐逐消息步 checkpoint，否则整段重算可能同时保留多步投影。
分解会改变浮点累加顺序，需要重新比较梯度和训练 loss，不能保证逐位一致。
forward/recompute 线性 FLOPs 按分解后的执行计算，仍不是完整算子 FLOPs。
启用状态写入恢复契约，exact resume 禁止切换；旧 checkpoint 未记录该字段时
视为 concatenated。需要切换实验时用同一 pretrained 权重重新初始化配对训练。

四卡 Native/FlagGems 显存、同数据 loss 对照及无观察器计时证据保存在
`training-mesh-factorized-20260910-QGE0NH` 实验目录；不据单块 cat 的容量推算
整卡峰值下降，不据此宣称两卡或单卡训练已经可用。

910C MP4/DP1、global=2/micro=1、单 lead 三次更新的 allocator 对照：
Native Mesh 卡峰值从 13.6122 增至 13.9247 GiB（约 +320 MiB），四卡中最高单卡
均为 22.2530 GiB。分解新增的节点投影/反向中间量未带来峰值收益，因此不默认启用。
Native 分解/拼接受控 A/B 的 loss 比值为 0.004218%；项目严格配方比较器仍返回
incomparable_training，仅有 source_recipe 的投影开关不同，实验另行审计了其余
起始状态、数据、采样/更新契约相同，没有修改诊断门槛或原始元数据。
同为分解路径的 FlagGems/Native 正式 loss 配对通过，差异 0.005933%，仍不代表
长训练收敛或天气技巧验收。
另外各跑五次无观察器更新，排除第一次后，Native compute 均值为
16.6429 → 16.1176 s/update（耗时 -3.16%），含数据处理的 E2E 为
16.6766 → 16.1512 s/update；两版最高单卡仍为 22.2530 GiB。
这是各一次运行、四个稳态样本的初步结果，不是多轮正式性能验收。
五次更新的受控 loss A/B 差异为 0.012074%。

## 历史探针

旧单卡、DDP、MP 测试及其环境变量说明已移至 [legacy/README.md](legacy/README.md)。
它们不属于正式训练验收路径；旧 Shell 路径仅作带提示的兼容转发。
`quickstart train` 仍执行旧 SGD 探针，不会自动转换成正式 AdamW 配方。
