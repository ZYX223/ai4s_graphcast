# FlagGems 准备与平台优化

H100 使用 Native。其他五个平台的训练、推理和覆盖率采集共用 [ZYX223/FlagGems 的固定提交](https://github.com/ZYX223/FlagGems/tree/b4edff38d8369dcb1d71cfc62ed94cadcc123f65)。[sources.json](sources.json) 记录完整提交、源码包 SHA-256、官方基础文件和 Fork 改动。模型目录只保留配方、注册适配与路由。

## 获取与加载

在 `ai4s/GraphCast` 下执行。首次准备需要 Git、Python 和网络，导出路径须可写。任务使用只读挂载时，在宿主机完成导出后按[平台指南](../../docs/environments.md)挂载。离线导出要求本地 Git 仓库已包含锁定提交。

```bash
# 在线导出。machine.json 中的 flaggems_source_root 指向目标目录。
bash scripts/prepare.sh train --settings machine.json

# 或从本地 Fork 离线导出
bash scripts/prepare.sh train --settings machine.json --offline --reproduction-repo /path/to/FlagGems

# 从推理入口复查同一份导出
bash scripts/prepare.sh infer --settings machine.json
```

已有目录只做校验。入口将导出目录的 `src` 加到当前进程的模块搜索路径，无需全局安装 FlagGems。预览中确认 `operator_release.source_verification` 为 `verified`，并查看 `operator_release.public_sources` 的提交和摘要。`pending` 表示尚未校验。换版本时新建导出目录，并同步更新十项训推引用及来源摘要。

## 查看算子和路由

[公共策略](policies/standard.json) 定义算子分组、文件映射和融合入口。各型号的策略同时包含训练及推理差异。模型决定何时调用和哪些输入走原生路径，FlagGems 提供计算内核。预览的注册清单只用于检查配置，实际命中由设备轨迹判定。

```bash
bash scripts/train.sh --settings machine.json --dry-run | jq '.platform_selection.operators'
bash scripts/infer.sh --settings machine.json --dry-run | jq '.platform_selection.operators.fusions'
```

| 策略 | 训练 | 推理 |
| --- | --- | --- |
| [C550](policies/c550.json) | Cat、SiLU 同时输出原值和最近偶数舍入副本。反向复用 dY，四组权重梯度走原生 | MetaX AddMM 和 IndexAdd，保留基础节点更新 |
| [BW1101](policies/bw1101.json) | 保留前 15 层 Mesh 激活，复用舍入结果，特定 Grid 权重梯度走原生 | XF32、AddMM + SiLU、双 Gather 融合和节点归一化残差 |
| [810E](policies/810e.json) | 复用激活、权重和 dY 舍入副本，使用平台 LayerNorm 前向 | 通用 LayerNorm 前向，按预报时效解码 |
| [S5000](policies/s5000.json) | Matrix90 混合路由、舍入复用和批量范数 | TF32 AddMM、四项 SiLU 投影融合、静态索引和节点归一化残差 |
| [910C](policies/910c.json) | HF32、分组累加、Mesh 投影和 Grid 混合路由 | 分组 AddMM、AddMM + SiLU、Add + Add + SiLU、节点归一化残差、二维反馈乘法 |

S5000 推理启用 `silu_addmm`、`add_add_silu_addmm`、`addmm_silu_addmm` 和 `gather_gather_add_silu_addmm`。节点上的 `post_layer_norm_residual` 单独配置。

五平台训练在 Mesh 中拆分边和两端节点的投影，完整边块可调用 `gather_gather_add`。C550 和 810E 还注册 `ge`、`lt`、`neg` 及七个 Foreach 重载。查询某个算子的来源时，结合 `ops`、`scoped_ops`、`fusions` 和平台原生路由查看。

## 海光 XF32

为训练和推理挂载同一份 hyhal 和两份 XF32 编译器补丁。先按[平台环境](../../docs/environments.md)生成 BW1101 的 `train-env.json`，将 `XF` 设为补丁所在目录。下列 Bash 命令校验文件并构造挂载参数。

```bash
jq -r '.sha256 | to_entries[] | "\(.value)  \(.key)"' train-env.json | (cd "$XF" && sha256sum -c -)
xf_mounts=()
while read -r file; do
  target=$(jq -er --arg file "$file" '.mounts[$file]' train-env.json)
  xf_mounts+=(-v "$XF/$file:$target:ro")
done < <(jq -r '.sha256 | keys[]' train-env.json)
```

把 `"${xf_mounts[@]}"` 加入容器启动参数。推理入口为 hipBLASLt 设置 `HIPBLASLT_ALLOW_TF32=1`。在分配设备后的容器中确认 Triton 也能接受 TF32 请求。

```bash
python3 - <<'PY'
from triton.compiler.compiler import make_backend
from triton.runtime import driver
target = driver.active.get_current_target()
assert "tf32" in make_backend(target).parse_options({}).allowed_dot_input_precisions
PY
```
