# 源码与许可

GraphCast 模型目录采用仓库的 [Apache-2.0 许可](../../../LICENSE)。第三方代码保留原有版权声明与许可证。模型代码、配套算子、预训练权重和气象数据分别获取。

| 内容 | 来源与改动 |
| --- | --- |
| 上游数据处理与损失 | [Google DeepMind GraphCast](https://github.com/google-deepmind/graphcast/tree/08cf73625c9d12bd9aaa038868bcb2fe488f2a22) 的 `data_utils.py`、`losses.py`、`xarray_tree.py` 保存在 [src/third_party/weathernext](../src/third_party/weathernext/)，附[许可证](../src/third_party/weathernext/LICENSE)和[提交记录](../src/third_party/weathernext/UPSTREAM_COMMIT) |
| 训练模型与数据 | 继承项目训练基线 `flagos-adaptation-lab/flagos-graphcast-adaptation@b7667b42da708db86010fe2d962e5fd0363ffa0a`。本目录已包含数据窗口、采样、模型、优化器与重算适配。训练时用 [NumPy 太阳辐射实现](../src/graphcast_compat/official_solar.py) 和 [接口适配](../src/graphcast/solar_radiation.py) |
| 网格 | [顶点来源和摘要](../src/graphcast_compat/assets/README.md) 固定网格顶点，避免不同主机的浮点差异改变图连接 |
| 算子 | [外置 FlagGems](../configs/operators/README.md)，按完整 Git 提交导出。模型侧的平台适配随本目录提供 |
| 精度诊断 | [训练 loss 对照](../scripts/training/diagnose_training_loss.py) 源于项目诊断包 `diagnose_training_loss.py`，原始 SHA-256 为 `117d635c1e9732aeb6852110fba8def994acc6647a485f3dd487a98545ea52be`。现按冻结的 H100 v2 逐步对齐，并单列平台优化差异 |
| 调用观察 | [训练调用记录](../scripts/validation/trace_training_flaggems.py) 基于项目脚本，原始 SHA-256 为 `778f456afa029da52a78859bed87f3509a8ef3b1d0bed210185855726f0f40af`。覆盖率采用独立设备轨迹 |

H100 推理参考绑定[共享预测和计时代码的文件摘要](../scripts/inference/rollout_sources.py)。[本目录的格式配置](../ruff.toml) 保留与参考绑定的 13 份 Python 文件及第三方源码原文。[回归检查](../tests/test_shared_platforms.py) 比较当前 H100 指纹与校准记录。若修改这些文件，须重建对应参考及校验清单。
