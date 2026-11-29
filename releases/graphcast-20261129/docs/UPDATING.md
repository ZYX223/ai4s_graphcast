# 版本和材料

本周日期版为 `graphcast-20261129`。同周迭代沿用该名、更新 release.json SHA。11 月 14 日 baseline 独立保留。源码、配置、FFI 与 Triton 源码在 release；新运行材料在交付根目录的 `data/runtime/operational-bw1100/`。其中 `linear-20261129` 是两条路径共享的形状专用内核与 FFI 库，`training-20261129` 是训练专用内核、JAX/AOT、FlagTree 缓存与校验依据。已有模型、输入、环境和冻结 H100 参考按 [材料清单](../material-paths.txt) 复用。

固定执行使用每次独立的 work，材料按 [artifacts.lock.json](../configs/artifacts.lock.json) 验证。收件人复制 release 及所选平台的材料，保留交付目录层级；训练用的缓存含编译产物，仅使用本版经校验的来源。实验源码来源、哈希和整理边界见 [origins.json](../configs/runtime/bw1100_replay/origins.json)。历史验证结果对应其运行版本。仅 BW1100 本地已整理此日期版本。
