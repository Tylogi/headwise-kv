# 方法机制

[English](./method.md) | [中文](./method.zh-CN.md) | [文档索引](./README.zh-CN.md)

## 逐头缓存窗口

Qwen3.6-27B 有 16 个全注意力层，从零开始编号为 `3, 7, …, 63`。每层有四个 KV 头。[SeqCalib](./calibration.zh-CN.md) 为每个头选择一个窗口，得到 64 个设置。循环层沿用模型原有的状态。

在 `QWEN35_PER_KV_WINDOWS_BY_LAYER` 中，`7:8192,0,16384,0` 表示第 7 层的头 0 和头 2 分别保留最近 8K 和 16K 个位置，头 1 和头 3 保留完整历史。运行时在预填充前分配缓存，让各查询头组读取对应 KV 头，再合并输出，进入门控与投影。

## KV 留存率

在长度为 `C` 的上下文中，完整历史头计入 `C` 个位置，窗口头计入 `min(window, C)` 个位置。将总和除以 `64 × C` 即可得到 27B 的 KV 留存率。在 128K 上下文下，[下游评测配置](../experiments/profiles/27b/quality.env)为 68.95%，[系统测试配置](../experiments/profiles/27b/systems.env)为 69.92%。

## 运行时实现

- [启动器](../experiments/runtime.py)选择模型、缓存策略和基线参数。
- [缓存分配](../src_runtime/llama.cpp-9a532ae-kvmemfix/src/llama-kv-cache-iswa.cpp)根据 KV 头和窗口大小对层分组。
- [注意力计算图](../src_runtime/llama.cpp-9a532ae-kvmemfix/src/llama-graph.cpp)准备掩码与注意力输入。
- [基线策略](../src_runtime/llama.cpp-9a532ae-kvmemfix/src/qwen35-kv-policy.cpp)和[运行时集成](../src_runtime/llama.cpp-9a532ae-kvmemfix/src/qwen35-kv-baseline.cpp)实现了[实验指南](../experiments/README.md#policies-and-methods)中的各项对比方法。
