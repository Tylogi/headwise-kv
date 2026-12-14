<p align="center">
  <img src="./docs/figures/tylogi-ai-lab-mark.svg" width="72" alt="Tylogi AI Lab">
</p>

<h1 align="center">HeadWiseKV</h1>

<p align="center">
  <strong>Budgeted Per-KV-Head Residency for Hybrid Long-Context LLMs</strong><br>
  AAAI 2027 · Main Track
</p>

<p align="center">
  <a href="./README.md">English</a> · 简体中文 ·
  <a href="https://arxiv.org/abs/2609.02029" title="HeadWiseKV: Budgeted Per-KV-Head Residency for Hybrid Long-Context LLMs">论文</a> ·
  <a href="#启动推理服务">快速开始</a> ·
  <a href="./experiments/README.md">实验指南</a> ·
  <a href="./README.md#citation">引用信息</a>
</p>

HeadWiseKV 能减少混合架构语言模型的 KV 缓存占用，无需重新训练。在全局注意力层中，部分 KV 头保留完整历史，其余头只保留最近的 token。[SeqCalib](./docs/calibration.zh-CN.md) 按前向计算顺序逐层选择窗口。校准当前层时，前面的层已使用各自选定的窗口。llama.cpp 运行时在预填充前按这些窗口分配物理缓存。

<p align="center">
  <a href="./docs/figures/fig2-overview.svg">
    <img src="./docs/figures/fig2-overview.svg" width="100%" alt="HeadWiseKV 的工作流程，从 SeqCalib 逐头选择窗口到运行时分配物理 KV 缓存">
  </a><br>
  <strong>图 2</strong>　SeqCalib 为每个 KV 头选择达到相似度阈值的最短窗口，图中示例选中了 16K。
</p>

Qwen3.6-27B（Q4_K_M）处理 112K 上下文时，HeadWiseKV 的采样峰值显存比 Full-KV **低 8.59%**，预填充吞吐从 **1,275 tokens/s 提升至 1,818 tokens/s**。[9B 和 27B 的测试](./experiments/data/systems.csv)均使用单张 RTX 4090 D。

<p align="center">
  <a href="./docs/figures/fig3-qwen36-27b.svg">
    <img src="./docs/figures/fig3-qwen36-27b.svg" width="100%" alt="六种方法在 Qwen3.6-27B 上的峰值显存、预填充吞吐和解码吞吐随上下文长度的变化">
  </a><br>
  <strong>图 3</strong>　HeadWiseKV 的预填充吞吐在 32K 时首次超过 Full-KV，在 112K 时领先 42.6%。
</p>

## 启动推理服务

在 Linux 上安装 CMake、C++17 编译器、CUDA 工具链和 `uv`。按[模型清单](./experiments/profiles/models.json)准备 Qwen3.5-9B 的 GGUF 权重，将 `MODEL` 指向本地文件。

```bash
cd experiments
uv sync --frozen
./build.sh
MODEL=/path/to/Qwen3.5-9B-Q4_K_M.gguf
uv run --frozen python runtime.py --model 9b --gguf "$MODEL" \
  --method headwise --profile quality
```

服务地址为 `http://127.0.0.1:8080/v1`。将 `--method` 改为 `full_kv` 即可运行 Full-KV 基线。要对比六种方法的吞吐与显存占用，请按[系统实验指南](./experiments/README.md#throughput-and-memory)运行 `systems.py`。

## 代码与实验

| 内容 | 位置 |
| --- | --- |
| HeadWiseKV、Full-KV、StreamingLLM、投影版 DuoAttention、AdaKV、HeadKV-R2 | [启动参数](./experiments/runtime.py) · [llama.cpp 源码](./src_runtime/llama.cpp-9a532ae-kvmemfix/) |
| Qwen3.5-9B、Qwen3.6-27B、Qwen3.6-35B-A3B、Gemma 4 31B | [模型配置](./experiments/profiles/) · [顺序校准](./experiments/calibration/) |
| RULER、LoCoMo、LongMemEval-S 和 τ²-Bench 计分 | [质量评测](./experiments/README.md#quality-evaluation) |
| 吞吐、显存、分配消融和校准敏感性 | [实验结果与离线复算](./experiments/README.md#results) |
| 源码更新与测试 | [运行时补丁](./patches/README.md) · [测试脚本](./experiments/test.sh) |
| 安装与推理 | [快速开始](./docs/quickstart.zh-CN.md) · [技术文档](./docs/README.zh-CN.md) |
