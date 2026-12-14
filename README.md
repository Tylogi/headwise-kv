<p align="center">
  <img src="./docs/figures/tylogi-ai-lab-mark.svg" width="72" alt="Tylogi AI Lab">
</p>

<h1 align="center">HeadWiseKV</h1>

<p align="center">
  <strong>Budgeted Per-KV-Head Residency for Hybrid Long-Context LLMs</strong><br>
  AAAI 2027 · Main Track
</p>

<p align="center">
  English · <a href="./README.zh-CN.md">简体中文</a> ·
  <a href="https://arxiv.org/abs/2609.02029" title="HeadWiseKV: Budgeted Per-KV-Head Residency for Hybrid Long-Context LLMs">Paper</a> ·
  <a href="#start-a-server">Quickstart</a> ·
  <a href="./experiments/README.md">Experiments</a> ·
  <a href="#citation">Citation</a>
</p>

HeadWiseKV shrinks the KV cache of hybrid language models without retraining. In global attention layers, each KV head keeps either the full history or a window of recent tokens. [SeqCalib](./docs/calibration.md) selects windows one layer at a time, with earlier layers already using their chosen windows. The patched llama.cpp runtime allocates the cache before prefill.

<p align="center">
  <a href="./docs/figures/fig2-overview.svg">
    <img src="./docs/figures/fig2-overview.svg" width="100%" alt="HeadWiseKV workflow from per-head window selection with SeqCalib to physical KV cache allocation">
  </a><br>
  <strong>Figure 2.</strong> SeqCalib selects the shortest window that meets the similarity threshold (16K in this example).
</p>

On Qwen3.6-27B (Q4_K_M) at 112K tokens, HeadWiseKV reduced sampled peak GPU memory by **8.59%** relative to Full-KV. Prefill throughput rose from **1,275 to 1,818 tokens/s**. We [tested both 9B and 27B](./experiments/data/systems.csv) on a single RTX 4090 D.

<p align="center">
  <a href="./docs/figures/fig3-qwen36-27b.svg">
    <img src="./docs/figures/fig3-qwen36-27b.svg" width="100%" alt="Peak GPU memory, prefill throughput and decode throughput for six methods on Qwen3.6-27B across context lengths">
  </a><br>
  <strong>Figure 3.</strong> HeadWiseKV first exceeds Full-KV in prefill throughput at 32K. The gain reaches 42.6% at 112K.
</p>

## Start a server

On Linux, install CMake, a C++17 compiler, the CUDA toolkit and `uv`. Set `MODEL` to the local Qwen3.5-9B GGUF file listed in the [model manifest](./experiments/profiles/models.json).

```bash
cd experiments
uv sync --frozen
./build.sh
MODEL=/path/to/Qwen3.5-9B-Q4_K_M.gguf
uv run --frozen python runtime.py --model 9b --gguf "$MODEL" \
  --method headwise --profile quality
```

The server listens on `http://127.0.0.1:8080/v1`. Use `--method full_kv` for the Full-KV baseline. To benchmark all six methods, run `systems.py` as shown in the [throughput and memory guide](./experiments/README.md#throughput-and-memory).

## Code and experiments

| Component | Entry point |
| --- | --- |
| HeadWiseKV, Full-KV, StreamingLLM, projected DuoAttention, AdaKV and HeadKV-R2 | [Server configuration](./experiments/runtime.py) · [llama.cpp runtime](./src_runtime/llama.cpp-9a532ae-kvmemfix/) |
| Qwen3.5-9B, Qwen3.6-27B, Qwen3.6-35B-A3B and Gemma 4 31B | [Model profiles](./experiments/profiles/) · [SeqCalib](./experiments/calibration/) |
| RULER, LoCoMo, LongMemEval-S and τ²-Bench scoring | [Quality evaluation](./experiments/README.md#quality-evaluation) |
| Throughput, memory, allocation ablations and calibration sensitivity | [Results and offline analysis](./experiments/README.md#results) |
| Build and source updates | [Runtime patch](./patches/README.md) · [Tests](./experiments/test.sh) |
| Installation and inference | [Quickstart](./docs/quickstart.md) · [Documentation](./docs/README.md) |

## Citation

```bibtex
@inproceedings{xie2027headwisekv,
  title = {{HeadWiseKV: Budgeted Per-KV-Head Residency for Hybrid Long-Context LLMs}},
  author = {Xie, Renjie and Yang, Juncheng and Hu, Aoting and Zhang, Mingxi and
            Wu, Liyao and Hong, Zheheng and Xu, Wei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
