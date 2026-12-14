# Method

[English](./method.md) | [中文](./method.zh-CN.md) | [Documentation Index](./README.md)

## Per-head cache windows

Qwen3.6-27B has 16 full-attention layers at zero-based indices `3, 7, …, 63`. Each layer has four KV heads. [SeqCalib](./calibration.md) selects one window per head, producing 64 settings. The recurrent layers retain their native state.

In `QWEN35_PER_KV_WINDOWS_BY_LAYER`, the entry `7:8192,0,16384,0` gives layer 7 an 8K window on head 0 and a 16K window on head 2. Heads 1 and 3 keep full history. The runtime allocates the caches before prefill, routes each query group to its KV head and combines the outputs before gating and projection.

## KV retention

At context length `C`, a full head contributes `C` positions and a windowed head contributes `min(window, C)`. Divide the sum by `64 × C`. At 128K, the [27B quality profile](../experiments/profiles/27b/quality.env) retains 68.95% and the [systems profile](../experiments/profiles/27b/systems.env) retains 69.92%.

## Runtime implementation

- [Launcher](../experiments/runtime.py) selects the model, cache policy and baseline settings.
- [Cache allocation](../src_runtime/llama.cpp-9a532ae-kvmemfix/src/llama-kv-cache-iswa.cpp) groups layers by KV head and window size.
- [Attention graph](../src_runtime/llama.cpp-9a532ae-kvmemfix/src/llama-graph.cpp) prepares masks and attention inputs.
- [Baseline policies](../src_runtime/llama.cpp-9a532ae-kvmemfix/src/qwen35-kv-policy.cpp) and [runtime integration](../src_runtime/llama.cpp-9a532ae-kvmemfix/src/qwen35-kv-baseline.cpp) implement the comparison methods described in the [experiment guide](../experiments/README.md#policies-and-methods).
