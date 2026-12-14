# Reproducibility

[English](./reproducibility.md) | [中文](./reproducibility.zh-CN.md) | [Documentation Index](./README.md)

For quality evaluation, [start the server](./quickstart.md) with the target model and method. The [throughput and memory tests](../experiments/README.md#throughput-and-memory) start a fresh server for each run.

## Replay the paper measurements

From the repository root, aggregate the 9B and 27B measurements and reconstruct all six 27B allocations on CPU. The [results index](../experiments/README.md#results) links each file to its paper table or figure.

```bash
cd experiments
uv sync --frozen
uv run python systems.py summarize
uv run python calibration/replay.py
```

Use the [model manifest](../experiments/profiles/models.json) to match GGUF revisions and checksums for a new run. The [quality evaluation guide](../experiments/README.md#quality-evaluation) lists the dataset paths, server options and scoring commands.

## Record the environment

### Linux CUDA

```bash
date -Is
uname -a
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvcc --version
sha256sum /path/to/model.gguf
```

### macOS Metal

```bash
sw_vers
system_profiler SPHardwareDataType
system_profiler SPDisplaysDataType
shasum -a 256 /path/to/model.gguf
```

### Windows CUDA

```powershell
Get-ComputerInfo
nvidia-smi
nvcc --version
Get-FileHash D:\models\Qwen3.6-27B-Q4_K_M.gguf
```
