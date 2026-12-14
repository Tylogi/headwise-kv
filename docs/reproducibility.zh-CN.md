# 复现说明

[English](./reproducibility.md) | [中文](./reproducibility.zh-CN.md) | [文档索引](./README.zh-CN.md)

做质量评测时，先按目标模型和方法[启动推理服务](./quickstart.zh-CN.md)。[吞吐与显存测试](../experiments/README.md#throughput-and-memory)会在每轮测量时自动启动新服务。

## 复现论文中的实测结果

从仓库根目录执行下面的命令，即可在 CPU 上汇总 9B 和 27B 的逐次测量，并重建六种 27B 分配方案。[实验结果索引](../experiments/README.md#results)列出各数据文件对应的论文图表。

```bash
cd experiments
uv sync --frozen
uv run python systems.py summarize
uv run python calibration/replay.py
```

重新测量时按[模型清单](../experiments/profiles/models.json)核对 GGUF 版本和校验值。[质量评测指南](../experiments/README.md#quality-evaluation)列出了数据集路径、服务参数和计分命令。

## 记录实验环境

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
