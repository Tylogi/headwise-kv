# 启动 HeadWiseKV 推理服务

[English](./quickstart.md) · [中文](./quickstart.zh-CN.md) · [文档索引](./README.zh-CN.md)

按[模型清单](../experiments/profiles/models.json)准备 Qwen3.5-9B Q4_K_M 的 GGUF 文件。安装 `uv` 和 CMake 后，从仓库根目录进入实验目录并安装锁定版本的依赖。

```bash
cd experiments
uv sync --frozen
```

## Linux 和 macOS

Linux 需要 C++17 编译器和 CUDA 工具链。macOS 使用 Xcode 命令行工具和 Metal。按平台选择一条编译命令。

```bash
# Linux CUDA
./build.sh

# macOS Metal
./build.sh -DGGML_CUDA=OFF -DGGML_METAL=ON
```

设置 GGUF 文件路径并启动服务。

```bash
MODEL=/path/to/Qwen3.5-9B-Q4_K_M.gguf
uv run --frozen python runtime.py --model 9b --gguf "$MODEL" --method headwise --profile quality
```

## Windows

安装 Visual Studio 2022 C++ 工具和 CUDA 工具链，在 Developer PowerShell 中进入 `experiments/`，执行以下命令。

```powershell
cmake -S ../src_runtime/llama.cpp-9a532ae-kvmemfix -B runs/windows `
  -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF
cmake --build runs/windows --config Release --target llama-server --parallel 4
$model = 'D:\models\Qwen3.5-9B-Q4_K_M.gguf'
uv run --frozen python runtime.py --server runs/windows/bin/Release/llama-server.exe `
  --model 9b --gguf "$model" --method headwise --profile quality
```

## 验证服务

打开[模型列表](http://127.0.0.1:8080/v1/models)，确认模型别名为 `9b`。在 Linux 或 macOS 上，可以另开终端发送一条简短的对话请求。

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"9b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32,"temperature":0}'
```

[启动器](../experiments/runtime.py)自动加载 [9B 质量评测配置](../experiments/profiles/9b/quality.env)。将 `--method` 设为 `full_kv` 可运行全缓存对照。吞吐与显存测量见[系统实验指南](../experiments/README.md#throughput-and-memory)。
