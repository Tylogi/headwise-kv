# Start a HeadWiseKV server

[English](./quickstart.md) · [中文](./quickstart.zh-CN.md) · [Documentation](./README.md)

Use the Qwen3.5-9B Q4_K_M GGUF listed in the [model manifest](../experiments/profiles/models.json). Install `uv` and CMake. From the repository root, enter the experiment directory and install the pinned dependencies.

```bash
cd experiments
uv sync --frozen
```

## Linux and macOS

On Linux, use a C++17 compiler and the CUDA toolkit. On macOS, use the Xcode Command Line Tools and Metal. Run the build command for your platform.

```bash
# Linux with CUDA
./build.sh

# macOS with Metal
./build.sh -DGGML_CUDA=OFF -DGGML_METAL=ON
```

Set the path to your GGUF file and start the server.

```bash
MODEL=/path/to/Qwen3.5-9B-Q4_K_M.gguf
uv run --frozen python runtime.py --model 9b --gguf "$MODEL" --method headwise --profile quality
```

## Windows

Use Developer PowerShell with Visual Studio 2022 C++ tools and the CUDA toolkit. Run these commands from `experiments/`.

```powershell
cmake -S ../src_runtime/llama.cpp-9a532ae-kvmemfix -B runs/windows `
  -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF
cmake --build runs/windows --config Release --target llama-server --parallel 4
$model = 'D:\models\Qwen3.5-9B-Q4_K_M.gguf'
uv run --frozen python runtime.py --server runs/windows/bin/Release/llama-server.exe `
  --model 9b --gguf "$model" --method headwise --profile quality
```

## Check the server

Open [the model list](http://127.0.0.1:8080/v1/models) and check for the alias `9b`. On Linux or macOS, you can send a short request from a second terminal.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"9b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32,"temperature":0}'
```

The [launcher](../experiments/runtime.py) loads the [9B quality profile](../experiments/profiles/9b/quality.env) automatically. Use `--method full_kv` for the full-cache comparison. For the throughput sweep, follow the [systems guide](../experiments/README.md#throughput-and-memory).
