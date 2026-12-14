# Runtime patch

The [bundled runtime](../src_runtime/llama.cpp-9a532ae-kvmemfix/) includes the changes in [qwen35_per_head_swa_ggml.patch](./qwen35_per_head_swa_ggml.patch). Build it directly with `experiments/build.sh`.

The patch upgrades the runtime shipped in **HeadWiseKV commit `35ebf11`**. To apply it to a fresh export of that version, run the following from the repository root.

```bash
runtime=src_runtime/llama.cpp-9a532ae-kvmemfix
work=$(mktemp -d)
git archive "35ebf11:$runtime" | tar -x -C "$work"
patch_file="$PWD/patches/qwen35_per_head_swa_ggml.patch"
(
  cd "$work"
  git apply --check "$patch_file"
  git apply "$patch_file"
)
```

For maintenance, stage the runtime changes and run `bash patches/refresh.sh`. The script applies the generated diff in a temporary directory, compares each tracked runtime file byte for byte, and updates the focused copies under [src_patched](../src_patched/llama.cpp/src/).
