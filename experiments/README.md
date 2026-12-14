# HeadWiseKV experiments

Run the commands below from `experiments/`. The [model manifest](profiles/models.json) gives the repository, revision, file size and SHA-256 for each Q4_K_M GGUF. Keep weights and benchmark datasets outside Git.

```bash
uv sync --frozen
./build.sh
export MODEL9=/path/to/Qwen3.5-9B-Q4_K_M.gguf
export MODEL27=/path/to/Qwen3.6-27B-Q4_K_M.gguf
mkdir -p runs
```

The build uses CMake and the CUDA toolkit. `JOBS` sets build parallelism. With a separate build directory, set `BUILD_DIR` for `build.sh` and `test.sh`, pass `--server` to the launchers and set `GDN_BINARY` for calibration.

## Results

| Paper location | Data | Contents |
| --- | --- | --- |
| Figure 3 and Appendix Figure 1 | [RTX 4090 D measurements](data/systems.csv) | 126 launches on 9B and 108 on 27B, including out-of-memory outcomes |
| Table 2, Airline and Retail | [τ²-Bench](data/tau2_27b.csv) | Task, trial and success counts for 3,608 episodes on 27B |
| Appendix Table 1, peak VRAM | [9B runs at 128K](data/systems.csv) | Three peaks each for Full-KV, four baselines and HeadWiseKV at τ = 0.995 |
| Appendix Table 2 | [Allocation results](data/allocation_27b.csv) · [Candidate scores](data/ablation_scores.csv) | Six policies evaluated on 1,200 RULER items and 1,540 LoCoMo questions each |
| Appendix Table 3 | [27B windows](profiles/27b/quality.env) · [9B windows](profiles/9b/systems.env) | One row per global layer and four entries per row |
| Appendix Table 4 | [RTX 3090 and RTX 5090](data/hardware_128k.csv) | Median peak memory and pooled throughput at 128K over three runs |
| Appendix Table 5 | [9B calibration sensitivity](data/calibration_9b.csv) | Reviewed LongMemEval-S accuracy and KV retention for four corpora and three lengths |

The cross-GPU runs use the two window maps in Appendix Table 3, a 130,943-token prompt and 128 generated tokens. The RTX 4090 D sweep uses the systems profiles below. In τ²-Bench, the run suffixes `baseline` and `headwisekv` denote Full-KV and HeadWiseKV.

### Offline analysis

```bash
uv run python systems.py summarize > runs/throughput.csv
uv run --group plots python plot.py --model 9b --out runs/9b.pdf
uv run --group plots python plot.py --model 27b --out runs/27b.pdf
uv run python calibration/replay.py --out runs/allocations
```

The plots show successful points. Replay writes the uniform 90,368-token policy and selects windows for the other five policies at τ = 0.995. The 64K experiment uses its own scores at every layer because each choice affects the inputs to subsequent layers.

## Policies and methods

A window of `0` keeps the full history. The other entries give the number of most recent positions to keep. All profiles use zero-based layer IDs. The table gives HeadWiseKV retention at a 128K reference context.

| Model | RULER and LoCoMo | RTX 4090 D sweep | LongMemEval-S |
| --- | --- | --- | --- |
| Qwen3.5-9B | [58.01%](profiles/9b/quality.env) | [53.71%](profiles/9b/systems.env) | [53.71%](profiles/9b/systems.env) |
| Qwen3.6-27B | [68.95%](profiles/27b/quality.env) | [69.92%](profiles/27b/systems.env) | — |
| Qwen3.6-35B-A3B | [74.38%](profiles/35b/quality.env) | — | — |

The [Gemma 4 31B profile](profiles/31b/quality.env) specifies windows for its ten global layers. Native sliding-window layers keep their original settings.

| `--method` | Cache allocation |
| --- | --- |
| `full_kv` | Full history in the configurable layers |
| `headwise` | Per-head windows selected by SeqCalib |
| `streamingllm` | Four sink tokens and a rolling suffix |
| `duoattention` | Projected retrieval and streaming roles, with a shared mask for homogeneous query groups |
| `adakv` | Adaptive allocation with a 32-token observation window, pooling kernel 7 and α = 0.2 |
| `headkv_r2` | Query-head scores, an 8-token observation window, pooling kernel 7 and β = 1.1 |

[Runtime configuration](runtime.py) selects the policy, score file, physical cache and mask options together. Use `--dry-run` to inspect the command and the resolved DuoAttention profile. The [9B](profiles/9b/duo_systems.json) and [27B](profiles/27b/duo_systems.json) throughput presets assign full history to 15 of 32 and 42 of 64 KV heads, respectively. The 27B DuoAttention preset runs with `--profile systems`.

At 128K, the 9B HeadKV-R2 budget is 70,400 positions per KV head (53.71%). Each group has four query heads, with a base allocation of 17,600 positions each. HeadKV-R2 redistributes the budget by head score. The runtime stores the union of selected positions within each group.

## Throughput and memory

```bash
uv run python systems.py plan --model 27b
uv run python systems.py run --model 9b --gguf "$MODEL9" --gpu 0 --out runs/9b
uv run python systems.py run --model 27b --gguf "$MODEL27" --gpu 0 --out runs/27b
uv run python systems.py summarize runs/27b/systems.csv
uv run --group plots python plot.py --model 27b --csv runs/27b/systems.csv --out runs/new-27b.pdf
```

Use an idle GPU with `nvidia-smi`. Each run verifies the model, starts a fresh server on loopback and issues a single greedy completion with seed 42. The launcher checks the slot size, token counts, prompt cache, stop reason and method activation. Each run directory contains the server log, launch settings, GPU memory samples and generated token IDs. Choose a new output directory for each sweep.

The common grid is 8, 16, 32, 64, 96, 112 and 128K. On 27B, StreamingLLM starts at 96K and DuoAttention starts at 32K. The launcher alternates Full-KV and HeadWiseKV order across lengths and repetitions on 27B.

The server uses F16 K/V, FlashAttention, full offload, batch 2,048 and microbatch 512. At nominal length `C`, the 9B prompt has `C − 129` tokens and the 27B prompt has `C − 128`. Each request generates 128 tokens. The first token uses prefill logits, leaving 127 timed decode steps.

For each phase the summary divides total timed tokens by total seconds across three runs. Peak memory is the median of three device-wide peaks, sampled every 200 ms for 9B and 100 ms for 27B. A point where every repetition runs out of memory is labeled `oom`. A combination of success and OOM is labeled `mixed`.

For a short run, pass `--methods full_kv headwise --lengths 8 --repeats 1` and summarize with `--repeats 1`. To check the two reported 27B capacity boundaries, use adjacent points on the 1K grid.

```bash
uv run python systems.py run --model 27b --gguf "$MODEL27" --methods full_kv \
  --lengths 114 115 --out runs/capacity-full
uv run python systems.py run --model 27b --gguf "$MODEL27" --methods headwise \
  --lengths 161 162 --out runs/capacity-headwise
```

## Calibration

```bash
./calibrate.sh qwen35-9b "$MODEL9" runs/seq9 .995
./calibrate.sh qwen36-27b "$MODEL27" runs/seq27 .995
for arm in binary per_layer independent; do
  ./calibrate.sh qwen36-27b "$MODEL27" "runs/$arm" .995 --arm "$arm"
done
./calibrate.sh qwen36-27b "$MODEL27" runs/seq27-64k .995 --add-64k
CALIBRATION_MODE=reference ./calibrate.sh qwen35-9b "$MODEL9" runs/reference9 .995
```

The default Qwen path runs candidate attention on the device and samples 256 positions from the final quarter of the 128K [WikiText-103 excerpt](../data/calibration/NOTICE.txt) with seed 20260708. Each layer emits its full-history and windowed outputs at the same positions. Set `CALIBRATION_TEXT` to change the text and pass `--ctx` and `--eval-start` to change the interval.

For dense Qwen models, `CALIBRATION_MODE=reference` reconstructs attention from captured Q, K and V tensors. It checks a sample of full-window outputs against the recorded reference before selecting candidate windows. The default minimum cosine for this check is 0.99.

The transfer presets are `qwen36-35b` and `gemma4-31b`. Gemma uses seed 20260723 and the reference path. Its launcher reads the GGUF metadata and counts tokens with the bundled tokenizer.

Use `--policy runs/seq27/policy.env` with `runtime.py --method headwise` to serve a sampled allocation. To select a policy from several threshold runs, repeat `--run-dir` for each run.

```bash
uv run python calibration/select_budget_policy.py --budget .70 \
  --run-dir runs/seq27 --out runs/budget.json
```

### HeadKV-R2 scores

The packaged [9B](profiles/9b/headkv_scores.json) and [27B](profiles/27b/headkv_scores.json) scores are in layer-major query-head order. To regenerate them, start a calibration server, then run the second command from another shell in the same directory. The haystack directory contains `part0/*.txt`, `part1/*.txt` and two records in `needles.jsonl` with fields `needle`, `real_needle`, `question` and `answer`.

```bash
uv run python runtime.py --model 27b --method full_kv --gguf "$MODEL27" \
  --headkv-control "$PWD/runs/headkv.control"
uv run python ../src_runtime/llama.cpp-9a532ae-kvmemfix/scripts/headkv_r2_calibration.py \
  --base-url http://127.0.0.1:8080 --control-path "$PWD/runs/headkv.control" \
  --work-dir "$PWD/runs/headkv" --haystack-dir "$HAYSTACK" --layers 65 --heads 24
```

For 9B use `--layers 32 --heads 16` and a 9B server. Load the new scores with `--method headkv_r2 --headkv-scores runs/headkv/headkv_scores.json`.

## Quality evaluation

Start a server with the matching model and method. Run the evaluation commands in a second terminal from `experiments/`. The examples use one output directory per model and method. Set `DATA` to your benchmark directory. Only the judge commands use `OPENROUTER_API_KEY` and send examples and generated answers to the configured judge.

```bash
uv run python runtime.py --model 27b --gguf "$MODEL27" --method headwise --profile quality
```

### RULER

Use the [NVIDIA RULER](https://github.com/NVIDIA/RULER) environment at commit `38da79d79519ef87aa46ae804f838e1eab7f86d7`. Run its data preparation for `PaulGrahamEssays.json`. The generator takes that environment's Python executable, the checkout, the local tokenizer directory and the output directory. The Qwen3.6 tokenizer revision is `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`.

```bash
./quality/generate_ruler.sh "$RULER_PYTHON" "$RULER_SOURCE" "$TOKENIZER_DIR" "$DATA/ruler"
out=runs/27b-headwise
./quality.sh ruler --base-url http://127.0.0.1:8080/v1 --model 27b --method headwise \
  --data-root "$DATA/ruler" --out-jsonl "$out/ruler.jsonl" --summary-json "$out/ruler-summary.json"
```

The retrieval matrix has five tasks, six lengths and 40 questions per cell. The runner uses seed 42 and case-insensitive substring scoring. For 27B AdaKV and HeadKV-R2, start the server separately for each length with `--budget-k 4`, `8`, `16`, `32`, `64` or `128` and pass the corresponding token count to `--only-context`. At each length the launcher computes the mean per-head budget of the quality policy.

### LoCoMo

Use `locomo10.json` from [LoCoMo](https://github.com/snap-research/locomo). The runner covers 1,540 questions in categories 1–4. Use the [evidence prompt](quality/LOCOMO_EVIDENCE_JUDGE_PROMPT.md) with `deepseek/deepseek-chat`.

```bash
out=runs/27b-headwise
./quality.sh locomo-generate --base-url http://127.0.0.1:8080/v1 --model 27b --method headwise \
  --dataset-path "$DATA/locomo10.json" --out-jsonl "$out/answers.jsonl" --summary-json "$out/answer-summary.json"
./quality.sh locomo-judge --dataset-path "$DATA/locomo10.json" --answer-shard "$out/answers.jsonl" \
  --out-jsonl "$out/judgments.jsonl" --summary-json "$out/judge-summary.json" --contract-json "$out/judge-contract.json"
```

For 27B StreamingLLM, launch the server with `--slot-dir runs/slots`. First check that restoring the conversation prefix produces the same answer. Then add `--slot-prefix-cache --prefix-smoke-report runs/prefix.json` to `locomo-generate` with the matching method and a fresh output path.

```bash
./quality.sh locomo-prefix-smoke --base-url http://127.0.0.1:8080/v1 --model 27b \
  --dataset-path "$DATA/locomo10.json" --snapshot-filename smoke.bin --out runs/prefix.json
```

### LongMemEval-S

Start the 9B server with the LongMemEval-S profile. It uses the 53.71% HeadWiseKV window map from Appendix Table 3 and reserves 8,192 decode positions for the baselines.

```bash
uv run python runtime.py --model 9b --gguf "$MODEL9" --method headwise --profile longmemeval
```

In a second terminal, run generation and automatic judging. The [protocol](quality/longmemeval_protocol.py) checks the 500-question [LongMemEval](https://github.com/xiaowu0162/LongMemEval) input and limits each prompt to 122,880 tokens. The judge is `deepseek/deepseek-v4-pro`. Appendix Table 5 reports accuracy after AI-assisted semantic review. In the [review summary](data/calibration_9b.csv), `unresolved_kept` counts cases that retained the original judgment.

```bash
out=runs/9b-headwise
./quality.sh longmemeval-generate --base-url http://127.0.0.1:8080 --model 9b \
  --dataset "$DATA/longmemeval_s_cleaned.json" --output "$out/answers.json"
./quality.sh longmemeval-judge --dataset "$DATA/longmemeval_s_cleaned.json" \
  --answers "$out/answers.json" --output "$out/judgments.json"
```

### τ²-Bench

Run the [τ²-Bench framework](https://github.com/sierra-research/tau2-bench) with the local model's OpenAI-compatible endpoint and the [agent, user and assertion settings](quality/tau2_config.json). The experiment uses seed 300, a 200-step limit, and a 10-error limit. Use 50 Airline tasks and 114 Retail tasks. StreamingLLM and DuoAttention use three trials per task and the other methods use four. The scorer verifies every task and trial pair and computes mean binary reward over all episodes.

```bash
./quality.sh tau2-summary "$DATA"/tau2/*/{airline,retail}.json > runs/tau2.csv
```

## Tests

```bash
uv run python -m pytest -q
BUILD_DIR="$PWD/runs/cpu" ./build.sh -DGGML_CUDA=OFF
BUILD_DIR="$PWD/runs/cpu" ./test.sh
```

The CPU suite generates a four-block Qwen fixture in a temporary directory. It exercises every method, checks physical cache activation and streamed token counts, tests calibration across microbatches and compares optimized attention masks byte for byte with reference outputs.
