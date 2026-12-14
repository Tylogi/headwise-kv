# Sequential calibration

[English](./calibration.md) | [中文](./calibration.zh-CN.md)

SeqCalib visits full-attention layers in forward order. The lower layers already use their selected windows when the current layer receives its input. This carries the effect of earlier choices into each new comparison.

For each KV head, compare the pre-gate attention outputs for a candidate window and full history. Average cosine similarity over sampled positions and the query heads that share this KV head.

```text
S_hat[l,h](w | a_<l) = mean_{t,q in G[l,h]} cos(o[l,q,t]^(w), o[l,q,t]^(full))
a_hat[l,h] = argmin_w storage[l,h](w)  subject to  S_hat[l,h](w | a_hat_<l) >= tau
```

At τ = 0.995 the default Qwen run tests 8K, 16K and 32K in order and takes the first window meeting the threshold. If all three scores fall below τ, the head retains full history. The resulting policy determines KV retention.

## Calibrate Qwen3.6-27B

After [building the runtime](../experiments/README.md), run from `experiments/` with `MODEL27` set to the GGUF path. The sampled path evaluates the candidate windows on the device. The reference path reconstructs attention from Q, K and V.

```bash
./calibrate.sh qwen36-27b "$MODEL27" runs/seq27 .995
./calibrate.sh qwen36-27b "$MODEL27" runs/seq27-64k .995 --add-64k
CALIBRATION_MODE=reference ./calibrate.sh qwen36-27b "$MODEL27" runs/ref27 .995
```

The [sampled calibrator](../experiments/calibration/sampled.py) writes `chosen.json`, `block_results.json` and a deployable `policy.env`. Run `uv run python calibration/replay.py` to recover the six [27B allocations](../experiments/data/allocation_27b.csv) in Appendix Table 2, including the separate run with a 64K candidate.

## Select a policy under a budget

Run the same calibration protocol at each τ. The [selector](../experiments/calibration/select_budget_policy.py) chooses the feasible run with the highest minimum head score. Ties favor lower retention, then earlier input order.

```bash
./calibrate.sh qwen36-27b "$MODEL27" runs/seq27-099 .99
uv run python calibration/select_budget_policy.py --budget .70 \
  --run-dir runs/seq27-099 --run-dir runs/seq27 --out runs/budget.json
```
