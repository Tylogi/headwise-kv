# 顺序校准

[English](./calibration.md) | [中文](./calibration.zh-CN.md)

SeqCalib 按前向计算的顺序访问全注意力层。校准当前层时，前面各层已经使用选好的窗口，因此当前层的输入包含了之前分配决策的影响。

对每个 KV 头，比较候选窗口与完整历史下门控前的注意力输出，在采样位置和共享该 KV 头的查询头上取余弦相似度均值。

```text
S_hat[l,h](w | a_<l) = mean_{t,q in G[l,h]} cos(o[l,q,t]^(w), o[l,q,t]^(full))
a_hat[l,h] = argmin_w storage[l,h](w)  subject to  S_hat[l,h](w | a_hat_<l) >= tau
```

Qwen 默认以 τ = 0.995 为阈值，按 8K、16K 和 32K 的顺序选择首个达标的窗口。若三个分数均低于 τ，该头保留完整历史。各头的选择共同决定 KV 留存率。

## 校准 Qwen3.6-27B

按[实验指南](../experiments/README.md)编译后，在 `experiments/` 目录下把 `MODEL27` 设为 GGUF 路径。采样模式在设备上计算候选窗口输出，参考模式用 Q、K、V 重建注意力。

```bash
./calibrate.sh qwen36-27b "$MODEL27" runs/seq27 .995
./calibrate.sh qwen36-27b "$MODEL27" runs/seq27-64k .995 --add-64k
CALIBRATION_MODE=reference ./calibrate.sh qwen36-27b "$MODEL27" runs/ref27 .995
```

[采样校准脚本](../experiments/calibration/sampled.py)生成 `chosen.json`、`block_results.json` 和可直接加载的 `policy.env`。运行 `uv run python calibration/replay.py` 可离线重建附录表 2 的[六种 27B 分配方案](../experiments/data/allocation_27b.csv)，其中 64K 候选窗口使用单独一轮校准的分数。

## 按预算选取配置

在相同校准条件下分别运行多个 τ。[筛选脚本](../experiments/calibration/select_budget_policy.py)从满足预算的方案中选取最低头分数最高的方案。分数相同时，先比较留存率，留存率更低的优先，再按输入顺序选择。

```bash
./calibrate.sh qwen36-27b "$MODEL27" runs/seq27-099 .99
uv run python calibration/select_budget_policy.py --budget .70 \
  --run-dir runs/seq27-099 --run-dir runs/seq27 --out runs/budget.json
```
