"""Reconstruct the 27B allocation ablations from measured per-head cosine scores."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from sampled import ARMS, choose, matrix

ROOT = Path(__file__).resolve().parents[1]
LAYERS = range(3, 64, 4)
HEADS = {"0", "1", "2", "3"}
WINDOWS = {"8192", "16384", "32768"}
CANDIDATES = {arm: WINDOWS for arm in ARMS}
CANDIDATES["binary"] = {"8192"}
CANDIDATES["seqcalib_64k"] = WINDOWS | {"65536"}


def replay(path):
    stats = defaultdict(lambda: defaultdict(dict))
    with path.open() as f:
        for row in csv.DictReader(f):
            key = row["arm"], int(row["layer"])
            head, window = row["kv_head"], row["window"]
            if key[0] not in CANDIDATES or key[1] not in LAYERS or head not in HEADS:
                raise ValueError(f"invalid allocation entry at {key}, head {head}")
            scores = stats[key][head].setdefault("candidates", {})
            if window in scores:
                raise ValueError(f"duplicate score at {key}, head {head}, window {window}")
            value = float(row["mean_cos"])
            if not math.isfinite(value):
                raise ValueError(f"invalid cosine at {key}, head {head}, window {window}")
            scores[window] = {"mean_cos": value}
    yield "uniform", {i: [90368] * 4 for i in LAYERS}
    for arm, windows in CANDIDATES.items():
        # The 64K run has its own prefix-conditioned scores at every layer.
        if arm == "seqcalib_64k" and not any(name == arm for name, _ in stats):
            continue
        policy = {}
        for layer in LAYERS:
            by_head = stats[arm, layer]
            if len(by_head) != 4 or any(set(h["candidates"]) != windows for h in by_head.values()):
                raise ValueError(f"incomplete scores for {arm} at layer {layer}")
            policy[layer] = choose(by_head, 0.995, "seqcalib" if arm == "seqcalib_64k" else arm)
        yield arm, policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "data/ablation_scores.csv")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, policy in replay(args.scores):
        retention = sum(w or 131072 for row in policy.values() for w in row) / (64 * 131072)
        print(f"{name:<12} {retention:.4%}")
        if args.out:
            (args.out / f"{name}.env").write_text(
                "QWEN35_PER_KV_HEADWISE=1\nQWEN35_PER_KV_WINDOWS_BY_LAYER='"
                + matrix(policy)
                + "'\n"
            )


if __name__ == "__main__":
    main()
