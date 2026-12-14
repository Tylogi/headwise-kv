"""Plot device memory and pooled throughput from systems.py measurements."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from systems import ROOT, aggregate

STYLES = {
    "full_kv": ("Full-KV", "#173B57", "s", "-"),
    "headwise": ("HeadWiseKV", "#247568", "o", "-"),
    "adakv": ("AdaKV", "#D7651B", "^", "--"),
    "headkv_r2": ("HeadKV-R2", "#5A9C91", "D", "--"),
    "streamingllm": ("StreamingLLM", "#70889C", "v", "-."),
    "duoattention": ("DuoAttention", "#C76D18", "P", ":"),
}


def draw(data, model, output):
    rows = [r for r in data if r[0] == model]
    if not rows:
        raise ValueError(f"no data for {model}")
    ticks = sorted({r[2] / 1024 for r in rows})
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.35))
    for ax, (col, title) in zip(
        axes, [(8, "Peak device memory (GiB)"), (6, "Prefill (tokens/s)"), (7, "Decode (tokens/s)")]
    ):
        for method, (label, color, marker, linestyle) in STYLES.items():
            series = sorted((r for r in rows if r[1] == method), key=lambda r: r[2])
            if not series:
                continue
            x = [r[2] / 1024 for r in series]
            y = [
                r[col] / (1024 if col == 8 else 1) if r[3] == "ok" else float("nan") for r in series
            ]
            ax.plot(
                x,
                y,
                color=color,
                marker=marker,
                ms=4.5,
                linestyle=linestyle,
                label=label,
                markerfacecolor=color if linestyle == "-" else "white",
                linewidth=2 if method == "headwise" else 1.45,
                zorder=3 if method == "headwise" else 2,
            )
        ax.set_title(title, weight="bold", loc="left", fontsize=10)
        ax.set_xlabel("Context length (K tokens)")
        ax.set_xticks(ticks)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.1f}" if col == 8 else "{x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#C9D3DF", linewidth=0.55)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(output, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data/systems.csv")
    parser.add_argument("--model", choices=("9b", "27b"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    with args.csv.open() as f:
        data = list(aggregate(csv.DictReader(f), args.repeats))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    draw(data, args.model, args.out)


if __name__ == "__main__":
    main()
