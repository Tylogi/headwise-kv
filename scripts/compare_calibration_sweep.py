from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


WINDOWS = (1024, 2048, 4096)


def load_rows(path: Path) -> dict[tuple[int, int, int], float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for row in data["rows"]:
        key = (int(row["layer"]), int(row["kv_head"]), int(row["window"]))
        rows[key] = float(row["weighted_loss"])
    return rows


def heads(rows: dict[tuple[int, int, int], float]) -> list[tuple[int, int]]:
    return sorted({(layer, kvh) for layer, kvh, _ in rows})


def metric_vector(rows: dict[tuple[int, int, int], float], window: int) -> list[float]:
    return [rows[(layer, kvh, window)] for layer, kvh in heads(rows)]


def ranks_desc(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            ranks[order[k]] = rank
        i = j
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or not xs:
        return float("nan")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0.0 or vy <= 0.0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def spearman(xs: list[float], ys: list[float]) -> float:
    return pearson(ranks_desc(xs), ranks_desc(ys))


def greedy_allocation(rows: dict[tuple[int, int, int], float]) -> dict[tuple[int, int], int]:
    hs = heads(rows)
    alloc = {h: 1024 for h in hs}

    full = sorted(hs, key=lambda h: rows[(h[0], h[1], 4096)], reverse=True)[:8]
    for h in full:
        alloc[h] = 0

    remaining = [h for h in hs if alloc[h] != 0]
    to_4k = sorted(
        remaining,
        key=lambda h: rows[(h[0], h[1], 2048)] - rows[(h[0], h[1], 4096)],
        reverse=True,
    )[:8]
    for h in to_4k:
        alloc[h] = 4096

    remaining = [h for h in hs if alloc[h] == 1024]
    to_2k = sorted(
        remaining,
        key=lambda h: rows[(h[0], h[1], 1024)] - rows[(h[0], h[1], 2048)],
        reverse=True,
    )[:8]
    for h in to_2k:
        alloc[h] = 2048

    return alloc


def allocation_loss(rows: dict[tuple[int, int, int], float], alloc: dict[tuple[int, int], int]) -> float:
    total = 0.0
    for (layer, kvh), window in alloc.items():
        if window != 0:
            total += rows[(layer, kvh, window)]
    return total


def allocation_overlap(a: dict[tuple[int, int], int], b: dict[tuple[int, int], int]) -> float:
    keys = sorted(a)
    return sum(1 for k in keys if a[k] == b[k]) / len(keys)


def format_alloc(alloc: dict[tuple[int, int], int]) -> dict[str, list[int]]:
    by_layer: dict[str, list[int]] = {}
    for layer, kvh in sorted(alloc):
        by_layer.setdefault(str(layer), [None, None, None, None])[kvh] = alloc[(layer, kvh)]
    return by_layer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="name=path.json")
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    datasets = {}
    paths = {}
    for item in args.inputs:
        name, sep, path_text = item.partition("=")
        if not sep:
            raise SystemExit(f"input must be name=path.json: {item}")
        path = Path(path_text)
        datasets[name] = load_rows(path)
        paths[name] = str(path)

    allocations = {name: greedy_allocation(rows) for name, rows in datasets.items()}
    names = list(datasets)

    pairwise = []
    for a in names:
        for b in names:
            pairwise.append(
                {
                    "calibration_a": a,
                    "calibration_b": b,
                    "rank_spearman_wl4": spearman(metric_vector(datasets[a], 4096), metric_vector(datasets[b], 4096)),
                    "rank_spearman_wl1": spearman(metric_vector(datasets[a], 1024), metric_vector(datasets[b], 1024)),
                    "allocation_overlap": allocation_overlap(allocations[a], allocations[b]),
                    "loss_of_a_alloc_on_b_metric": allocation_loss(datasets[b], allocations[a]),
                    "loss_of_b_alloc_on_b_metric": allocation_loss(datasets[b], allocations[b]),
                }
            )

    result = {
        "inputs": paths,
        "allocations": {name: format_alloc(alloc) for name, alloc in allocations.items()},
        "self_loss": {name: allocation_loss(rows, allocations[name]) for name, rows in datasets.items()},
        "pairwise": pairwise,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
