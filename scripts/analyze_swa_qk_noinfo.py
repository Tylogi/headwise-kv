from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


DEFAULT_WINDOWS = (
    "3:8192,16384,16384,32768;"
    "7:8192,16384,8192,8192;"
    "11:16384,16384,32768,8192;"
    "15:32768,16384,16384,0;"
    "19:8192,32768,8192,16384;"
    "23:0,32768,8192,0;"
    "27:16384,8192,0,0;"
    "31:32768,32768,0,0;"
    "35:8192,0,0,0;"
    "39:16384,32768,8192,0;"
    "43:16384,16384,0,0;"
    "47:32768,0,0,0;"
    "51:16384,32768,32768,32768;"
    "55:32768,32768,8192,32768;"
    "59:16384,16384,32768,16384;"
    "63:8192,8192,8192,8192"
)


def parse_windows(text: str) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        layer_s, wins_s = item.split(":", 1)
        out[int(layer_s)] = [int(x.strip()) for x in wins_s.split(",")]
    return out


def parse_csv_floats(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_meta(trace_dir: Path) -> list[dict]:
    meta_path = trace_dir / "trace_meta.jsonl"
    events: list[dict] = []
    offsets: dict[str, int] = defaultdict(int)
    with meta_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event") == "tensor":
                path = str(Path(ev["file"]))
                ev["offset_bytes"] = offsets[path]
                ne = [int(x) for x in ev["ne"]]
                offsets[path] += int(np.prod(ne)) * 4
            events.append(ev)
    return events


def select_segments(
    events: list[dict],
    *,
    layer: int,
    name: str,
    dim: int,
    n_heads: int,
    chunk: int,
) -> list[dict]:
    selected = []
    for ev in events:
        if ev.get("event") != "tensor":
            continue
        if int(ev["chunk"]) != chunk or int(ev["layer"]) != layer or ev["name"] != name:
            continue
        ne = [int(x) for x in ev["ne"]]
        if ne[0] == dim and ne[1] == n_heads and ne[2] > 0:
            selected.append(ev)
    selected.sort(key=lambda x: int(x["batch"]))
    return selected


def load_head_matrix(segments: list[dict], head: int, ctx: int, dim: int) -> np.ndarray:
    out = np.empty((ctx, dim), dtype=np.float32)
    pos = 0
    for ev in segments:
        ne = [int(x) for x in ev["ne"]]
        n_tok = ne[2]
        n_heads = ne[1]
        rows = n_tok * n_heads
        raw = np.memmap(
            ev["file"],
            dtype=np.float32,
            mode="r",
            offset=int(ev["offset_bytes"]),
            shape=(rows, dim),
        )
        view = raw.reshape(n_tok, n_heads, dim)
        out[pos : pos + n_tok] = view[:, head, :]
        pos += n_tok
    if pos != ctx:
        raise RuntimeError(f"trace token count mismatch: loaded={pos}, expected={ctx}")
    return out


def sample_positions(ctx: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if n >= ctx - 1:
        return np.arange(1, ctx, dtype=np.int64)
    return np.sort(rng.choice(np.arange(1, ctx, dtype=np.int64), size=n, replace=False))


def init_acc() -> dict:
    return {
        "count": 0,
        "mature_count": 0,
        "max_logit": [],
        "pmax_x_uniform": [],
        "entropy_norm": [],
        "eff_support_frac": [],
    }


def add_sample(acc: dict, max_logit: float, pmax_x_uniform: float, entropy_norm: float, n_keys: int, mature: bool) -> None:
    acc["count"] += 1
    acc["mature_count"] += int(mature)
    acc["max_logit"].append(max_logit)
    acc["pmax_x_uniform"].append(pmax_x_uniform)
    acc["entropy_norm"].append(entropy_norm)
    acc["eff_support_frac"].append(math.exp(entropy_norm * math.log(max(n_keys, 2))) / max(n_keys, 1))


def finalize_acc(acc: dict, max_thresholds: list[float], pmax_mults: list[float], entropy_thresholds: list[float]) -> dict:
    count = max(int(acc["count"]), 1)
    max_logit = np.asarray(acc["max_logit"], dtype=np.float64)
    pmax_x_uniform = np.asarray(acc["pmax_x_uniform"], dtype=np.float64)
    entropy_norm = np.asarray(acc["entropy_norm"], dtype=np.float64)
    eff_support_frac = np.asarray(acc["eff_support_frac"], dtype=np.float64)

    def q(arr: np.ndarray, ps: list[float]) -> dict[str, float]:
        if arr.size == 0:
            return {str(p): float("nan") for p in ps}
        return {str(p): float(np.quantile(arr, p)) for p in ps}

    out = {
        "samples": int(acc["count"]),
        "mature_samples": int(acc["mature_count"]),
        "max_logit_mean": float(max_logit.mean()) if max_logit.size else float("nan"),
        "pmax_x_uniform_mean": float(pmax_x_uniform.mean()) if pmax_x_uniform.size else float("nan"),
        "entropy_norm_mean": float(entropy_norm.mean()) if entropy_norm.size else float("nan"),
        "eff_support_frac_mean": float(eff_support_frac.mean()) if eff_support_frac.size else float("nan"),
        "max_logit_quantiles": q(max_logit, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]),
        "pmax_x_uniform_quantiles": q(pmax_x_uniform, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]),
        "entropy_norm_quantiles": q(entropy_norm, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]),
    }
    for tau in max_thresholds:
        out[f"rate_max_logit_lt_{tau:g}"] = float(np.mean(max_logit < tau)) if max_logit.size else 0.0
    for mult in pmax_mults:
        out[f"rate_pmax_lt_{mult:g}x_uniform"] = float(np.mean(pmax_x_uniform < mult)) if pmax_x_uniform.size else 0.0
    for tau in entropy_thresholds:
        out[f"rate_entropy_norm_gt_{tau:g}"] = float(np.mean(entropy_norm > tau)) if entropy_norm.size else 0.0
    out["count_guard"] = count
    return out


def merge_acc(dst: dict, src: dict) -> None:
    dst["count"] += src["count"]
    dst["mature_count"] += src["mature_count"]
    for k in ("max_logit", "pmax_x_uniform", "entropy_norm", "eff_support_frac"):
        dst[k].extend(src[k])


def compute_one(z: torch.Tensor) -> tuple[float, float, float, int]:
    z = z.float()
    n = int(z.numel())
    m = torch.max(z)
    shifted = z - m
    exp = torch.exp(shifted)
    den = torch.sum(exp)
    p = exp / den
    entropy = -torch.sum(p * torch.log(torch.clamp(p, min=1e-30)))
    entropy_norm = entropy / math.log(max(n, 2))
    pmax = 1.0 / den
    return float(m.item()), float((pmax * n).item()), float(entropy_norm.item()), n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--windows-by-layer", default=DEFAULT_WINDOWS)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--n-q-heads", type=int, default=24)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--samples-per-qhead", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20260609)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-logit-thresholds", default="-1,0,1,2")
    ap.add_argument("--pmax-uniform-mults", default="4,8,16,32")
    ap.add_argument("--entropy-thresholds", default="0.95,0.98,0.99")
    ap.add_argument("--include-self-control", action="store_true")
    args = ap.parse_args()

    trace_dir = Path(args.trace_dir)
    windows = parse_windows(args.windows_by_layer)
    events = parse_meta(trace_dir)
    max_thresholds = parse_csv_floats(args.max_logit_thresholds)
    pmax_mults = parse_csv_floats(args.pmax_uniform_mults)
    entropy_thresholds = parse_csv_floats(args.entropy_thresholds)
    n_rep = args.n_q_heads // args.n_kv_heads
    scale = 1.0 / math.sqrt(args.head_dim)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    overall = {"exclude_self": init_acc()}
    by_window: dict[str, dict] = {"exclude_self": defaultdict(init_acc)}
    by_layer: dict[str, dict] = {"exclude_self": defaultdict(init_acc)}
    by_layer_kv: dict[str, dict] = {"exclude_self": defaultdict(init_acc)}
    if args.include_self_control:
        overall["include_self"] = init_acc()
        by_window["include_self"] = defaultdict(init_acc)
        by_layer["include_self"] = defaultdict(init_acc)
        by_layer_kv["include_self"] = defaultdict(init_acc)

    rng = np.random.default_rng(args.seed)
    layers = sorted(windows)
    nonfull = [(layer, kvh, win) for layer in layers for kvh, win in enumerate(windows[layer]) if win > 0]

    for layer in layers:
        q_segments = select_segments(events, layer=layer, name="Qcur", dim=args.head_dim, n_heads=args.n_q_heads, chunk=args.chunk)
        k_segments = select_segments(events, layer=layer, name="Kcur", dim=args.head_dim, n_heads=args.n_kv_heads, chunk=args.chunk)
        if not q_segments or not k_segments:
            raise RuntimeError(f"missing Qcur/Kcur RoPE segments for layer={layer}")

        for kvh, win in enumerate(windows[layer]):
            if win == 0:
                continue
            k_np = load_head_matrix(k_segments, kvh, args.ctx, args.head_dim)
            k_t = torch.from_numpy(k_np).to(device=device, dtype=torch.float32, non_blocking=False)

            for qh in range(kvh * n_rep, (kvh + 1) * n_rep):
                q_np = load_head_matrix(q_segments, qh, args.ctx, args.head_dim)
                positions = sample_positions(args.ctx, args.samples_per_qhead, rng)

                for t in positions:
                    q_t = torch.from_numpy(q_np[t]).to(device=device, dtype=torch.float32, non_blocking=False)
                    modes = ["exclude_self"] + (["include_self"] if args.include_self_control else [])
                    for mode in modes:
                        if mode == "exclude_self":
                            start = max(0, int(t) - win)
                            end = int(t)
                            mature = int(t) >= win
                        else:
                            start = max(0, int(t) - win + 1)
                            end = int(t) + 1
                            mature = int(t) + 1 >= win
                        if end <= start:
                            continue
                        z = torch.mv(k_t[start:end], q_t) * scale
                        max_logit, pmax_x_uniform, entropy_norm, n_keys = compute_one(z)

                        local = init_acc()
                        add_sample(local, max_logit, pmax_x_uniform, entropy_norm, n_keys, mature)
                        merge_acc(overall[mode], local)
                        merge_acc(by_window[mode][str(win)], local)
                        merge_acc(by_layer[mode][str(layer)], local)
                        merge_acc(by_layer_kv[mode][f"{layer}:{kvh}"], local)

            del k_t
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def finalize_group(group: dict) -> dict:
        return {
            key: finalize_acc(acc, max_thresholds, pmax_mults, entropy_thresholds)
            for key, acc in sorted(group.items(), key=lambda kv: kv[0])
        }

    result = {
        "scope": {
            "question": "For non-full SWA KV heads, estimate how often the current local window has no strong q-k match.",
            "metric": "For sampled query positions, compute z=qK^T/sqrt(d) over the complete current SWA window, then report max(z), max_softmax_prob/uniform_prob, normalized entropy, and threshold rates.",
            "trace_dir": str(trace_dir),
            "ctx": args.ctx,
            "chunk": args.chunk,
            "layers": layers,
            "n_q_heads": args.n_q_heads,
            "n_kv_heads": args.n_kv_heads,
            "n_rep": n_rep,
            "head_dim": args.head_dim,
            "samples_per_qhead": args.samples_per_qhead,
            "nonfull_layer_kv_heads": len(nonfull),
            "exclude_full_heads": True,
            "windows_by_layer": windows,
            "device": str(device),
            "seed": args.seed,
        },
        "overall": {
            mode: finalize_acc(acc, max_thresholds, pmax_mults, entropy_thresholds)
            for mode, acc in overall.items()
        },
        "by_window": {mode: finalize_group(group) for mode, group in by_window.items()},
        "by_layer": {mode: finalize_group(group) for mode, group in by_layer.items()},
        "by_layer_kv": {mode: finalize_group(group) for mode, group in by_layer_kv.items()},
    }

    out = Path(args.out) if args.out else trace_dir / "swa_qk_noinfo_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "overall": result["overall"]}, indent=2))


if __name__ == "__main__":
    main()
