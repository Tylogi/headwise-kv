from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_swa_qk_noinfo import DEFAULT_WINDOWS, load_head_matrix, parse_meta, parse_windows, sample_positions, select_segments


def init_acc() -> dict:
    return {
        "count": 0,
        "rel_delta_norm": [],
        "cos_a_vp": [],
        "a_norm_over_vp": [],
        "delta_norm_over_a": [],
        "delta_unit": [],
    }


def add_vec(acc: dict, vp: torch.Tensor, a: torch.Tensor, delta: torch.Tensor, keep_units: bool) -> None:
    eps = 1e-12
    vp_norm = torch.linalg.vector_norm(vp).clamp_min(eps)
    a_norm = torch.linalg.vector_norm(a).clamp_min(eps)
    delta_norm = torch.linalg.vector_norm(delta).clamp_min(eps)
    acc["count"] += 1
    acc["rel_delta_norm"].append(float((delta_norm / vp_norm).item()))
    acc["cos_a_vp"].append(float((torch.dot(a, vp) / (a_norm * vp_norm)).item()))
    acc["a_norm_over_vp"].append(float((a_norm / vp_norm).item()))
    acc["delta_norm_over_a"].append(float((delta_norm / a_norm).item()))
    if keep_units:
        acc["delta_unit"].append((delta / delta_norm).detach().cpu().numpy().astype(np.float32))


def merge_acc(dst: dict, src: dict) -> None:
    dst["count"] += src["count"]
    for key in ("rel_delta_norm", "cos_a_vp", "a_norm_over_vp", "delta_norm_over_a", "delta_unit"):
        dst[key].extend(src[key])


def quantiles(arr: np.ndarray) -> dict[str, float]:
    ps = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    if arr.size == 0:
        return {str(p): float("nan") for p in ps}
    return {str(p): float(np.quantile(arr, p)) for p in ps}


def direction_stats(units: list[np.ndarray]) -> dict:
    if not units:
        return {
            "delta_direction_mean_resultant": float("nan"),
            "delta_direction_pairwise_cos_mean": float("nan"),
            "delta_direction_pairwise_cos_p90": float("nan"),
            "delta_direction_samples": 0,
        }
    mat = np.stack(units, axis=0).astype(np.float32)
    mean_dir = mat.mean(axis=0)
    resultant = float(np.linalg.norm(mean_dir))
    n = mat.shape[0]
    if n > 512:
        rng = np.random.default_rng(20260609)
        idx = rng.choice(n, size=512, replace=False)
        mat = mat[idx]
        n = mat.shape[0]
    sim = mat @ mat.T
    tri = sim[np.triu_indices(n, k=1)]
    return {
        "delta_direction_mean_resultant": resultant,
        "delta_direction_pairwise_cos_mean": float(tri.mean()) if tri.size else float("nan"),
        "delta_direction_pairwise_cos_p90": float(np.quantile(tri, 0.90)) if tri.size else float("nan"),
        "delta_direction_samples": int(len(units)),
    }


def finalize_acc(acc: dict) -> dict:
    out = {"samples": int(acc["count"])}
    for key in ("rel_delta_norm", "cos_a_vp", "a_norm_over_vp", "delta_norm_over_a"):
        arr = np.asarray(acc[key], dtype=np.float64)
        out[f"{key}_mean"] = float(arr.mean()) if arr.size else float("nan")
        out[f"{key}_quantiles"] = quantiles(arr)
    out.update(direction_stats(acc["delta_unit"]))
    return out


def compute_attention_value(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start: int,
    end: int,
    scale: float,
) -> torch.Tensor:
    z = torch.mv(k[start:end], q) * scale
    w = torch.softmax(z.float(), dim=0)
    return torch.mv(v[start:end].T, w)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qk-trace-dir", required=True)
    ap.add_argument("--v-trace-dir", required=True)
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
    ap.add_argument("--primary", choices=["include_self", "exclude_self", "both"], default="both")
    ap.add_argument("--direction-samples-per-layer-kv", type=int, default=192)
    args = ap.parse_args()

    windows = parse_windows(args.windows_by_layer)
    qk_events = parse_meta(Path(args.qk_trace_dir))
    v_events = parse_meta(Path(args.v_trace_dir))
    n_rep = args.n_q_heads // args.n_kv_heads
    scale = 1.0 / math.sqrt(args.head_dim)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    rng = np.random.default_rng(args.seed)
    modes = ["include_self", "exclude_self"] if args.primary == "both" else [args.primary]

    overall = {mode: init_acc() for mode in modes}
    by_window = {mode: defaultdict(init_acc) for mode in modes}
    by_layer = {mode: defaultdict(init_acc) for mode in modes}
    by_layer_kv = {mode: defaultdict(init_acc) for mode in modes}

    for layer in sorted(windows):
        q_segments = select_segments(qk_events, layer=layer, name="Qcur", dim=args.head_dim, n_heads=args.n_q_heads, chunk=args.chunk)
        k_segments = select_segments(qk_events, layer=layer, name="Kcur", dim=args.head_dim, n_heads=args.n_kv_heads, chunk=args.chunk)
        v_segments = select_segments(v_events, layer=layer, name="Vcur", dim=args.head_dim, n_heads=args.n_kv_heads, chunk=args.chunk)
        if not q_segments or not k_segments or not v_segments:
            raise RuntimeError(f"missing Q/K/V segments for layer={layer}")

        for kvh, win in enumerate(windows[layer]):
            if win == 0:
                continue
            k_np = load_head_matrix(k_segments, kvh, args.ctx, args.head_dim)
            v_np = load_head_matrix(v_segments, kvh, args.ctx, args.head_dim)
            prefix_sum = np.cumsum(v_np.astype(np.float64), axis=0)
            k_t = torch.from_numpy(k_np).to(device=device, dtype=torch.float32)
            v_t = torch.from_numpy(v_np).to(device=device, dtype=torch.float32)

            unit_budget = args.direction_samples_per_layer_kv
            units_kept = defaultdict(int)
            for qh in range(kvh * n_rep, (kvh + 1) * n_rep):
                q_np = load_head_matrix(q_segments, qh, args.ctx, args.head_dim)
                positions = sample_positions(args.ctx, args.samples_per_qhead, rng)
                for t0 in positions:
                    t = int(t0)
                    q_t = torch.from_numpy(q_np[t]).to(device=device, dtype=torch.float32)
                    for mode in modes:
                        if mode == "include_self":
                            start = max(0, t - win + 1)
                            end = t + 1
                            vp_np = prefix_sum[t] / float(t + 1)
                        else:
                            if t == 0:
                                continue
                            start = max(0, t - win)
                            end = t
                            vp_np = prefix_sum[t - 1] / float(t)
                        if end <= start:
                            continue
                        a = compute_attention_value(q_t, k_t, v_t, start, end, scale)
                        vp = torch.from_numpy(vp_np.astype(np.float32, copy=False)).to(device=device)
                        delta = vp - a

                        keep = units_kept[mode] < unit_budget
                        local = init_acc()
                        add_vec(local, vp, a, delta, keep)
                        if keep:
                            units_kept[mode] += 1
                        merge_acc(overall[mode], local)
                        merge_acc(by_window[mode][str(win)], local)
                        merge_acc(by_layer[mode][str(layer)], local)
                        merge_acc(by_layer_kv[mode][f"{layer}:{kvh}"], local)

            del k_t, v_t
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def finalize_group(group: dict) -> dict:
        return {key: finalize_acc(acc) for key, acc in sorted(group.items(), key=lambda kv: kv[0])}

    result = {
        "scope": {
            "question": "Compare local SWA attention value output against global prefix V pool for non-full heads.",
            "formula": {
                "vp_include_self": "mean_{i<=t} V[layer,kvh,i]",
                "vp_exclude_self": "mean_{i<t} V[layer,kvh,i]",
                "a_include_self": "softmax(q_t K[start:t]^T/sqrt(d)) V[start:t], with self included by end=t+1",
                "delta": "vp - a",
            },
            "qk_trace_dir": str(Path(args.qk_trace_dir)),
            "v_trace_dir": str(Path(args.v_trace_dir)),
            "ctx": args.ctx,
            "chunk": args.chunk,
            "layers": sorted(windows),
            "n_q_heads": args.n_q_heads,
            "n_kv_heads": args.n_kv_heads,
            "n_rep": n_rep,
            "head_dim": args.head_dim,
            "samples_per_qhead": args.samples_per_qhead,
            "exclude_full_heads": True,
            "windows_by_layer": windows,
            "device": str(device),
            "seed": args.seed,
            "primary": args.primary,
        },
        "overall": {mode: finalize_acc(acc) for mode, acc in overall.items()},
        "by_window": {mode: finalize_group(group) for mode, group in by_window.items()},
        "by_layer": {mode: finalize_group(group) for mode, group in by_layer.items()},
        "by_layer_kv": {mode: finalize_group(group) for mode, group in by_layer_kv.items()},
    }

    out = Path(args.out) if args.out else Path(args.v_trace_dir) / "global_vpool_residual_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "overall": result["overall"]}, indent=2))


if __name__ == "__main__":
    main()
