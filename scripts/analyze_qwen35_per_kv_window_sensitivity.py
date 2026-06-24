from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

from transformers.masking_utils import create_causal_mask  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb  # noqa: E402


def repo_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def iter_token_batches(
    calibration: str | Path,
    seq_len: int,
    batch_size: int,
    tokenizer=None,
    repeat: bool = False,
    shuffle: bool = False,
    seed: int = 1234,
):
    path = repo_path(calibration)
    if path.is_dir():
        yield from iter_pt_token_batches(path, seq_len, batch_size, repeat=repeat, shuffle=shuffle, seed=seed)
        return
    if path.is_file():
        if tokenizer is None:
            raise RuntimeError(f"text calibration requires a tokenizer; pass --tokenizer or use a HF model directory with tokenizer files: {path}")
        yield from iter_text_token_batches(path, seq_len, batch_size, tokenizer, repeat=repeat)
        return
    raise FileNotFoundError(f"calibration path does not exist: {path}")


def iter_pt_token_batches(
    calibration: Path,
    seq_len: int,
    batch_size: int,
    repeat: bool = False,
    shuffle: bool = False,
    seed: int = 1234,
):
    batch = []
    rng = random.Random(seed)
    while True:
        yielded = False
        paths = sorted(calibration.glob("*.pt"))
        if not paths:
            raise RuntimeError(f"no .pt token files found in calibration directory: {calibration}")
        if shuffle:
            rng.shuffle(paths)
        for path in paths:
            item = torch.load(path, map_location="cpu")
            ids = item["input_ids"]
            order = list(range(int(ids.shape[0])))
            if shuffle:
                rng.shuffle(order)
            for row_idx in order:
                row = ids[row_idx]
                if row.numel() < seq_len:
                    continue
                yielded = True
                batch.append(row[:seq_len].long())
                if len(batch) >= batch_size:
                    yield torch.stack(batch, dim=0)
                    batch = []
        if batch:
            yield torch.stack(batch, dim=0)
            batch = []
        if not repeat or not yielded:
            break


def iter_text_token_batches(
    calibration: Path,
    seq_len: int,
    batch_size: int,
    tokenizer,
    repeat: bool = False,
):
    text = calibration.read_text(encoding="utf-8", errors="ignore")
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < seq_len:
        raise RuntimeError(f"text calibration has only {len(ids)} tokens, need at least seq_len={seq_len}: {calibration}")
    tensor = torch.tensor(ids, dtype=torch.long)
    while True:
        batch = []
        for start in range(0, tensor.numel() - seq_len + 1, seq_len):
            batch.append(tensor[start : start + seq_len])
            if len(batch) >= batch_size:
                yield torch.stack(batch, dim=0)
                batch = []
        if batch:
            yield torch.stack(batch, dim=0)
        if not repeat:
            break


def parse_int_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p.endswith("k"):
            out.append(int(float(p[:-1]) * 1024))
        else:
            out.append(int(p))
    return out


def parse_layers(text: str, layer_types: list[str]) -> list[int]:
    if text.strip().lower() in {"full", "full_attention", "all"}:
        return [i for i, t in enumerate(layer_types) if t == "full_attention"]
    return parse_int_list(text)


def empty_acc() -> dict:
    return {"sse": 0.0, "full2": 0.0, "pred2": 0.0, "dot": 0.0, "numel": 0, "omitted_mass_sum": 0.0, "omitted_mass_n": 0}


def add_tensor_stats(acc: dict, pred: torch.Tensor, full: torch.Tensor) -> None:
    pred_f = pred.float()
    full_f = full.float()
    diff = pred_f - full_f
    acc["sse"] += float((diff * diff).sum().item())
    acc["full2"] += float((full_f * full_f).sum().item())
    acc["pred2"] += float((pred_f * pred_f).sum().item())
    acc["dot"] += float((pred_f * full_f).sum().item())
    acc["numel"] += int(full.numel())


def finalize_acc(acc: dict) -> dict:
    full2 = max(acc["full2"], 1e-30)
    pred2 = max(acc["pred2"], 1e-30)
    n = max(int(acc["numel"]), 1)
    omitted_n = max(int(acc["omitted_mass_n"]), 1)
    return {
        "mse": acc["sse"] / n,
        "relative_mse": acc["sse"] / full2,
        "global_cosine": acc["dot"] / max(math.sqrt(pred2 * full2), 1e-30),
        "full2": acc["full2"],
        "pred2": acc["pred2"],
        "numel": int(acc["numel"]),
        "mean_omitted_attention_mass": acc["omitted_mass_sum"] / omitted_n,
        "omitted_mass_n": int(acc["omitted_mass_n"]),
    }


@torch.no_grad()
def analyze_attention_layer(attn, h: torch.Tensor, position_embeddings, windows: list[int], query_block: int) -> dict:
    bsz, seq_len, _ = h.shape
    head_dim = int(attn.head_dim)
    num_q_heads = int(attn.config.num_attention_heads)
    num_kv_heads = int(attn.config.num_key_value_heads)
    groups = num_q_heads // num_kv_heads
    scaling = float(attn.scaling)

    q_raw, gate = torch.chunk(attn.q_proj(h).view(bsz, seq_len, num_q_heads, head_dim * 2), 2, dim=-1)
    gate_sig = torch.sigmoid(gate.float()).to(dtype=q_raw.dtype)  # [B,T,H,D]
    q = attn.q_norm(q_raw.view(bsz, seq_len, num_q_heads, head_dim)).transpose(1, 2).contiguous()
    k = attn.k_norm(attn.k_proj(h).view(bsz, seq_len, num_kv_heads, head_dim)).transpose(1, 2).contiguous()
    v = attn.v_proj(h).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2).contiguous()
    q, k = apply_rotary_pos_emb(q, k, position_embeddings[0], position_embeddings[1])

    acc = {(kvh, w): empty_acc() for kvh in range(num_kv_heads) for w in windows}
    head_full2 = [0.0 for _ in range(num_kv_heads)]
    head_tokens = [0 for _ in range(num_kv_heads)]

    for start in range(0, seq_len, query_block):
        end = min(start + query_block, seq_len)
        q_pos = torch.arange(start, end, device=h.device)[:, None]
        k_pos = torch.arange(end, device=h.device)[None, :]
        causal = k_pos <= q_pos
        for kvh in range(num_kv_heads):
            q_slice = q[:, kvh * groups : (kvh + 1) * groups, start:end, :]
            k_full = k[:, kvh : kvh + 1, :end, :]
            v_full = v[:, kvh : kvh + 1, :end, :]
            scores = torch.matmul(q_slice.float(), k_full.float().transpose(-2, -1)) * scaling
            scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
            probs = torch.softmax(scores, dim=-1).to(dtype=v_full.dtype)
            y_full = torch.matmul(probs, v_full)  # [B,G,Q,D]
            gate_blk = gate_sig[:, start:end, kvh * groups : (kvh + 1) * groups, :].transpose(1, 2).contiguous()
            y_full_g = y_full * gate_blk
            full2 = float((y_full_g.float() * y_full_g.float()).sum().item())
            head_full2[kvh] += full2
            head_tokens[kvh] += int(y_full_g.numel())

            for w in windows:
                win = min(int(w), seq_len)
                left = max(0, start - win + 1)
                k_win = k[:, kvh : kvh + 1, left:end, :]
                v_win = v[:, kvh : kvh + 1, left:end, :]
                k_pos_w = torch.arange(left, end, device=h.device)[None, :]
                keep = (k_pos_w <= q_pos) & (k_pos_w >= q_pos - win + 1)
                scores_w = torch.matmul(q_slice.float(), k_win.float().transpose(-2, -1)) * scaling
                scores_w = scores_w.masked_fill(~keep, torch.finfo(scores_w.dtype).min)
                probs_w = torch.softmax(scores_w, dim=-1).to(dtype=v_win.dtype)
                y_win_g = torch.matmul(probs_w, v_win) * gate_blk
                add_tensor_stats(acc[(kvh, w)], y_win_g, y_full_g)

                omitted = probs.float().masked_fill(k_pos >= q_pos - win + 1, 0.0).sum(dim=-1)
                acc[(kvh, w)]["omitted_mass_sum"] += float(omitted.sum().item())
                acc[(kvh, w)]["omitted_mass_n"] += int(omitted.numel())

                del k_win, v_win, scores_w, probs_w, y_win_g, k_pos_w, keep
            del q_slice, k_full, v_full, scores, probs, y_full, y_full_g, gate_blk

    total_full2 = max(sum(head_full2), 1e-30)
    rows = []
    for kvh in range(num_kv_heads):
        energy_share = head_full2[kvh] / total_full2
        for w in windows:
            m = finalize_acc(acc[(kvh, w)])
            m.update(
                {
                    "kv_head": kvh,
                    "window": int(w),
                    "head_energy_share": energy_share,
                    "weighted_loss": energy_share * m["relative_mse"],
                    "head_full2": head_full2[kvh],
                    "head_numel": head_tokens[kvh],
                }
            )
            rows.append(m)
    return {
        "seq_len": seq_len,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "groups_per_kv": groups,
        "head_energy_share": [v / total_full2 for v in head_full2],
        "rows": rows,
    }


@torch.no_grad()
def full_attention_forward_chunked(attn, h: torch.Tensor, position_embeddings, query_block: int) -> torch.Tensor:
    bsz, seq_len, _ = h.shape
    head_dim = int(attn.head_dim)
    num_q_heads = int(attn.config.num_attention_heads)
    num_kv_heads = int(attn.config.num_key_value_heads)
    groups = num_q_heads // num_kv_heads
    scaling = float(attn.scaling)

    q_raw, gate = torch.chunk(attn.q_proj(h).view(bsz, seq_len, num_q_heads, head_dim * 2), 2, dim=-1)
    gate_sig = torch.sigmoid(gate.float()).to(dtype=q_raw.dtype)
    q = attn.q_norm(q_raw.view(bsz, seq_len, num_q_heads, head_dim)).transpose(1, 2).contiguous()
    k = attn.k_norm(attn.k_proj(h).view(bsz, seq_len, num_kv_heads, head_dim)).transpose(1, 2).contiguous()
    v = attn.v_proj(h).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2).contiguous()
    q, k = apply_rotary_pos_emb(q, k, position_embeddings[0], position_embeddings[1])

    out = torch.empty((bsz, seq_len, num_q_heads, head_dim), device=h.device, dtype=q_raw.dtype)
    for start in range(0, seq_len, query_block):
        end = min(start + query_block, seq_len)
        q_pos = torch.arange(start, end, device=h.device)[:, None]
        k_pos = torch.arange(end, device=h.device)[None, :]
        causal = k_pos <= q_pos
        for kvh in range(num_kv_heads):
            q_slice = q[:, kvh * groups : (kvh + 1) * groups, start:end, :]
            k_full = k[:, kvh : kvh + 1, :end, :]
            v_full = v[:, kvh : kvh + 1, :end, :]
            scores = torch.matmul(q_slice.float(), k_full.float().transpose(-2, -1)) * scaling
            scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
            probs = torch.softmax(scores, dim=-1).to(dtype=v_full.dtype)
            y = torch.matmul(probs, v_full)
            out[:, start:end, kvh * groups : (kvh + 1) * groups, :] = y.transpose(1, 2)
            del q_slice, k_full, v_full, scores, probs, y
        del q_pos, k_pos, causal

    out = (out * gate_sig).reshape(bsz, seq_len, num_q_heads * head_dim).contiguous()
    return attn.o_proj(out.to(dtype=next(attn.o_proj.parameters()).dtype))


def main() -> None:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"models\qwen35_9b_hf")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--calibration", default=r"results\data\fineweb_edu_eval_20mb.txt")
    ap.add_argument("--seq-len", type=int, default=32768)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--layers", default="full")
    ap.add_argument("--windows", default="1024,2048,4096")
    ap.add_argument("--query-block", type=int, default=256)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.num_threads)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    windows = parse_int_list(args.windows)
    model_path = repo_path(args.model)
    tokenizer_path = repo_path(args.tokenizer) if args.tokenizer else model_path
    calibration_path = repo_path(args.calibration)
    if not model_path.exists():
        raise FileNotFoundError(
            f"HF model path does not exist: {model_path}. "
            "This analysis script needs a HuggingFace-format Qwen3.5 model, not the bundled GGUF. "
            "Place it under models\\qwen35_9b_hf or pass --model."
        )
    if not calibration_path.exists():
        raise FileNotFoundError(f"calibration path does not exist: {calibration_path}")

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = list(getattr(text_cfg, "layer_types", []))
    target_layers = parse_layers(args.layers, layer_types)
    for il in target_layers:
        if layer_types[il] != "full_attention":
            raise RuntimeError(f"layer {il} is {layer_types[il]}, expected full_attention")

    scope = {
        "question": "Which Qwen3.5 FullAttention layer/KV heads are hardest to compress to local SWA windows?",
        "metric": "For each (layer, kv_head, window), replace only that KV head's attention context with the local window. Other heads remain full. Compute gated pre-O relative_mse, cosine, omitted full attention mass, energy_share, weighted_loss=relative_mse*energy_share.",
        "model": str(model_path),
        "tokenizer": str(tokenizer_path),
        "calibration": str(calibration_path),
        "seq_len": args.seq_len,
        "rows": args.rows,
        "layers": target_layers,
        "windows": windows,
        "query_block": args.query_block,
    }
    print("scope " + json.dumps(scope, ensure_ascii=False), flush=True)
    tokenizer = None
    if calibration_path.is_file():
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.eval()
    text_model = model.model
    for p in model.parameters():
        p.requires_grad_(False)
    text_model.embed_tokens.to(device=device, dtype=dtype)
    text_model.rotary_emb.to(device=device)

    all_parts: dict[int, list[dict]] = {il: [] for il in target_layers}
    target_set = set(target_layers)

    for row_idx, input_ids in enumerate(iter_token_batches(calibration_path, args.seq_len, batch_size=1, tokenizer=tokenizer, repeat=False), start=1):
        if row_idx > args.rows:
            break
        row_t0 = time.perf_counter()
        input_ids = input_ids.to(device)
        hidden_states = text_model.embed_tokens(input_ids)
        batch, seq_len = input_ids.shape
        text_position_ids = torch.arange(seq_len, device=device).view(1, -1).expand(batch, -1)
        rotary_position_ids = text_position_ids[None, ...].expand(3, batch, -1)
        position_embeddings = text_model.rotary_emb(hidden_states, rotary_position_ids)
        causal_mask = create_causal_mask(
            config=text_model.config,
            inputs_embeds=hidden_states,
            attention_mask=None,
            past_key_values=None,
            position_ids=text_position_ids,
        )
        linear_attn_mask = text_model._update_linear_attn_mask(None, None)

        for il, layer in enumerate(text_model.layers):
            if il > max(target_layers):
                break
            layer.to(device=device, dtype=dtype)
            if il in target_set:
                h_norm = layer.input_layernorm(hidden_states)
                layer_t0 = time.perf_counter()
                res = analyze_attention_layer(layer.self_attn, h_norm, position_embeddings, windows, args.query_block)
                res["row"] = row_idx
                res["layer"] = il
                all_parts[il].append(res)
                worst = sorted(res["rows"], key=lambda x: x["weighted_loss"], reverse=True)[:4]
                print(
                    "layer_result "
                    + json.dumps(
                        {
                            "row": row_idx,
                            "layer": il,
                            "layer_sec": time.perf_counter() - layer_t0,
                            "worst": [
                                {
                                    "kv_head": x["kv_head"],
                                    "window": x["window"],
                                    "weighted_loss": x["weighted_loss"],
                                    "relative_mse": x["relative_mse"],
                                    "cosine": x["global_cosine"],
                                    "omitted_mass": x["mean_omitted_attention_mass"],
                                }
                                for x in worst
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                del h_norm

            if layer_types[il] == "full_attention":
                residual = hidden_states
                h_norm = layer.input_layernorm(hidden_states)
                hidden_states = residual + full_attention_forward_chunked(layer.self_attn, h_norm, position_embeddings, args.query_block)
                residual = hidden_states
                hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))
                del residual, h_norm
            else:
                hidden_states = layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=linear_attn_mask,
                    position_ids=text_position_ids,
                    past_key_values=None,
                    use_cache=False,
                )
            layer.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(
            "row_done "
            + json.dumps(
                {
                    "row": row_idx,
                    "row_sec": time.perf_counter() - row_t0,
                    "elapsed_sec": time.perf_counter() - started,
                    "cuda_peak_gib": torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        del hidden_states, input_ids, position_embeddings, causal_mask, linear_attn_mask, text_position_ids, rotary_position_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # rows are batch-size 1 and equal seq_len, so merge by summing accumulators reconstructed from final metrics.
    flat_rows = []
    for il, parts in all_parts.items():
        by_key: dict[tuple[int, int], dict] = {}
        energy_sums = [0.0 for _ in range(int(text_cfg.num_key_value_heads))]
        energy_count = 0
        for part in parts:
            for i, share in enumerate(part["head_energy_share"]):
                energy_sums[i] += float(share)
            energy_count += 1
            for row in part["rows"]:
                key = (int(row["kv_head"]), int(row["window"]))
                cur = by_key.setdefault(key, empty_acc())
                # Preserve exact additive stats.
                cur["sse"] += float(row["relative_mse"]) * float(row["full2"])
                cur["full2"] += float(row["full2"])
                cur["pred2"] += float(row["pred2"])
                cur["dot"] += float(row["global_cosine"]) * math.sqrt(max(float(row["pred2"]) * float(row["full2"]), 1e-30))
                cur["numel"] += int(row["numel"])
                cur["omitted_mass_sum"] += float(row["mean_omitted_attention_mass"]) * int(row["omitted_mass_n"])
                cur["omitted_mass_n"] += int(row["omitted_mass_n"])

        total_energy = max(sum(energy_sums), 1e-30)
        energy_share = [v / total_energy for v in energy_sums]
        for (kvh, w), acc in by_key.items():
            m = finalize_acc(acc)
            m.update(
                {
                    "layer": il,
                    "kv_head": kvh,
                    "window": w,
                    "head_energy_share": energy_share[kvh],
                    "weighted_loss": energy_share[kvh] * m["relative_mse"],
                }
            )
            flat_rows.append(m)

    result = {
        "scope": scope,
        "rows": flat_rows,
        "worst_by_weighted_loss": sorted(flat_rows, key=lambda x: x["weighted_loss"], reverse=True)[:32],
        "worst_by_relative_mse": sorted(flat_rows, key=lambda x: x["relative_mse"], reverse=True)[:32],
        "elapsed_sec": time.perf_counter() - started,
        "cuda_peak_gib": torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("final " + json.dumps({"output_json": str(out), "elapsed_sec": result["elapsed_sec"], "cuda_peak_gib": result["cuda_peak_gib"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
