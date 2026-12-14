#!/usr/bin/env python3
"""Select a budget-feasible policy from independently calibrated tau runs.

Each input directory must contain chosen.json and block_results.json written by
one of the sequential calibration scripts. Inputs are kept as an indexed grid:
duplicate generated policies retain their grid provenance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"missing calibration artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _ordered_policy(chosen: dict[str, list[int]]) -> dict[str, list[int]]:
    return {
        str(layer): [int(window) for window in chosen[str(layer)]]
        for layer in sorted(int(key) for key in chosen)
    }


def _calibration_signature(state: dict[str, Any]) -> dict[str, Any]:
    """Fields that must match for conditional scores to be comparable."""
    keys = (
        "ctx",
        "positions",
        "candidate_windows",
        "seed",
        "eval_start",
        "cache_type_k",
        "cache_type_v",
        "requested_layers",
        "n_kv_heads",
        "n_q_heads",
        "head_dim",
        "calibrator_schema",
        "model_id",
        "calibration_text_sha256",
        "trace_binary_id",
    )
    return {key: state.get(key) for key in keys}


def _selected_score(layer_result: dict[str, Any], head: int, window: int) -> float:
    if window == 0:
        return 1.0
    try:
        info = layer_result["per_head"][str(head)]
        return float(info["candidates"][str(window)]["mean_cos"])
    except KeyError as exc:
        raise ValueError(
            f"missing selected score for layer {layer_result.get('layer')}, "
            f"head {head}, window {window}"
        ) from exc


def load_run(run_dir: Path, grid_index: int) -> dict[str, Any]:
    state = _load_json(run_dir / "chosen.json")
    results = _load_json(run_dir / "block_results.json")
    if not isinstance(state.get("chosen"), dict) or not state["chosen"]:
        raise ValueError(f"{run_dir}: chosen.json has no completed policy")
    if state.get("complete") is not True:
        raise ValueError(f"{run_dir}: calibration is incomplete or predates provenance schema v2")

    policy = _ordered_policy(state["chosen"])
    by_layer = {int(row["layer"]): row for row in results}
    scores: list[float] = []
    resident_cells = 0
    total_cells = 0
    ctx = int(state["ctx"])
    if ctx <= 0:
        raise ValueError(f"{run_dir}: ctx must be positive")

    for layer_text, windows in policy.items():
        layer = int(layer_text)
        if layer not in by_layer:
            raise ValueError(
                f"{run_dir}: block_results.json lacks layer {layer}; "
                "resumed runs must preserve results for every selected layer"
            )
        for head, window in enumerate(windows):
            scores.append(_selected_score(by_layer[layer], head, window))
            resident_cells += ctx if window == 0 else min(window, ctx)
            total_cells += ctx

    if not scores or total_cells == 0:
        raise ValueError(f"{run_dir}: policy contains no allocation units")

    signature = _calibration_signature(state)
    signature["policy_schema"] = [[int(layer), len(windows)] for layer, windows in policy.items()]
    return {
        "grid_index": grid_index,
        "run_dir": str(run_dir.resolve()),
        "tau": float(state["tau"]),
        "retention": resident_cells / total_cells,
        "conditional_score_floor": min(scores),
        "policy": policy,
        "signature": signature,
    }


def select_policy(runs: list[dict[str, Any]], budget: float) -> dict[str, Any] | None:
    feasible = [run for run in runs if run["retention"] <= budget]
    if not feasible:
        return None
    return max(
        feasible,
        key=lambda run: (
            run["conditional_score_floor"],
            -run["retention"],
            -run["grid_index"],
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Enumerate an indexed tau grid and select the highest recorded "
            "minimum conditional calibration score under a retention budget."
        )
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        required=True,
        help="calibration output directory; repeat in fixed grid order",
    )
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--out", default="budget_selection.json")
    args = parser.parse_args()

    if not 0.0 < args.budget <= 1.0:
        raise ValueError("--budget must be in (0, 1]")

    runs = [load_run(Path(run_dir), grid_index) for grid_index, run_dir in enumerate(args.run_dir)]
    reference_signature = runs[0]["signature"]
    for run in runs[1:]:
        if run["signature"] != reference_signature:
            raise ValueError(
                "tau-grid runs have different recorded calibration settings: "
                f"grid indices 0 and {run['grid_index']}"
            )

    selected = select_policy(runs, args.budget)
    report = {
        "budget": args.budget,
        "grid_size": len(runs),
        "objective": "max_min_recorded_conditional_score",
        "tie_break": ["lower_retention", "lower_grid_index"],
        "feasible": selected is not None,
        "selected": selected,
        "runs": runs,
        "scope": (
            "exact over this indexed generated family; scores use each "
            "policy's own lower-prefix-conditioned references"
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if selected is None:
        print(f"infeasible: no run meets retention budget {args.budget}; wrote {out_path}")
        return 2
    print(
        f"selected grid index {selected['grid_index']} "
        f"(tau={selected['tau']}, retention={selected['retention']:.8f}, "
        f"conditional floor={selected['conditional_score_floor']:.8f}); "
        f"wrote {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
