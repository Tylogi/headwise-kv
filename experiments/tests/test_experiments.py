import csv
import json
from pathlib import Path

import calibrate
import calibrate_gemma4
import locomo_judge
import numpy as np
import pytest
import replay
import ruler_eval
import runtime
import sampled
import systems
import tau2_summary

ROOT = runtime.ROOT


def grid(model):
    return list(systems.plan(model, runtime.METHODS, systems.LENGTHS, 3))


def measurements():
    with (ROOT / "data/systems.csv").open() as f:
        return list(csv.DictReader(f))


def test_grid_matches_each_measurement():
    runs = grid("9b") + grid("27b")
    assert len(grid("9b")) == 126
    assert len(grid("27b")) == 108
    assert {tuple(str(v) for v in r.values()) for r in runs} == {
        tuple(r[k] for k in systems.FIELDS[:4]) for r in measurements()
    }


def test_27b_paired_order():
    pair = ("full_kv", "headwise")
    paired = [p["method"] for p in grid("27b") if p["method"] in pair]
    assert paired == [method for i in range(21) for method in (pair if i % 2 == 0 else pair[::-1])]
    assert [p["method"] for p in grid("9b")[:6]] == list(runtime.METHODS)
    subset = systems.plan("27b", ["headwise"], [161, 162], 3)
    assert [p["method"] for p in subset] == ["headwise"] * 6


def test_pooled_rates_and_oom():
    data = list(systems.aggregate(measurements(), 3))
    assert len(data) == 78
    oom = {(r[0], r[1], r[2]) for r in data if r[3] == "oom" and r[5] == 3}
    assert oom == {("27b", m, 131072) for m in ("full_kv", "headkv_r2", "adakv")}
    numbers = {row[:3]: row[6:] for row in data}
    a = numbers["27b", "headwise", 114688]
    b = numbers["27b", "full_kv", 114688]
    assert round(100 * (1 - a[-1] / b[-1]), 2) == 8.59
    assert tuple(round(x, 2) for x in numbers["9b", "headwise", 131072][:2]) == (5688.92, 97.01)
    assert numbers["9b", "duoattention", 131072][-1] == 8083
    assert tuple(round(x, 2) for x in numbers["27b", "duoattention", 131072][:2]) == (
        1952.46,
        32.81,
    )
    assert tuple(round(x, 2) for x in numbers["27b", "headwise", 131072][:2]) == (1741.15, 34.96)


def test_malformed_runs():
    rows = measurements()[:3]
    for bad in (
        rows[:2],
        rows + rows[:1],
        rows[:2] + [dict(rows[2], decode_steps=128)],
        rows[:2] + [dict(rows[2], prefill_ms="nan")],
        [dict(rows[0], status="timeout")],
    ):
        with pytest.raises(ValueError):
            list(systems.aggregate(bad, 3))
    assert (
        list(systems.aggregate(rows[:2] + [dict(rows[2], status="request_oom")], 3))[0][3]
        == "mixed"
    )


@pytest.mark.parametrize("model,heads", [("9b", 15), ("27b", 42)])
def test_all_settings(model, heads, tmp_path):
    for point in systems.plan(model, runtime.METHODS, systems.LENGTHS, 1):
        method = point["method"]
        requested, n = systems.geometry(model, point["context"])
        assert n + 129 == requested
        env = runtime.settings(model, method, requested, "systems", tmp_path)
        if method in ("full_kv", "headwise"):
            assert env["QWEN35_DEDUP_KQ_MASK"] == env["QWEN35_FAST_KQ_MASK"] == "1"
            assert "QWEN35_KV_BASELINE" not in env
            continue
        assert env["QWEN35_KV_BASELINE_PHYSICAL"] == "1"
        assert env["QWEN35_KV_BASELINE_DECODE_RESERVE"] == "128"
        if method == "duoattention":
            role = json.loads(Path(env["QWEN35_DUOATTENTION_PROFILE"]).read_text())
            assert role["context_size"] == runtime.slot_size(requested)
            group = role["n_query_heads"] // 4
            assert sum(map(len, role["retrieval_heads"].values())) == heads * group
            for indices in role["retrieval_heads"].values():
                for i in range(0, 4 * group, group):
                    assert len(set(indices) & set(range(i, i + group))) in (0, group)
            assert role["recent_size"] + 4 <= role["context_size"] - 512
        elif method == "streamingllm":
            assert int(env["QWEN35_STREAMINGLLM_RECENT_SIZE"]) + 4 == min(
                point["context"] - 512, 70400 if model == "9b" else 91648
            )
        elif method == "headkv_r2":
            scores = json.loads(Path(env["QWEN35_HEADKV_SCORES_FILE"]).read_text())
            assert len(scores) == (512 if model == "9b" else 1560)
            assert env["QWEN35_HEADKV_BASE_CAPACITY"] == ("17600" if model == "9b" else "15274")


def test_runtime_isolation(monkeypatch):
    for key in ("QWEN35_KV_BASELINE", "GEMMA4_FULL_KV_HEADWISE", "LLAMA_ARG_CTX_SIZE"):
        monkeypatch.setenv(key, "stale")
        assert key not in runtime.environment({})
    with pytest.raises(RuntimeError):
        systems.check_activation("duoattention", "KV baseline physical compaction ready:")
    with pytest.raises(RuntimeError):
        systems.check_activation("headwise", "")


def test_duo_profiles(tmp_path):
    with pytest.raises(ValueError, match="--profile systems"):
        runtime.settings("27b", "duoattention", 131073, "quality", tmp_path)
    for model, context, recent in [("9b", 131072, 16861), ("27b", 131073, 16380)]:
        opts = runtime.settings(model, "duoattention", context, "systems", tmp_path)
        role = json.loads(Path(opts["QWEN35_DUOATTENTION_PROFILE"]).read_text())
        assert (role["sink_size"], role["recent_size"]) == (4, recent)
        policy = runtime.read_policy(runtime.PROFILES / model / "systems.env", model)
        group = role["n_query_heads"] // role["n_kv_heads"]
        for row in policy["QWEN35_PER_KV_WINDOWS_BY_LAYER"].split(";"):
            layer, values = row.split(":")
            expected = [
                q for q in range(role["n_query_heads"]) if values.split(",")[q // group] == "0"
            ]
            assert role["retrieval_heads"][layer] == expected


def test_longmemeval_profile(tmp_path):
    for method in runtime.METHODS:
        opts = runtime.settings("9b", method, 131072, "longmemeval", tmp_path)
        if method in runtime.DYNAMIC + runtime.FIXED:
            assert opts["QWEN35_KV_BASELINE_DECODE_RESERVE"] == "8192"
        if method == "headwise":
            assert opts == runtime.settings("9b", method, 131072, "systems", tmp_path)
        if method == "headkv_r2":
            assert opts["QWEN35_HEADKV_BASE_CAPACITY"] == "17600"
    cmd = runtime.command("server", "model", 131072, 8080, "longmemeval")
    assert cmd[cmd.index("-b") + 1] == "1536" and "--no-cache-prompt" in cmd
    for model, ctx in [("9b", 65536), ("27b", 131072)]:
        with pytest.raises(ValueError, match="LongMemEval-S"):
            runtime.settings(model, "headwise", ctx, "longmemeval", tmp_path)


@pytest.mark.parametrize(
    "model,profile,fraction",
    [
        ("9b", "systems", 0.537109375),
        ("9b", "quality", 0.580078125),
        ("9b", "tau099", 0.267578125),
        ("9b", "tau0999", 0.802734375),
        ("27b", "systems", 0.69921875),
        ("27b", "quality", 0.689453125),
        ("35b", "quality", 0.74375),
        ("31b", "quality", 0.90625),
    ],
)
def test_profile_retention(model, profile, fraction):
    env = runtime.read_policy(runtime.PROFILES / model / (profile + ".env"), model)
    table = next(v for k, v in env.items() if "WINDOWS" in k)
    windows = [int(w) or 131072 for row in table.split(";") for w in row.split(":")[1].split(",")]
    assert sum(windows) / len(windows) / 131072 == fraction


def test_ablations():
    policies = dict(replay.replay(ROOT / "data/ablation_scores.csv"))
    with (ROOT / "data/allocation_27b.csv").open() as f:
        results = {row["arm"]: row for row in csv.DictReader(f)}
    assert len(policies) == 6 and policies.keys() == results.keys()
    for name, chosen in policies.items():
        profile = "quality" if name == "seqcalib" else "ablation_" + name
        env = runtime.read_policy(runtime.PROFILES / "27b" / (profile + ".env"), "27b")
        assert sampled.matrix(chosen) == env["QWEN35_PER_KV_WINDOWS_BY_LAYER"]
        kv = sum(w or 131072 for layer in chosen.values() for w in layer) / (64 * 131072)
        assert results[name]["kv_percent"] == f"{100 * kv:.2f}"
        score = 100 * int(results[name]["locomo_correct"]) / int(results[name]["locomo_items"])
        assert results[name]["locomo_percent"] == f"{score:.2f}"
    changes = [
        (a, b)
        for layer in policies["seqcalib"]
        for a, b in zip(policies["seqcalib"][layer], policies["seqcalib_64k"][layer], strict=True)
        if a != b
    ]
    assert sorted(changes) == [(0, 65536)] * 12 + [(32768, 65536)]
    assert results["seqcalib_64k"]["ruler_128k_percent"] == "67.375"


def test_result_counts():
    with (ROOT / "data/tau2_27b.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({(row["run"], row["domain"]) for row in rows}) == 12
    assert sum(int(row["episodes"]) for row in rows) == 3608
    for row in rows:
        episodes = int(row["tasks"]) * int(row["trials"])
        assert int(row["episodes"]) == episodes
        assert row["percent"] == f"{100 * int(row['successes']) / episodes:.2f}"
    with (ROOT / "data/calibration_9b.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({(row["corpus"], row["calibration_tokens"]) for row in rows}) == 12
    assert sum(int(row["unresolved_kept"]) for row in rows) == 58
    for row in rows:
        assert int(row["items"]) == 500
        assert row["reviewed_accuracy_percent"] == f"{int(row['reviewed_correct']) / 5:.1f}"
    with (ROOT / "data/hardware_128k.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({(row["model"], row["gpu"], row["method"]) for row in rows}) == 8
    for row in rows:
        assert row["repeats"] == "3" and row["context"] == "131072"
        oom = (row["model"], row["gpu"], row["method"]) == ("27b", "RTX 3090", "full_kv")
        assert row["status"] == ("oom" if oom else "ok")
        for field in ["peak_gib", "prefill_tok_s", "decode_tok_s"]:
            assert row[field] == "" if oom else float(row[field]) > 0


def test_calibration_presets_match_model_profiles():
    assert set(calibrate.PRESETS.values()) == set(runtime.MODEL_INFO) == set(runtime.MODELS)
    assert sampled.SHAPES.keys() | calibrate_gemma4.MODEL_PRESETS.keys() == calibrate.PRESETS.keys()
    for name, preset in calibrate_gemma4.MODEL_PRESETS.items():
        model = calibrate.PRESETS[name]
        env = runtime.read_policy(runtime.PROFILES / model / "quality.env", model)
        rows = env["GEMMA4_FULL_KV_WINDOWS_BY_LAYER"].split(";")
        assert [int(row.split(":")[0]) for row in rows] == preset["full_layers"]
        assert all(len(row.split(":")[1].split(",")) == preset["n_kv_heads"] for row in rows)


def test_calibration():
    prefix = {3: [0, 8192]}
    assert sampled.prefix([3, 7, 11], 2, 7, prefix, "seqcalib") == {
        3: [0, 8192],
        7: [0, 0],
        11: [8192, 8192],
    }
    assert sampled.prefix([3, 7, 11], 2, 7, prefix, "independent")[3] == [0, 0]
    a = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    b = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    np.testing.assert_array_equal(sampled.cosine(a, b), [1.0, 1.0, 0.0, -1.0])


def test_tau2():
    data = {
        "info": {"num_trials": 2},
        "tasks": [{"id": "1"}],
        "simulations": [
            {"task_id": "1", "trial": 0, "reward_info": {"reward": 1}},
            {
                "task_id": "1",
                "trial": 1,
                "termination_reason": "max_steps",
                "reward_info": {"reward": 0},
            },
        ],
    }
    assert tau2_summary.score(data) == (1, 2, 2, 1, 50.0)
    data["simulations"][1]["trial"] = 0
    with pytest.raises(ValueError):
        tau2_summary.score(data)


def test_quality():
    assert ruler_eval.score_prediction("London", ["LONDON", "Berlin"]) == 0.5
    assert (
        len(ruler_eval.TASKS) * len(ruler_eval.CONTEXTS) * ruler_eval.SELECTED_ROWS_PER_CELL == 1200
    )
    _, plain, evidence, preprocess = locomo_judge.load_prompts(
        ROOT / "quality/LOCOMO_EVIDENCE_JUDGE_PROMPT.md"
    )
    assert "## Evidence" not in plain(1, "q", "a", "b")
    assert "{literal}" in evidence(1, "q", "a", "b", "{literal}")
    assert preprocess(3, "first ; second") == "first"


def test_ruler_budgets(tmp_path):
    assert runtime.quality_budget(131072) == 90368
    assert runtime.quality_budget(4096) == 4096
    for k in (4, 8, 16, 32, 64, 128):
        opts = runtime.settings("27b", "headkv_r2", 131073, "quality", tmp_path, budget_k=k)
        assert int(opts["QWEN35_HEADKV_BASE_CAPACITY"]) == runtime.quality_budget(k * 1024) // 6
