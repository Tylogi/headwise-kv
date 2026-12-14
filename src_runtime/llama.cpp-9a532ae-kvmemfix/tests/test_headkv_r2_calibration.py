#!/usr/bin/env python3

import importlib.util
from pathlib import Path
import unittest


SCRIPT = Path(__file__).parents[1] / "scripts" / "headkv_r2_calibration.py"
SPEC = importlib.util.spec_from_file_location("headkv_r2_calibration", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class HeadKVR2CalibrationTests(unittest.TestCase):
    def test_qwen36_27b_runtime_geometry(self):
        self.assertEqual(MODULE.DEFAULT_LAYERS, 65)
        self.assertEqual(MODULE.DEFAULT_HEADS, 24)
        self.assertEqual(MODULE.ACTIVE_LAYERS, tuple(range(3, 64, 4)))

    def test_official_grid_has_one_hundred_samples(self):
        lengths = MODULE.rounded_linspace(1000, 128000, 5)
        depths = MODULE.rounded_linspace(0, 100, 10)
        self.assertEqual(lengths, [1000, 32750, 64500, 96250, 128000])
        self.assertEqual(depths, [0, 11, 22, 33, 44, 56, 67, 78, 89, 100])
        self.assertEqual(2 * len(lengths) * len(depths), 100)

    def test_qa_f1_matches_official_normalization(self):
        self.assertEqual(MODULE.qa_f1_score("The quick, brown fox", "quick brown fox"), 1.0)
        self.assertAlmostEqual(MODULE.qa_f1_score("quick fox", "quick brown fox"), 0.8)
        self.assertEqual(MODULE.qa_f1_score("unrelated", "quick brown fox"), 0.0)

    def test_exact_and_fuzzy_needle_spans(self):
        self.assertEqual(MODULE.find_needle_span([1, 2, 3, 4], [2, 3]), (1, 3, 1.0, True))
        start, end, overlap, exact = MODULE.find_needle_span([1, 8, 3, 4], [2, 3])
        self.assertEqual((start, end, exact), (2, 4, False))
        self.assertEqual(overlap, 0.5)

    def test_insertion_respects_buffer_and_sentence_boundary(self):
        result, insertion = MODULE.insert_needle_tokens(
            list(range(20)), [90, 91], 50, 16, 4, {3, 7, 11}
        )
        self.assertEqual(len(result), 12)
        self.assertEqual(insertion, 4)
        self.assertEqual(result[4:6], [90, 91])

    def test_only_accepted_samples_are_averaged(self):
        rows = [
            {"sample_id": "a", "accepted": True, "head_scores": [1.0, 3.0]},
            {"sample_id": "b", "accepted": False, "head_scores": [100.0, 100.0]},
            {"sample_id": "c", "accepted": True, "head_scores": [3.0, 5.0]},
        ]
        scores, accepted = MODULE.aggregate_scores(rows, 2)
        self.assertEqual(scores, [2.0, 4.0])
        self.assertEqual([row["sample_id"] for row in accepted], ["a", "c"])

    def test_headkv_budget_is_globally_conserved_for_uniform_scores(self):
        layer_scores = [[1.0] * 4 for _ in range(3)]
        for beta in (1.005, 1.1, 2.0, 10.0):
            capacities = [
                MODULE.allocate_headkv_capacities(layer_scores, layer, 100, beta)
                for layer in range(3)
            ]
            self.assertEqual(capacities, [[100] * 4 for _ in range(3)])


if __name__ == "__main__":
    unittest.main()
