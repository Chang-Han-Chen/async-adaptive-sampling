import math
import unittest

import numpy as np

from open_instruct.pass_at_k import compute_pass_at_k_metrics


class TestComputePassAtKMetrics(unittest.TestCase):
    def test_formula_matches_one_minus_comb_ratio_single_prompt(self):
        n, c, k = 8, 3, 4
        wrong = n - c
        expected = 1.0 - math.comb(wrong, k) / math.comb(n, k)
        correct = np.zeros((1, n), dtype=bool)
        correct[0, :c] = True
        m = compute_pass_at_k_metrics(correct)
        self.assertAlmostEqual(m["eval/pass_at_4_unbiased"], expected)
        self.assertAlmostEqual(m["eval/pass_at_1"], c / n)

    def test_two_prompts_n2_matches_maybe_evaluate_mock(self):
        correct = np.array([[True, False], [False, True]])
        m = compute_pass_at_k_metrics(correct)
        self.assertAlmostEqual(m["eval/pass_at_1"], 0.5)
        self.assertAlmostEqual(m["eval/pass_at_2"], 1.0)
        self.assertAlmostEqual(m["eval/pass_at_1_unbiased"], 0.5)
        self.assertAlmostEqual(m["eval/pass_at_2_unbiased"], 1.0)

    def test_unresolved_draws_excluded_from_pass_rates_and_reported(self):
        correct = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=bool)
        known = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=bool)
        metrics = compute_pass_at_k_metrics(correct, known)
        self.assertEqual(metrics["eval/pass_at_1"], 0.375)
        self.assertEqual(metrics["eval/pass_at_2"], 0.75)
        self.assertEqual(metrics["eval/pass_at_4"], 1.0)
        self.assertEqual(metrics["eval/pass_at_1_eligible_prompts"], 2)
        self.assertEqual(metrics["eval/pass_at_4_eligible_prompts"], 1)
        self.assertEqual(metrics["eval/unresolved_draws"], 6)
        empty = compute_pass_at_k_metrics(correct, np.zeros_like(known), "eval/example")
        self.assertEqual(empty["eval/example/pass_at_1_eligible_prompts"], 0)
        self.assertNotIn("eval/example/pass_at_1", empty)

    def test_all_correct(self):
        m = compute_pass_at_k_metrics(np.ones((1, 4), dtype=bool))
        self.assertEqual(m["eval/pass_at_1"], 1.0)
        self.assertEqual(m["eval/pass_at_2_unbiased"], 1.0)

    def test_all_wrong_when_k_fits(self):
        m = compute_pass_at_k_metrics(np.zeros((1, 4), dtype=bool))
        self.assertEqual(m["eval/pass_at_1"], 0.0)
        self.assertEqual(m["eval/pass_at_2_unbiased"], 0.0)

    def test_fewer_than_k_wrong_returns_one(self):
        """Any k-subset must include a correct completion (here k=2, only one wrong)."""
        m = compute_pass_at_k_metrics(np.array([[True, True, True, False]]))
        self.assertEqual(m["eval/pass_at_1"], 0.75)
        self.assertEqual(m["eval/pass_at_2_unbiased"], 1.0)
