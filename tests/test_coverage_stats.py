"""Synthetic checks of the DENPO diagnostics. No model or dataset downloads."""
import unittest

from scripts.explorer_coverage_stats import jaccard, summarize


def row(r, r_prime, z, y="a b c", y_prime="a b d"):
    return dict(
        chosen=y, rejected=y_prime, r_chosen=r, r_rejected=r_prime, r_z=z,
        label_chosen=sum(r > v for v in z) / len(z),
        label_rejected=sum(r_prime > v for v in z) / len(z),
    )


class CoverageStatsTests(unittest.TestCase):
    def test_strict_wins_and_ties_use_all_rows(self):
        rows = [
            row(1, 5, [0, 1, 2, 3]),
            row(2, 3, [0, 1, 2, 3]),  # Ties a comparator.
            row(4, 4, [0, 1, 2, 3]),  # Ties the policy sample.
            row(4, 2, [0, 1, 2, 3]),
        ]
        stats = summarize(rows)
        self.assertEqual(stats["rows"], 4)
        self.assertEqual(stats["n_z"], 4)
        self.assertEqual(stats["y_prime_beats_y"], 0.5)
        self.assertEqual(stats["y_beats_y_prime"], 0.25)
        self.assertEqual(stats["y_prime_beats_all"], 0.25)
        self.assertEqual(stats["distinct_label_rate"], 0.75)
        self.assertEqual(stats["mean_reward_gap"], 0.75)
        self.assertAlmostEqual(stats["mean_bigram_jaccard"], 1 / 3)
        self.assertNotIn("low_coverage_rate", stats)

    def test_word_bigram_sets(self):
        self.assertEqual(jaccard("", "unigram"), 1.0)
        self.assertEqual(jaccard("a b a b", "a b a"), 1.0)
        self.assertEqual(jaccard("A b", "a b"), 0.0)

    def test_low_coverage_threshold_and_intersection(self):
        def tokenize(texts, add_special_tokens):
            self.assertFalse(add_special_tokens)
            return {"input_ids": [s.split() for s in texts]}

        rows = [
            dict(row(1, 2, [0], "a b", ""), logp_t_chosen=-2, logp_t_rejected=-10),
            dict(row(1, 2, [0], "", "a b"), logp_t_chosen=-11, logp_t_rejected=-22),
        ]
        stats = summarize(rows, tokenize)
        self.assertEqual(stats["n_z"], 1)
        self.assertEqual(stats["p90_nll_per_token_y"], 10)
        self.assertEqual(stats["low_coverage_rate"], 0.5)
        self.assertEqual(stats["best_and_low_coverage_rate"], 0.5)
        rows[1]["r_z"] = "[3.0]"
        self.assertEqual(summarize(rows, tokenize)["best_and_low_coverage_rate"], 0)

    def test_invalid_inputs(self):
        for rows in ([], [row(1, 2, [0]), row(1, 2, [0, 0])],
                     [row(1, 2, [float("nan")])], [dict(row(1, 2, [0]), r_z=[])]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)


if __name__ == "__main__":
    unittest.main()
