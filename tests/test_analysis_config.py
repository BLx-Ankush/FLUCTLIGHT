"""The analysis constants that Stage 5 reads from the frozen configuration."""

import unittest

import support
from cc001.config import ConfigError


class AnalysisConfigTests(unittest.TestCase):
    def test_frozen_values_are_read_from_the_file(self):
        analysis = support.make_config().analysis
        self.assertEqual(analysis.primary_metric, "normalized_lauc")
        self.assertEqual(analysis.practical_threshold, 0.02)
        self.assertEqual(analysis.threshold_bounds, (-0.02, 0.02))
        self.assertEqual(analysis.t_critical, 2.7764451)
        self.assertEqual(analysis.required_seeds, 5)
        self.assertEqual(analysis.source_tolerance, 0.02)
        self.assertEqual(analysis.source_tolerance_correct_count, 120)
        self.assertEqual(analysis.source_examples, 6000)
        self.assertEqual(analysis.effective_rank_zero_value, 0.0)
        self.assertEqual(analysis.effective_rank_zero_tolerance, 1e-12)

    def assert_rejected(self, path, value, expected):
        def mutate(raw):
            support.set_path(raw, path, value)

        with self.assertRaises(ConfigError) as context:
            support.make_config(mutate)
        self.assertIn(expected, str(context.exception))

    def test_invalid_values_are_rejected_with_the_key_name(self):
        cases = [
            (["analysis", "primary", "metric"], "accuracy", "analysis.primary.metric"),
            (["analysis", "primary", "practical_effect_threshold"], 0.0, "practical_effect_threshold"),
            (["analysis", "primary", "practical_effect_threshold"], 0.05, "threshold_bounds"),
            (["analysis", "primary", "threshold_bounds"], [-0.02, 0.03], "threshold_bounds"),
            (["analysis", "primary", "threshold_bounds"], [0.02], "threshold_bounds"),
            (["analysis", "primary", "threshold_sides"], "one-sided", "threshold_sides"),
            (["analysis", "primary", "equivalence_claims"], "allowed", "equivalence_claims"),
            (["analysis", "primary", "t_critical_two_sided_95_df4"], 2.5, "t_critical_two_sided_95_df4"),
            (["analysis", "primary", "t_critical_two_sided_95_df4"], 1.96, "4 degrees of freedom"),
            (["analysis", "source_comparability", "tolerance"], 0.03, "tolerance_correct_count"),
            (["analysis", "source_comparability", "tolerance"], 0.0, "tolerance"),
            (["analysis", "source_comparability", "tolerance_correct_count"], 121, "tolerance_correct_count"),
            (["evaluation", "diagnostics", "effective_rank_zero_matrix_value"], 1.0, "effective_rank_zero_matrix_value"),
            (["evaluation", "diagnostics", "effective_rank_zero_tolerance"], 0.0, "effective_rank_zero_tolerance"),
            (["evaluation", "diagnostics", "effective_rank_zero_tolerance"], 0.5, "effective_rank_zero_tolerance"),
        ]
        for path, value, expected in cases:
            with self.subTest(path=".".join(path), value=value):
                self.assert_rejected(path, value, expected)

    def test_missing_values_are_rejected_without_defaults(self):
        paths = [
            ["analysis", "primary"], ["analysis", "source_comparability"],
            ["analysis", "primary", "practical_effect_threshold"], ["analysis", "primary", "threshold_bounds"],
            ["analysis", "primary", "t_critical_two_sided_95_df4"], ["analysis", "source_comparability", "tolerance"],
            ["analysis", "source_comparability", "tolerance_correct_count"],
            ["evaluation", "diagnostics", "effective_rank_zero_matrix_value"],
            ["evaluation", "diagnostics", "effective_rank_zero_tolerance"],
        ]
        for path in paths:
            with self.subTest(path=".".join(path)):
                def mutate(raw, path=path):
                    support.del_path(raw, path)

                with self.assertRaises(ConfigError) as context:
                    support.make_config(mutate)
                self.assertIn(path[-1], str(context.exception))

    def test_tolerance_count_uses_exact_arithmetic(self):
        # 0.1 x 6000 = 600 exactly, although 0.1 is not exactly representable in binary floating point.
        def mutate(raw):
            support.set_path(raw, ["analysis", "source_comparability", "tolerance"], 0.1)
            support.set_path(raw, ["analysis", "source_comparability", "tolerance_correct_count"], 600)

        analysis = support.make_config(mutate).analysis
        self.assertEqual((analysis.source_tolerance, analysis.source_tolerance_correct_count), (0.1, 600))


if __name__ == "__main__":
    unittest.main()
