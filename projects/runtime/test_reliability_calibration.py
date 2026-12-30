import unittest

from reliability_calibration import calibrate_groups, wilson_lower_bound


class ReliabilityCalibrationTests(unittest.TestCase):
    def test_perfect_successes_have_conservative_bound_below_one(self):
        bound = wilson_lower_bound(30, 30, 0.95)
        self.assertGreater(bound, 0.8)
        self.assertLess(bound, 1.0)

    def test_zero_successes_have_zero_lower_bound(self):
        self.assertEqual(wilson_lower_bound(0, 30), 0.0)

    def test_small_sample_is_not_eligible_for_scheduler_input(self):
        report = calibrate_groups(
            [{"route": "experience", "task_class": "low-risk-factual", "successes": 9, "trials": 10}],
            minimum_trials=30,
        )
        row = report["groups"][0]
        self.assertIsNone(row["wilson_lower_bound"])
        self.assertFalse(row["eligible_for_ccs_input"])

    def test_sufficient_sample_returns_separate_task_class_bounds(self):
        report = calibrate_groups([
            {"route": "experience", "task_class": "zh", "successes": 28, "trials": 30},
            {"route": "experience", "task_class": "en", "successes": 29, "trials": 30},
        ])
        self.assertEqual(len(report["groups"]), 2)
        self.assertTrue(all(row["eligible_for_ccs_input"] for row in report["groups"]))
        self.assertGreater(
            report["groups"][1]["wilson_lower_bound"],
            report["groups"][0]["wilson_lower_bound"],
        )

    def test_invalid_counts_and_duplicate_groups_are_rejected(self):
        with self.assertRaises(ValueError):
            wilson_lower_bound(11, 10)
        with self.assertRaises(ValueError):
            wilson_lower_bound(1, 0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            calibrate_groups([
                {"route": "reasoning", "task_class": "general", "successes": 9, "trials": 10},
                {"route": "reasoning", "task_class": "general", "successes": 8, "trials": 10},
            ])

    def test_invalid_confidence_is_rejected_even_for_empty_data(self):
        with self.assertRaises(ValueError):
            wilson_lower_bound(8, 10, 1.0)
        with self.assertRaisesRegex(ValueError, "confidence_level"):
            calibrate_groups([], confidence_level=1.0)


if __name__ == "__main__":
    unittest.main()
