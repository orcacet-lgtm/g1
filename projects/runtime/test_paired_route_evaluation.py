import unittest

from paired_route_evaluation import evaluate_paired_routes


class PairedRouteEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.measurements = [
            {"task_id": "t1", "task_class": "zh-factual", "route": "experience", "duration_ms": 10},
            {"task_id": "t1", "task_class": "zh-factual", "route": "reasoning", "duration_ms": 30},
            {"task_id": "t2", "task_class": "zh-factual", "route": "experience", "duration_ms": 12},
            {"task_id": "t2", "task_class": "zh-factual", "route": "reasoning", "duration_ms": 28},
            {"task_id": "t3", "task_class": "en-procedure", "route": "experience", "duration_ms": 8},
            {"task_id": "t3", "task_class": "en-procedure", "route": "reasoning", "duration_ms": 40},
        ]
        self.outcomes = [
            {"task_id": "t1", "task_class": "zh-factual", "route": "experience", "outcome": "success", "evaluator_id": "blind-a", "rubric_version": "r1"},
            {"task_id": "t1", "task_class": "zh-factual", "route": "reasoning", "outcome": "success", "evaluator_id": "blind-a", "rubric_version": "r1"},
            {"task_id": "t2", "task_class": "zh-factual", "route": "experience", "outcome": "failure", "evaluator_id": "blind-a", "rubric_version": "r1"},
            {"task_id": "t2", "task_class": "zh-factual", "route": "reasoning", "outcome": "success", "evaluator_id": "blind-a", "rubric_version": "r1"},
            {"task_id": "t3", "task_class": "en-procedure", "route": "experience", "outcome": "success", "evaluator_id": "blind-a", "rubric_version": "r1"},
            {"task_id": "t3", "task_class": "en-procedure", "route": "reasoning", "outcome": "failure", "evaluator_id": "blind-a", "rubric_version": "r1"},
        ]

    def test_reports_paired_outcomes_and_durations_by_class(self):
        report = evaluate_paired_routes(self.measurements, self.outcomes, "experience", "reasoning")
        self.assertEqual(report["paired_tasks"], 3)
        self.assertEqual(report["overall"]["route_a_successes"], 2)
        self.assertEqual(report["overall"]["route_b_successes"], 2)
        self.assertEqual(report["overall"]["a_only_successes"], 1)
        self.assertEqual(report["overall"]["b_only_successes"], 1)
        self.assertIn("zh-factual", report["by_task_class"])
        self.assertAlmostEqual(report["overall"]["route_a_mean_duration_ms"], 10.0)

    def test_excludes_missing_pairs(self):
        report = evaluate_paired_routes(self.measurements[:2], self.outcomes, "experience", "reasoning")
        self.assertEqual(report["paired_tasks"], 1)
        self.assertEqual(len(report["excluded_tasks"]), 2)

    def test_task_class_mismatch_is_excluded(self):
        outcomes = [dict(row) for row in self.outcomes]
        outcomes[1]["task_class"] = "other"
        report = evaluate_paired_routes(self.measurements, outcomes, "experience", "reasoning")
        self.assertEqual(report["paired_tasks"], 2)
        self.assertTrue(any(row["task_id"] == "t1" for row in report["excluded_tasks"]))

    def test_duplicate_measurements_and_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate measurement"):
            evaluate_paired_routes(self.measurements + [self.measurements[0]], self.outcomes, "experience", "reasoning")
        with self.assertRaisesRegex(ValueError, "duplicate outcome"):
            evaluate_paired_routes(self.measurements, self.outcomes + [self.outcomes[0]], "experience", "reasoning")

    def test_rejects_missing_evaluator_or_invalid_outcome(self):
        outcomes = [dict(row) for row in self.outcomes]
        outcomes[0]["evaluator_id"] = ""
        with self.assertRaisesRegex(ValueError, "evaluator_id"):
            evaluate_paired_routes(self.measurements, outcomes, "experience", "reasoning")
        outcomes = [dict(row) for row in self.outcomes]
        outcomes[0]["outcome"] = "maybe"
        with self.assertRaisesRegex(ValueError, "success or failure"):
            evaluate_paired_routes(self.measurements, outcomes, "experience", "reasoning")


if __name__ == "__main__":
    unittest.main()
