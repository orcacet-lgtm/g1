import unittest

from ccs_calibrate_and_decide import build_ccs_decision


class CCSCalibrationDecisionTests(unittest.TestCase):
    def setUp(self):
        self.model = {
            "schema": "route-cost-model-v1",
            "version": "calibration-test-v1",
            "normalized_unit": "unit",
            "device_cost_per_second": {"cpu": 1.0},
            "retrieval_cpu_cost_per_second": 1.0,
            "latency_cost_per_second": 0.1,
            "opportunity_cost_per_task": 0.0,
        }
        self.measurements = []
        self.outcomes = []
        for index in range(3):
            task_id = f"task-{index}"
            for route, duration, retrieval in (
                ("experience_assisted_generation", 1000, 0.1),
                ("reasoning_only_generation", 2500, 0.0),
            ):
                self.measurements.append({
                    "task_id": task_id, "task_class": "zh-factual", "route": route,
                    "duration_ms": duration,
                    "metadata": {
                        "generation_seconds": duration / 1000,
                        "retrieval_seconds": retrieval,
                        "device": "cpu", "backend": "fake", "base_model": "test",
                        "base_revision": "rev1", "adapter_enabled": False,
                    },
                })
                self.outcomes.append({
                    "task_id": task_id, "task_class": "zh-factual", "route": route,
                    "outcome": "success", "evaluator_id": "blind-reviewer",
                    "rubric_version": "rubric-v1",
                })

    def test_builds_scheduler_decision_from_paired_measured_evidence(self):
        report = build_ccs_decision(
            self.measurements, self.outcomes, self.model, "zh-factual",
            minimum_reliability=0.0, error_impact=10.0, minimum_trials=3,
        )
        self.assertEqual(report["matched_task_count"], 3)
        self.assertEqual(report["status"], "OFFLINE_CCS_DECISION")
        self.assertEqual(report["scheduler_decision"]["selected_route"], "experience_assisted_generation")
        self.assertEqual(len(report["cost_estimates"]), 2)

    def test_insufficient_calibration_abstains_without_lowering_floor(self):
        report = build_ccs_decision(
            self.measurements[:2], self.outcomes[:2], self.model, "zh-factual",
            minimum_reliability=0.5, error_impact=10.0, minimum_trials=30,
        )
        self.assertTrue(report["scheduler_decision"]["abstained"])
        self.assertEqual(report["scheduler_decision"]["selected_route"], "abstain")

    def test_mismatched_task_pairs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must match exactly"):
            build_ccs_decision(
                self.measurements, self.outcomes[:-1], self.model, "zh-factual",
                minimum_reliability=0.0, error_impact=1.0, minimum_trials=1,
            )

    def test_duplicate_outcomes_and_missing_rubric_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate outcome"):
            build_ccs_decision(
                self.measurements, self.outcomes + [self.outcomes[0]], self.model, "zh-factual",
                minimum_reliability=0.0, error_impact=1.0, minimum_trials=1,
            )
        rows = [dict(row) for row in self.outcomes]
        rows[0]["rubric_version"] = ""
        with self.assertRaisesRegex(ValueError, "rubric_version"):
            build_ccs_decision(
                self.measurements, rows, self.model, "zh-factual",
                minimum_reliability=0.0, error_impact=1.0, minimum_trials=1,
            )


if __name__ == "__main__":
    unittest.main()
