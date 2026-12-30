import unittest

from ccs_interactive import build_decision_report


class InteractiveCCSTests(unittest.TestCase):
    def setUp(self):
        self.calibration = {
            "calibration": "wilson-score-lower-bound",
            "confidence_level": 0.95,
            "minimum_trials": 30,
            "groups": [
                {"route": "experience", "task_class": "zh-factual",
                 "wilson_lower_bound": 0.90, "eligible_for_ccs_input": True},
                {"route": "reasoning", "task_class": "zh-factual",
                 "wilson_lower_bound": 0.96, "eligible_for_ccs_input": True},
                {"route": "uncalibrated", "task_class": "zh-factual",
                 "wilson_lower_bound": None, "eligible_for_ccs_input": False},
            ],
        }
        self.costs = [
            {"name": "experience", "compute_cost": 0.2, "retrieval_cost": 0.1},
            {"name": "reasoning", "compute_cost": 1.0},
            {"name": "uncalibrated", "compute_cost": 0.01},
        ]

    def report(self, **overrides):
        args = dict(
            task="解释缓存失效原因", task_class="zh-factual",
            minimum_reliability=0.85, error_impact=10,
            cost_unit="normalized-unit", cost_candidates=self.costs,
            calibration_report=self.calibration,
        )
        args.update(overrides)
        return build_decision_report(**args)

    def test_selects_lowest_cost_eligible_route(self):
        result = self.report()
        self.assertEqual(result["selected_route"], "experience")
        self.assertEqual(result["excluded_routes"][0]["route"], "uncalibrated")
        self.assertEqual(result["evidence_status"], "OPERATOR_INPUTS_AND_CALIBRATION_REPORT")

    def test_excludes_route_below_reliability_floor_and_selects_reasoning(self):
        result = self.report(minimum_reliability=0.92)
        self.assertEqual(result["selected_route"], "reasoning")

    def test_abstains_when_no_route_meets_floor(self):
        result = self.report(minimum_reliability=0.99)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["selected_route"], "abstain")

    def test_rejects_mixed_or_invalid_cost_inputs(self):
        with self.assertRaises(ValueError):
            self.report(cost_candidates=[{"name": "experience", "compute_cost": -1}])

    def test_requires_exact_task_class_calibration(self):
        result = self.report(task_class="en-factual")
        self.assertTrue(result["abstained"])
        self.assertEqual(len(result["excluded_routes"]), 3)


if __name__ == "__main__":
    unittest.main()
