import unittest

from scheduler import attach_calibrated_reliability, choose_route


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.routes = [
            {
                "name": "experience",
                "reliability_lower_bound": 0.96,
                "compute_cost": 0.6,
                "latency_cost": 0.2,
                "retrieval_cost": 0.2,
            },
            {
                "name": "reasoning",
                "reliability_lower_bound": 0.99,
                "compute_cost": 1.5,
                "latency_cost": 0.6,
            },
        ]

    def test_lower_cost_experience_route_is_selected_when_error_impact_is_low(self):
        result = choose_route(self.routes, minimum_reliability=0.95, error_impact=10)
        self.assertEqual(result["selected_route"], "experience")
        self.assertFalse(result["abstained"])

    def test_higher_error_impact_can_make_reasoning_route_cheaper_overall(self):
        result = choose_route(self.routes, minimum_reliability=0.95, error_impact=100)
        self.assertEqual(result["selected_route"], "reasoning")

    def test_reliability_floor_excludes_a_cheaper_but_insufficient_route(self):
        routes = [
            {**self.routes[0], "reliability_lower_bound": 0.94},
            self.routes[1],
        ]
        result = choose_route(routes, minimum_reliability=0.95, error_impact=1)
        self.assertEqual(result["selected_route"], "reasoning")
        experience = next(row for row in result["candidates"] if row["name"] == "experience")
        self.assertFalse(experience["meets_reliability_floor"])

    def test_no_route_meets_floor_and_scheduler_abstains(self):
        routes = [{**self.routes[0], "reliability_lower_bound": 0.7}]
        result = choose_route(routes, minimum_reliability=0.95, error_impact=100)
        self.assertEqual(result["selected_route"], "abstain")
        self.assertTrue(result["abstained"])

    def test_empty_candidate_list_abstains(self):
        result = choose_route([], minimum_reliability=0.9, error_impact=10)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["candidates"], [])

    def test_ties_are_deterministic(self):
        routes = [
            {"name": "zeta", "reliability_lower_bound": 0.98, "compute_cost": 1.0},
            {"name": "alpha", "reliability_lower_bound": 0.98, "compute_cost": 1.0},
        ]
        self.assertEqual(
            choose_route(routes, 0.95, 0)["selected_route"],
            "alpha",
        )

    def test_reliability_and_cost_inputs_are_validated(self):
        with self.assertRaises(ValueError):
            choose_route([{**self.routes[0], "reliability_lower_bound": 1.1}], 0.95, 1)
        with self.assertRaises(ValueError):
            choose_route([{**self.routes[0], "compute_cost": -1}], 0.95, 1)
        with self.assertRaises(ValueError):
            choose_route(self.routes, 1.1, 1)
        with self.assertRaises(ValueError):
            choose_route(self.routes, 0.95, float("nan"))

    def test_calibrated_bounds_are_joined_only_for_exact_task_class(self):
        costs = [
            {"name": "experience", "compute_cost": 0.2},
            {"name": "reasoning", "compute_cost": 1.0},
            {"name": "external", "compute_cost": 0.5},
        ]
        report = {
            "confidence_level": 0.95,
            "minimum_trials": 30,
            "groups": [
                {"route": "experience", "task_class": "zh-factual", "successes": 29,
                 "trials": 30, "wilson_lower_bound": 0.82, "eligible_for_ccs_input": True},
                {"route": "reasoning", "task_class": "zh-factual", "successes": 30,
                 "trials": 30, "wilson_lower_bound": 0.88, "eligible_for_ccs_input": True},
                {"route": "external", "task_class": "zh-factual", "successes": 9,
                 "trials": 10, "wilson_lower_bound": None, "eligible_for_ccs_input": False},
                {"route": "experience", "task_class": "en-factual", "successes": 30,
                 "trials": 30, "wilson_lower_bound": 0.88, "eligible_for_ccs_input": True},
            ],
        }
        attached, excluded = attach_calibrated_reliability(costs, report, "zh-factual")
        self.assertEqual([row["name"] for row in attached], ["experience", "reasoning"])
        self.assertEqual(attached[0]["reliability_lower_bound"], 0.82)
        self.assertEqual({row["route"] for row in excluded}, {"external"})
        selected = choose_route(attached, minimum_reliability=0.8, error_impact=10)
        self.assertIn(selected["selected_route"], {"experience", "reasoning"})

    def test_calibration_missing_for_task_class_excludes_route(self):
        attached, excluded = attach_calibrated_reliability(
            [{"name": "experience", "compute_cost": 0.1}],
            {"groups": [{"route": "experience", "task_class": "en", "wilson_lower_bound": 0.9,
                         "eligible_for_ccs_input": True}]},
            "zh",
        )
        self.assertEqual(attached, [])
        self.assertEqual(excluded[0]["route"], "experience")

    def test_invalid_or_duplicate_calibration_is_rejected(self):
        costs = [{"name": "experience"}]
        duplicate = {"groups": [
            {"route": "experience", "task_class": "zh", "wilson_lower_bound": 0.9, "eligible_for_ccs_input": True},
            {"route": "experience", "task_class": "zh", "wilson_lower_bound": 0.8, "eligible_for_ccs_input": True},
        ]}
        with self.assertRaisesRegex(ValueError, "duplicate calibration"):
            attach_calibrated_reliability(costs, duplicate, "zh")
        invalid = {"groups": [
            {"route": "experience", "task_class": "zh", "wilson_lower_bound": 1.1, "eligible_for_ccs_input": True}
        ]}
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            attach_calibrated_reliability(costs, invalid, "zh")

    def test_duplicate_route_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            choose_route([self.routes[0], self.routes[0]], 0.95, 1)


if __name__ == "__main__":
    unittest.main()
