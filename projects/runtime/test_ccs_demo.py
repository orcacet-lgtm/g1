import json
import tempfile
import unittest
from pathlib import Path

from ccs_demo import EVIDENCE_LABEL, run_demo


FIXTURE = Path(__file__).parent / "fixtures" / "ccs_synthetic_demo.json"


class CCSDemoTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_demo_is_labeled_synthetic_and_routes_by_calibrated_cost(self):
        result = run_demo(self.data)
        self.assertEqual(result["evidence_label"], EVIDENCE_LABEL)
        self.assertEqual(
            [row["selected_route"] for row in result["scenarios"]],
            ["experience", "reasoning", "abstain"],
        )
        self.assertTrue(result["scenarios"][2]["abstained"])

    def test_under_sampled_route_is_excluded(self):
        data = {
            "minimum_trials": 30,
            "outcomes": [
                {"route": "experience", "task_class": "task", "successes": 9, "trials": 10},
                {"route": "reasoning", "task_class": "task", "successes": 40, "trials": 40},
            ],
            "scenarios": [{
                "task_class": "task",
                "minimum_reliability": 0.8,
                "error_impact": 10,
                "candidates": [
                    {"name": "experience", "compute_cost": 0.01},
                    {"name": "reasoning", "compute_cost": 2.0},
                ],
            }],
        }
        result = run_demo(data)["scenarios"][0]
        self.assertEqual(result["selected_route"], "reasoning")
        self.assertEqual(result["calibration_exclusions"][0]["route"], "experience")

    def test_duplicate_task_class_is_rejected(self):
        data = self.data.copy()
        data["scenarios"] = data["scenarios"] + [data["scenarios"][0]]
        with self.assertRaisesRegex(ValueError, "duplicate scenario"):
            run_demo(data)

    def test_output_file_contains_same_synthetic_evidence_label(self):
        # The CLI serialization contract is intentionally simple and JSON-safe.
        result = run_demo(self.data)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.json"
            target.write_text(json.dumps(result), encoding="utf-8")
            loaded = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(loaded["evidence_label"], EVIDENCE_LABEL)


if __name__ == "__main__":
    unittest.main()
