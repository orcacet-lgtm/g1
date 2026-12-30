import json
import tempfile
import unittest
from pathlib import Path

from measurement import append_route_measurement


class RouteMeasurementTests(unittest.TestCase):
    def test_appends_observed_record_without_content_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metrics" / "routes.jsonl"
            row = append_route_measurement(
                path, route="experience_retrieval", duration_ms=3.5,
                task_class="technical_qa", task_id="pair-01",
                metadata={"candidate_count": 2},
            )
            saved = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(saved, row)
            self.assertEqual(saved["task_id"], "pair-01")
            self.assertEqual(saved["outcome"], "unlabeled")
            self.assertEqual(saved["metadata"]["candidate_count"], 2)
            self.assertNotIn("query", saved)
            self.assertNotIn("prompt", saved)
            self.assertNotIn("response", saved)

    def test_task_id_is_generated_when_not_supplied(self):
        with tempfile.TemporaryDirectory() as temp:
            row = append_route_measurement(
                Path(temp) / "routes.jsonl", route="model_generation", duration_ms=1
            )
            self.assertTrue(row["task_id"])

    def test_rejects_invalid_duration_and_outcome(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "routes.jsonl"
            with self.assertRaises(ValueError):
                append_route_measurement(path, route="recall", duration_ms=float("nan"))
            with self.assertRaises(ValueError):
                append_route_measurement(path, route="recall", duration_ms=1, outcome="success")
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
