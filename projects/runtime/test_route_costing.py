import unittest

from route_costing import cost_routes


class RouteCostingTests(unittest.TestCase):
    def setUp(self):
        self.model = {
            "schema": "route-cost-model-v1",
            "version": "test-v1",
            "normalized_unit": "unit",
            "device_cost_per_second": {"cpu": 2.0, "cuda": 5.0},
            "retrieval_cpu_cost_per_second": 1.0,
            "latency_cost_per_second": 0.5,
            "opportunity_cost_per_task": 0.1,
        }
        self.measurements = [
            {"route": "reasoning_only_generation", "task_class": "zh", "duration_ms": 2000,
             "metadata": {"generation_seconds": 1.5, "retrieval_seconds": 0.0, "device": "cuda:0", "backend": "hf",
                          "base_model": "base", "base_revision": "rev", "adapter_enabled": False}},
            {"route": "experience_assisted_generation", "task_class": "zh", "duration_ms": 2200,
             "metadata": {"generation_seconds": 1.0, "retrieval_seconds": 0.2, "device": "cuda:0",
                          "backend": "hf", "base_model": "base", "base_revision": "rev",
                          "adapter_enabled": False}},
        ]

    def test_computes_cost_components_using_explicit_rates(self):
        report = cost_routes(self.measurements, self.model)
        self.assertEqual(report["status"], "COST_ESTIMATES_AVAILABLE")
        by_name = {row["name"]: row for row in report["candidates"]}
        self.assertAlmostEqual(by_name["reasoning_only_generation"]["compute_cost"], 7.5)
        self.assertAlmostEqual(by_name["reasoning_only_generation"]["latency_cost"], 1.0)
        self.assertAlmostEqual(by_name["reasoning_only_generation"]["retrieval_cost"], 0.0)
        self.assertAlmostEqual(by_name["experience_assisted_generation"]["compute_cost"], 5.0)
        self.assertAlmostEqual(by_name["experience_assisted_generation"]["retrieval_cost"], 0.2)

    def test_rejects_mixed_route_signatures(self):
        rows = self.measurements + [dict(self.measurements[0], metadata={
            **self.measurements[0]["metadata"], "base_revision": "other"
        })]
        with self.assertRaisesRegex(ValueError, "mixed model/device signatures"):
            cost_routes(rows, self.model)

    def test_unknown_device_and_invalid_measurements_are_counted_as_rejected(self):
        rows = [dict(self.measurements[0], metadata={
            **self.measurements[0]["metadata"], "device": "mps"
        })]
        report = cost_routes(rows, self.model)
        self.assertEqual(report["candidates"], [])
        self.assertEqual(report["rejected_measurement_count"], 1)


    def test_multiple_task_classes_require_exact_class_for_scheduler_ready_candidates(self):
        rows = self.measurements + [
            dict(self.measurements[0], task_class="en")
        ]
        report = cost_routes(rows, self.model)
        self.assertFalse(report["scheduler_ready"])
        self.assertEqual(report["candidates"], [])
        self.assertEqual(len(report["groups"]), 3)
        filtered = cost_routes(rows, self.model, task_class="zh")
        self.assertTrue(filtered["scheduler_ready"])
        self.assertEqual({row["task_class"] for row in filtered["candidates"]}, {"zh"})


    def test_any_rejected_measurement_blocks_scheduler_ready_costs(self):
        invalid = {"route": "bad", "task_class": "zh", "duration_ms": 1, "metadata": {}}
        report = cost_routes(self.measurements + [invalid], self.model)
        self.assertFalse(report["scheduler_ready"])
        self.assertEqual(report["status"], "REJECTED_MEASUREMENTS_PRESENT")
        self.assertEqual(report["candidates"], [])

    def test_missing_retrieval_timing_is_rejected(self):
        row = dict(self.measurements[0], metadata={
            key: value for key, value in self.measurements[0]["metadata"].items()
            if key != "retrieval_seconds"
        })
        report = cost_routes([row], self.model)
        self.assertEqual(report["rejected_measurement_count"], 1)
        self.assertFalse(report["scheduler_ready"])

    def test_rejects_mixed_adapter_fingerprints_within_route(self):
        rows = [
            dict(self.measurements[1], route="adapter_generation",
                 metadata={**self.measurements[1]["metadata"], "adapter_fingerprint": "hash-a"}),
            dict(self.measurements[1], route="adapter_generation",
                 metadata={**self.measurements[1]["metadata"], "adapter_fingerprint": "hash-b"}),
        ]
        with self.assertRaisesRegex(ValueError, "mixed model/device signatures"):
            cost_routes(rows, self.model)

    def test_rejects_mixed_compute_dtypes_within_route(self):
        rows = [
            dict(self.measurements[1], route="adapter_generation",
                 metadata={**self.measurements[1]["metadata"], "compute_dtype": "torch.float16"}),
            dict(self.measurements[1], route="adapter_generation",
                 metadata={**self.measurements[1]["metadata"], "compute_dtype": "torch.bfloat16"}),
        ]
        with self.assertRaisesRegex(ValueError, "mixed model/device signatures"):
            cost_routes(rows, self.model)

    def test_requires_versioned_cost_model(self):
        with self.assertRaisesRegex(ValueError, "schema"):
            cost_routes(self.measurements, {"schema": "wrong"})


if __name__ == "__main__":
    unittest.main()
