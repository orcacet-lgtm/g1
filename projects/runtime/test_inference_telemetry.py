import json
import tempfile
import unittest
from pathlib import Path

from inference_telemetry import read_jsonl, summarize_records


class InferenceTelemetryTests(unittest.TestCase):
    def sample(self, **overrides):
        row = {
            "generation_seconds": 2.0,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "backend": "transformers-peft",
            "base_model": "model-a",
            "base_revision": "revision-a",
            "device": "cuda:0",
            "adapter_enabled": True,
            "session_id": "session-1",
            "model_load_seconds": 12.0,
            "cuda_peak_allocated_bytes": 100,
            "cuda_peak_reserved_bytes": 150,
        }
        row.update(overrides)
        return row

    def test_summarizes_measured_latency_tokens_and_memory(self):
        report = summarize_records([
            self.sample(),
            self.sample(generation_seconds=4.0, completion_tokens=40,
                        cuda_peak_allocated_bytes=200, session_id="session-1"),
        ])
        self.assertEqual(report["evidence_status"], "OBSERVED_RUNTIME_METRICS_ONLY")
        self.assertEqual(report["valid_sample_count"], 2)
        group = report["groups"][0]
        self.assertEqual(group["generation_seconds"]["median"], 3.0)
        self.assertEqual(group["completion_tokens_total"], 60)
        self.assertEqual(group["cuda_peak_allocated_bytes_max"], 200)
        self.assertEqual(group["distinct_sessions_with_load_measurement"], 1)
        self.assertIn("No monetary", " ".join(report["limitations"]))

    def test_rejects_invalid_and_nonfinite_measurements(self):
        report = summarize_records([
            self.sample(generation_seconds=float("nan")),
            self.sample(prompt_tokens=True),
            self.sample(generation_seconds=0),
        ])
        self.assertEqual(report["evidence_status"], "INSUFFICIENT_DATA")
        self.assertEqual(report["rejected_record_count"], 3)
        self.assertEqual(report["groups"], [])

    def test_separates_different_devices_and_adapter_states(self):
        report = summarize_records([
            self.sample(),
            self.sample(device="cpu", adapter_enabled=False),
        ])
        self.assertEqual(len(report["groups"]), 2)

    def test_jsonl_reader_counts_malformed_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text(
                json.dumps(self.sample()) + "\n" + "{bad json\n",
                encoding="utf-8",
            )
            records, malformed = read_jsonl(path)
            self.assertEqual(len(records), 1)
            self.assertEqual(malformed, 1)

    def test_empty_input_is_insufficient(self):
        report = summarize_records([])
        self.assertEqual(report["evidence_status"], "INSUFFICIENT_DATA")
        self.assertEqual(report["valid_sample_count"], 0)


if __name__ == "__main__":
    unittest.main()
