import tempfile
import unittest
from pathlib import Path

from evaluate_paired import load_evaluation, run_paired_evaluation, sha256_file, verify_evaluation_hash, render_markdown_report, fingerprint_directory, build_outcome_template


class FakeBackend:
    backend_name = "fake"

    def __init__(self, label):
        self.label = label
        self.calls = []
        self.last_metrics = {"generation_seconds": 0.01, "prompt_tokens": 8}

    def generate(self, messages, max_new_tokens=256):
        self.calls.append((messages, max_new_tokens))
        return self.label + "-answer"


class PairedEvaluationTests(unittest.TestCase):
    def test_loader_splits_reference_from_single_turn_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval.jsonl"
            path.write_text(
                '{"id":"A1","messages":[{"role":"user","content":"question"},'
                '{"role":"assistant","content":"reference"}]}\n',
                encoding="utf-8",
            )
            rows = load_evaluation(path)
        self.assertEqual(rows[0]["prompt"], "question")
        self.assertEqual(rows[0]["reference"], "reference")
        self.assertEqual(rows[0]["prior_turns"], [])

    def test_loader_rejects_malformed_role_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval.jsonl"
            path.write_text(
                '{"id":"A1","messages":[{"role":"assistant","content":"wrong"},'
                '{"role":"assistant","content":"reference"}]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "alternate"):
                load_evaluation(path)

    def test_loader_rejects_non_object_messages(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval.jsonl"
            path.write_text('{"id":"A1","messages":["bad",{"role":"assistant","content":"reference"}]}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                load_evaluation(path)

    def test_loader_rejects_empty_message_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval.jsonl"
            path.write_text('{"id":"A1","messages":[{"role":"user","content":" "},{"role":"assistant","content":"reference"}]}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-empty text"):
                load_evaluation(path)

    def test_three_conditions_use_identical_prompt_order(self):
        rows = [
            {"id": "A", "prompt": "one", "reference": "ref-one", "prior_turns": []},
            {"id": "B", "prompt": "two", "reference": "ref-two", "prior_turns": []},
        ]
        base = FakeBackend("base")
        adapter = FakeBackend("adapter")
        provider_calls = []
        def provider(task):
            provider_calls.append(task)
            return [{"experience_id": "exp-1", "candidate_claim": "claim"}]

        result = run_paired_evaluation(rows, base, adapter, provider, max_new_tokens=32)
        self.assertEqual(list(result), ["base", "adapter", "adapter_with_experience"])
        for condition in result.values():
            self.assertEqual([item["id"] for item in condition], ["A", "B"])
        self.assertEqual(provider_calls, ["one", "two"])
        self.assertEqual(result["base"][0]["experience_status"], "disabled")
        self.assertEqual(result["adapter_with_experience"][0]["experience_ids"], ["exp-1"])
        self.assertEqual(result["adapter_with_experience"][0]["experience_status"], "injected")

    def test_evaluation_hash_must_match_adapter_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval.jsonl"
            path.write_text('{"id":"x"}\n', encoding="utf-8")
            digest = sha256_file(path)
            self.assertEqual(verify_evaluation_hash(path, {"eval_file_sha256": digest}), (digest, True))
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_evaluation_hash(path, {"eval_file_sha256": "0" * 64})
            self.assertEqual(
                verify_evaluation_hash(path, {"eval_file_sha256": "0" * 64}, allow_mismatch=True),
                (digest, False),
            )
            self.assertEqual(verify_evaluation_hash(path, {}), (digest, False))

    def test_outcome_template_covers_every_route_and_task_id(self):
        result = {
            "task_class": "heldout",
            "conditions": {
                "base": [{"task_id": "run-E01"}],
                "adapter": [{"task_id": "run-E01"}],
                "adapter_with_experience": [{"task_id": "run-E01"}],
            },
        }
        rows = build_outcome_template(result)
        self.assertEqual(len(rows), 3)
        self.assertEqual({row["route"] for row in rows}, {
            "base_generation", "adapter_generation", "experience_assisted_generation",
        })
        self.assertTrue(all(row["task_id"] == "run-E01" for row in rows))
        self.assertTrue(all(row["outcome"] == "" for row in rows))

    def test_adapter_fingerprint_tracks_directory_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "adapter"
            root.mkdir()
            (root / "weights.bin").write_bytes(b"weights-a")
            first = fingerprint_directory(root)
            self.assertEqual(first, fingerprint_directory(root))
            (root / "weights.bin").write_bytes(b"weights-b")
            self.assertNotEqual(first, fingerprint_directory(root))

    def test_markdown_report_shows_all_three_conditions_without_scoring(self):
        row = {
            "id": "E01", "prompt": "question", "reference": "reference",
            "output": "answer", "experience_ids": [], "experience_status": "disabled",
            "elapsed_seconds": 0.2, "retrieval_seconds": 0.0, "inference_metrics": {
                "generation_seconds": 0.1, "prompt_tokens": 10, "completion_tokens": 4,
            },
        }
        result = {
            "created_at": "now", "base_model": "base", "base_revision": "rev",
            "evaluation_dataset_sha256": "hash", "adapter_hashes_verified": True,
            "conditions": {
                "base": [dict(row, output="base answer")],
                "adapter": [dict(row, output="adapter answer")],
                "adapter_with_experience": [dict(row, output="memory answer")],
            },
        }
        report = render_markdown_report(result)
        self.assertIn("### Base", report)
        self.assertIn("### Adapter", report)
        self.assertIn("### Adapter + Experience", report)
        self.assertIn("reference", report)
        self.assertIn("does not score correctness", report)

    def test_experience_route_does_not_inject_into_multi_turn_context(self):
        rows = [{
            "id": "multi", "prompt": "follow up", "reference": "ref",
            "prior_turns": [{"user": "first", "assistant": "context"}],
        }]
        provider_calls = []
        result = run_paired_evaluation(
            rows, FakeBackend("base"), FakeBackend("adapter"),
            lambda task: provider_calls.append(task) or [], 32,
        )
        self.assertEqual(provider_calls, [])
        self.assertEqual(
            result["adapter_with_experience"][0]["experience_status"],
            "not_eligible_with_prior_conversation",
        )


if __name__ == "__main__":
    unittest.main()
