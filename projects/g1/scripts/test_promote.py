import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from promote import (
    REQUIRED_CHECKS,
    adapter_manifest_fingerprint,
    create_promotion_record,
    inspect_candidate,
    prepare_review_context,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PromotionWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.output = self.root / "output"
        self.adapter = self.output / "adapter"
        self.adapter.mkdir(parents=True)
        self.train_file = self.root / "train.jsonl"
        self.eval_file = self.root / "eval.jsonl"
        self.evaluation_file = self.output / "evaluation.json"

        self.train_file.write_text('{"messages":[]}\n', encoding="utf-8")
        self.eval_file.write_text('{"id":"E1","messages":[]}\n', encoding="utf-8")
        self.evaluation_file.write_text(
            json.dumps([{"id": "E1", "base_output": "base", "g1_output": "candidate"}]),
            encoding="utf-8",
        )

        (self.adapter / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}),
            encoding="utf-8",
        )
        (self.adapter / "adapter_model.safetensors").write_bytes(b"adapter-weights")

        self.adapter_hashes = {
            path.name: sha256(path)
            for path in sorted(self.adapter.iterdir())
            if path.is_file()
        }
        self.lineage = {
            "name": "G1",
            "status": "trained_adapter_candidate",
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "base_revision": "immutable-parent-revision",
            "method": "LoRA",
            "quantization": "none",
            "compute_dtype": "torch.bfloat16",
            "train_file_sha256": sha256(self.train_file),
            "eval_file_sha256": sha256(self.eval_file),
            "evaluation_sha256": sha256(self.evaluation_file),
            "adapter_file_sha256": self.adapter_hashes,
        }
        self._write_lineage()

    def tearDown(self):
        self.temp.cleanup()

    def _write_lineage(self):
        (self.output / "lineage.json").write_text(
            json.dumps(self.lineage, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _approved_review(self):
        candidate = inspect_candidate(
            self.output, self.train_file, self.eval_file, self.adapter
        )
        review = prepare_review_context(candidate)
        review["decision"] = "approve"
        review["reviewer"] = "human-reviewer"
        review["reviewed_at"] = "2026-12-12T12:00:00+08:00"
        review["checks"] = {name: True for name in REQUIRED_CHECKS}
        path = self.root / "review.json"
        path.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
        return path, review

    def test_prepare_review_contains_exact_artifact_fingerprints(self):
        candidate = inspect_candidate(
            self.output, self.train_file, self.eval_file, self.adapter
        )
        review = prepare_review_context(candidate)
        self.assertEqual(review["parent_revision"], self.lineage["base_revision"])
        self.assertEqual(review["training_data_sha256"], self.lineage["train_file_sha256"])
        self.assertEqual(review["evaluation_data_sha256"], self.lineage["eval_file_sha256"])
        self.assertEqual(review["evaluation_sha256"], self.lineage["evaluation_sha256"])
        self.assertEqual(
            review["adapter_manifest_sha256"],
            adapter_manifest_fingerprint(self.adapter_hashes),
        )

    def test_valid_review_writes_human_gated_record(self):
        review_path, _ = self._approved_review()
        record = create_promotion_record(
            self.output, self.train_file, self.eval_file, review_path, self.adapter
        )
        saved = json.loads((self.output / "promotion_record.json").read_text(encoding="utf-8"))
        self.assertEqual(record["decision"], "human_review_approved_candidate")
        self.assertEqual(saved["adapter_file_sha256"], self.adapter_hashes)
        self.assertEqual(saved["training_data_sha256"], self.lineage["train_file_sha256"])
        self.assertEqual(saved["evaluation_data_sha256"], self.lineage["eval_file_sha256"])

    def test_changed_adapter_file_blocks_promotion(self):
        review_path, _ = self._approved_review()
        (self.adapter / "adapter_model.safetensors").write_bytes(b"tampered-weights")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            create_promotion_record(
                self.output, self.train_file, self.eval_file, review_path, self.adapter
            )

    def test_changed_training_dataset_blocks_promotion(self):
        review_path, _ = self._approved_review()
        self.train_file.write_text('{"messages":[{"role":"user","content":"changed"}]}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Training dataset changed"):
            create_promotion_record(
                self.output, self.train_file, self.eval_file, review_path, self.adapter
            )

    def test_changed_evaluation_dataset_blocks_promotion(self):
        review_path, _ = self._approved_review()
        self.eval_file.write_text('{"id":"E2","messages":[]}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "evaluation dataset changed"):
            create_promotion_record(
                self.output, self.train_file, self.eval_file, review_path, self.adapter
            )

    def test_changed_evaluation_output_blocks_promotion(self):
        review_path, _ = self._approved_review()
        self.evaluation_file.write_text('{"changed":true}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Evaluation output changed"):
            create_promotion_record(
                self.output, self.train_file, self.eval_file, review_path, self.adapter
            )

    def test_review_cannot_be_reused_for_a_different_adapter_fingerprint(self):
        review_path, review = self._approved_review()
        review["adapter_manifest_sha256"] = "0" * 64
        review_path.write_text(json.dumps(review), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "adapter_manifest_sha256"):
            create_promotion_record(
                self.output, self.train_file, self.eval_file, review_path, self.adapter
            )

    def test_candidate_without_adapter_hash_manifest_is_rejected(self):
        self.lineage.pop("adapter_file_sha256")
        self._write_lineage()
        with self.assertRaisesRegex(ValueError, "adapter_file_sha256"):
            inspect_candidate(self.output, self.train_file, self.eval_file, self.adapter)

    def test_non_lora_candidate_is_rejected(self):
        self.lineage["method"] = "QLoRA"
        self._write_lineage()
        with self.assertRaisesRegex(ValueError, "non-quantized LoRA"):
            inspect_candidate(self.output, self.train_file, self.eval_file, self.adapter)

    def test_review_must_approve_every_required_check(self):
        review_path, review = self._approved_review()
        review["checks"][REQUIRED_CHECKS[-1]] = False
        review_path.write_text(json.dumps(review), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "results_reproducible"):
            create_promotion_record(
                self.output, self.train_file, self.eval_file, review_path, self.adapter
            )

    def test_adapter_manifest_fingerprint_is_stable(self):
        first = adapter_manifest_fingerprint(self.adapter_hashes)
        reordered = dict(reversed(list(self.adapter_hashes.items())))
        self.assertEqual(first, adapter_manifest_fingerprint(reordered))


if __name__ == "__main__":
    unittest.main()
