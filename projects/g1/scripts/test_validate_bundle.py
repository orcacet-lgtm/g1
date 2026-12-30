import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from validate_bundle import validate_bundle


class BundleValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bundle = self.root / "candidate.zip"
        self.train_file = self.root / "train.jsonl"
        self.eval_file = self.root / "eval.jsonl"
        self.train_file.write_bytes(b"training data\n")
        self.eval_file.write_bytes(b"held-out data\n")
        self.members = {
            "adapter/adapter_config.json": json.dumps({
                "peft_type": "LORA",
                "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
                "r": 16,
                "lora_alpha": 32,
            }).encode(),
            "adapter/adapter_model.safetensors": b"test-weights-placeholder",
            "adapter/tokenizer.json": b"tokenizer-placeholder",
            "evaluation.json": json.dumps([{
                "id": "E01",
                "reference": "reference",
                "base_output": "base",
                "g1_output": "candidate",
            }]).encode(),
        }
        self.lineage = {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "base_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
            "method": "LoRA",
            "quantization": "none",
            "compute_dtype": "torch.bfloat16",
            "train_file_sha256": hashlib.sha256(self.train_file.read_bytes()).hexdigest(),
            "eval_file_sha256": hashlib.sha256(self.eval_file.read_bytes()).hexdigest(),
            "evaluation_sha256": hashlib.sha256(self.members["evaluation.json"]).hexdigest(),
        }
        self.write_bundle()

    def tearDown(self):
        self.temp.cleanup()

    def write_bundle(self, extra=None, mutate_lineage=None, remove_hash=None):
        members = dict(self.members)
        members.update(extra or {})
        lineage = dict(self.lineage)
        hashes = {
            name[len("adapter/"):]: hashlib.sha256(data).hexdigest()
            for name, data in members.items()
            if name.startswith("adapter/")
        }
        if remove_hash:
            hashes.pop(remove_hash, None)
        lineage["adapter_file_sha256"] = hashes
        lineage["train_file_sha256"] = hashlib.sha256(self.train_file.read_bytes()).hexdigest()
        lineage["eval_file_sha256"] = hashlib.sha256(self.eval_file.read_bytes()).hexdigest()
        lineage["evaluation_sha256"] = hashlib.sha256(members["evaluation.json"]).hexdigest()
        lineage["compute_dtype"] = "torch.bfloat16"
        if mutate_lineage:
            lineage.update(mutate_lineage)
        members["lineage.json"] = json.dumps(lineage).encode()
        with zipfile.ZipFile(self.bundle, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)

    def test_valid_bundle_passes_and_reports_hash(self):
        result = validate_bundle(str(self.bundle), str(self.train_file), str(self.eval_file))
        self.assertEqual(result["status"], "valid")
        self.assertTrue(result["training_data_verified"])
        self.assertTrue(result["evaluation_data_verified"])
        self.assertTrue(result["evaluation_output_hash_verified"])
        self.assertEqual(result["adapter_file_count"], 3)
        self.assertEqual(result["evaluation_case_count"], 1)
        self.assertEqual(result["training_method"], "LoRA")

    def test_modified_adapter_file_fails_hash_check(self):
        members = dict(self.members)
        members["adapter/adapter_model.safetensors"] = b"modified"
        lineage = dict(self.lineage)
        lineage["adapter_file_sha256"] = {
            name[len("adapter/"):]: hashlib.sha256(data).hexdigest()
            for name, data in self.members.items() if name.startswith("adapter/")
        }
        members["lineage.json"] = json.dumps(lineage).encode()
        with zipfile.ZipFile(self.bundle, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            validate_bundle(str(self.bundle))

    def test_missing_hash_entry_fails(self):
        self.write_bundle(remove_hash="tokenizer.json")
        with self.assertRaisesRegex(ValueError, "exact file set"):
            validate_bundle(str(self.bundle))

    def test_changed_training_or_evaluation_dataset_fails(self):
        self.train_file.write_bytes(b"changed training data")
        with self.assertRaisesRegex(ValueError, "Training data file"):
            validate_bundle(str(self.bundle), str(self.train_file), str(self.eval_file))
        self.train_file.write_bytes(b"training data\n")
        self.eval_file.write_bytes(b"changed held-out data")
        with self.assertRaisesRegex(ValueError, "evaluation data file"):
            validate_bundle(str(self.bundle), str(self.train_file), str(self.eval_file))

    def test_embedded_evaluation_output_hash_is_required(self):
        self.write_bundle(mutate_lineage={"evaluation_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "evaluation_sha256"):
            validate_bundle(str(self.bundle))

    def test_invalid_compute_dtype_is_rejected(self):
        self.write_bundle(mutate_lineage={"compute_dtype": "auto"})
        with self.assertRaisesRegex(ValueError, "compute_dtype"):
            validate_bundle(str(self.bundle))

    def test_wrong_training_method_fails(self):
        self.write_bundle(mutate_lineage={"method": "QLoRA"})
        with self.assertRaisesRegex(ValueError, "non-quantized LoRA"):
            validate_bundle(str(self.bundle))

    def test_wrong_peft_base_model_fails(self):
        members = dict(self.members)
        config = json.loads(members["adapter/adapter_config.json"])
        config["base_model_name_or_path"] = "another/model"
        members["adapter/adapter_config.json"] = json.dumps(config).encode()
        self.write_bundle(extra=members)
        with self.assertRaisesRegex(ValueError, "does not match lineage"):
            validate_bundle(str(self.bundle))

    def test_duplicate_evaluation_ids_fail(self):
        members = dict(self.members)
        rows = json.loads(members["evaluation.json"])
        members["evaluation.json"] = json.dumps(rows + rows).encode()
        self.write_bundle(extra=members)
        with self.assertRaisesRegex(ValueError, "Duplicate evaluation id"):
            validate_bundle(str(self.bundle))

    def test_zip_slip_member_is_rejected(self):
        self.write_bundle(extra={"../escape.txt": b"bad"})
        with self.assertRaisesRegex(ValueError, "Unsafe ZIP member path"):
            validate_bundle(str(self.bundle))

    def test_invalid_base_revision_fails(self):
        self.write_bundle(mutate_lineage={"base_revision": "main"})
        with self.assertRaisesRegex(ValueError, "immutable base_revision"):
            validate_bundle(str(self.bundle))


if __name__ == "__main__":
    unittest.main()
