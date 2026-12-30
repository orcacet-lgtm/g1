import hashlib
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from conversation import ConversationEngine, ConversationStore
from individual import IndividualStore
from inference import inspect_adapter, resolve_tokenizer_source, select_inference_dtype


class InferenceDtypeSelectionTests(unittest.TestCase):
    class FakeCuda:
        def __init__(self, available, bf16):
            self.available = available
            self.bf16 = bf16

        def is_available(self):
            return self.available

        def is_bf16_supported(self):
            return self.bf16

    class FakeTorch:
        float32 = "float32"
        float16 = "float16"
        bfloat16 = "bfloat16"

        def __init__(self, available, bf16):
            self.cuda = InferenceDtypeSelectionTests.FakeCuda(available, bf16)

    def test_cpu_uses_float32(self):
        self.assertEqual(select_inference_dtype(self.FakeTorch(False, False)), "float32")

    def test_gpu_without_bf16_uses_float16(self):
        self.assertEqual(select_inference_dtype(self.FakeTorch(True, False)), "float16")

    def test_gpu_with_bf16_uses_bfloat16(self):
        self.assertEqual(select_inference_dtype(self.FakeTorch(True, True)), "bfloat16")


class AdapterInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.adapter = self.root / "adapter"
        self.adapter.mkdir()
        (self.adapter / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}),
            encoding="utf-8",
        )
        (self.adapter / "adapter_model.safetensors").write_bytes(b"test-placeholder")
        (self.root / "lineage.json").write_text(
            json.dumps({
                "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "base_revision": "parent-revision-123",
            }),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def _write_hash_manifest(self, hashes=None):
        if hashes is None:
            hashes = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.adapter.iterdir() if path.is_file()
            }
        (self.root / "lineage.json").write_text(
            json.dumps({
                "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "base_revision": "parent-revision-123",
                "adapter_file_sha256": hashes,
            }),
            encoding="utf-8",
        )

    def test_saved_adapter_tokenizer_is_preferred_when_complete(self):
        (self.adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
        (self.adapter / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        source, kwargs = resolve_tokenizer_source(
            "Qwen/Qwen2.5-0.5B-Instruct", self.adapter, "parent-revision-123"
        )
        self.assertEqual(source, str(self.adapter.resolve()))
        self.assertEqual(kwargs, {})

    def test_base_tokenizer_fallback_keeps_the_pinned_revision(self):
        source, kwargs = resolve_tokenizer_source(
            "Qwen/Qwen2.5-0.5B-Instruct", self.adapter, "parent-revision-123"
        )
        self.assertEqual(source, "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual(kwargs, {"revision": "parent-revision-123"})

    def test_parent_lineage_is_auto_detected_and_pins_revision(self):
        result = inspect_adapter("Qwen/Qwen2.5-0.5B-Instruct", self.adapter)
        self.assertEqual(result["resolved_base_revision"], "parent-revision-123")
        self.assertEqual(Path(result["lineage_path"]), self.root / "lineage.json")
        self.assertFalse(result["adapter_hashes_verified"])

    def test_complete_adapter_hash_manifest_is_verified(self):
        self._write_hash_manifest()
        result = inspect_adapter("Qwen/Qwen2.5-0.5B-Instruct", self.adapter)
        self.assertTrue(result["adapter_hashes_verified"])

    def test_adapter_hash_mismatch_is_rejected(self):
        self._write_hash_manifest()
        (self.adapter / "adapter_model.safetensors").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            inspect_adapter("Qwen/Qwen2.5-0.5B-Instruct", self.adapter)

    def test_incomplete_hash_manifest_is_rejected(self):
        self._write_hash_manifest({"adapter_config.json": "0" * 64})
        with self.assertRaisesRegex(ValueError, "exact file set"):
            inspect_adapter("Qwen/Qwen2.5-0.5B-Instruct", self.adapter)

    def test_explicit_revision_must_match_lineage(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            inspect_adapter(
                "Qwen/Qwen2.5-0.5B-Instruct",
                self.adapter,
                base_revision="different-revision",
            )

    def test_adapter_base_model_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "expects base model"):
            inspect_adapter("another/model", self.adapter)

    def test_lineage_base_model_mismatch_is_rejected(self):
        (self.root / "lineage.json").write_text(
            json.dumps({"base_model": "another/model", "base_revision": "rev"}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Lineage manifest expects"):
            inspect_adapter("Qwen/Qwen2.5-0.5B-Instruct", self.adapter)

    def test_missing_adapter_weights_are_rejected(self):
        (self.adapter / "adapter_model.safetensors").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "No adapter_model"):
            inspect_adapter("Qwen/Qwen2.5-0.5B-Instruct", self.adapter)

    def test_unpinned_adapter_is_rejected(self):
        (self.root / "lineage.json").unlink()
        with self.assertRaisesRegex(ValueError, "unpinned base model"):
            inspect_adapter("Qwen/Qwen2.5-0.5B-Instruct", self.adapter)

    def test_explicit_revision_allows_adapter_without_manifest(self):
        (self.root / "lineage.json").unlink()
        result = inspect_adapter(
            "Qwen/Qwen2.5-0.5B-Instruct",
            self.adapter,
            base_revision="explicit-revision",
        )
        self.assertEqual(result["resolved_base_revision"], "explicit-revision")
        self.assertIsNone(result["lineage"])
        self.assertFalse(result["adapter_hashes_verified"])

    def test_missing_adapter_directory_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            inspect_adapter("Qwen/Qwen2.5-0.5B-Instruct", self.root / "missing")


class FakeBackend:
    backend_name = "test-fake"

    def __init__(self):
        self.calls = []

    def generate(self, messages, max_new_tokens=256):
        self.calls.append((messages, max_new_tokens))
        return "测试回答"


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = ConversationStore(Path(self.temp.name))
        self.session = self.store.new_session()
        self.backend = FakeBackend()
        self.engine = ConversationEngine(self.store, self.backend, max_history_turns=2)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def lifecycle_token(individual):
        state = individual.state()
        return state["state_version"] if state["lifecycle"] == "running" else None

    def test_turn_is_persisted_and_restored(self):
        answer = self.engine.reply(self.session, "你好")
        self.assertEqual(answer, "测试回答")
        restored = ConversationStore(self.temp.name).turns(self.session)
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0]["user"], "你好")
        self.assertEqual(restored[0]["assistant"], "测试回答")

    def test_history_is_reconstructed_for_backend(self):
        self.engine.reply(self.session, "第一问")
        self.engine.reply(self.session, "第二问")
        self.engine.reply(self.session, "第三问")
        messages, _ = self.backend.calls[-1]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], "第三问")

    def test_failed_generation_does_not_commit_turn(self):
        class BrokenBackend:
            backend_name = "broken"
            def generate(self, messages, max_new_tokens=256):
                raise RuntimeError("model unavailable")
        engine = ConversationEngine(self.store, BrokenBackend())
        with self.assertRaises(RuntimeError):
            engine.reply(self.session, "will fail")
        self.assertEqual(self.store.turns(self.session), [])

    def test_pause_before_generation_blocks_backend_call(self):
        individual = IndividualStore(Path(self.temp.name) / "g1")
        individual.initialize("G1")
        individual.set_lifecycle("paused")
        engine = ConversationEngine(
            self.store,
            self.backend,
            lifecycle_token=lambda: self.lifecycle_token(individual),
            commit_guard=individual.commit_guard,
        )
        with self.assertRaisesRegex(RuntimeError, "paused"):
            engine.reply(self.session, "should not generate")
        self.assertEqual(self.backend.calls, [])
        self.assertEqual(self.store.turns(self.session), [])

    def test_pause_during_generation_discards_uncommitted_result(self):
        individual = IndividualStore(Path(self.temp.name) / "g1")
        individual.initialize("G1")

        class PausingBackend:
            backend_name = "pausing-test"
            def generate(self, messages, max_new_tokens=256):
                individual.set_lifecycle("paused")
                return "This result must not be committed"

        engine = ConversationEngine(
            self.store,
            PausingBackend(),
            lifecycle_token=lambda: self.lifecycle_token(individual),
            commit_guard=individual.commit_guard,
        )
        with self.assertRaisesRegex(RuntimeError, "paused"):
            engine.reply(self.session, "pause during generation")
        self.assertEqual(self.store.turns(self.session), [])

    def test_pause_then_resume_during_generation_still_invalidates_result(self):
        individual = IndividualStore(Path(self.temp.name) / "g1")
        individual.initialize("G1")

        class PausingAndResumingBackend:
            backend_name = "pause-resume-test"
            def generate(self, messages, max_new_tokens=256):
                individual.set_lifecycle("paused")
                individual.set_lifecycle("running")
                return "This result must not be committed"

        engine = ConversationEngine(
            self.store,
            PausingAndResumingBackend(),
            lifecycle_token=lambda: self.lifecycle_token(individual),
            commit_guard=individual.commit_guard,
        )
        with self.assertRaisesRegex(RuntimeError, "Lifecycle state changed"):
            engine.reply(self.session, "pause and resume during generation")
        self.assertEqual(self.store.turns(self.session), [])
        self.assertEqual(individual.state()["state_version"], 3)

    def test_pause_between_postcheck_and_commit_is_blocked_by_commit_guard(self):
        individual = IndividualStore(Path(self.temp.name) / "g1")
        individual.initialize("G1")

        @contextmanager
        def pause_and_resume_before_lock():
            # Simulate a pause/resume arriving after inference's post-check but
            # immediately before the commit lock is acquired.
            individual.set_lifecycle("paused")
            individual.set_lifecycle("running")
            with individual.commit_guard() as version:
                yield version

        engine = ConversationEngine(
            self.store,
            self.backend,
            lifecycle_token=lambda: self.lifecycle_token(individual),
            commit_guard=pause_and_resume_before_lock,
        )
        with self.assertRaisesRegex(RuntimeError, "before commit"):
            engine.reply(self.session, "commit race")
        self.assertEqual(self.store.turns(self.session), [])

    def test_conversation_is_not_written_as_experience(self):
        self.engine.reply(self.session, "这只是对话")
        self.assertFalse((Path(self.temp.name) / "experiences.jsonl").exists())

    def test_invalid_session_path_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.turns("../../outside")


if __name__ == "__main__":
    unittest.main()
