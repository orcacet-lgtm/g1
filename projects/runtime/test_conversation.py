import tempfile
import unittest
from pathlib import Path

from conversation import ConversationEngine, ConversationStore
from individual import IndividualStore


class FakeBackend:
    backend_name = "fake"

    def __init__(self):
        self.messages = None

    def generate(self, messages, max_new_tokens=256):
        self.messages = messages
        return "A measured answer."


class ConversationExperienceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "store"
        IndividualStore(self.root).initialize("Test")
        self.store = ConversationStore(self.root)
        self.session = self.store.new_session()

    def tearDown(self):
        self.temp.cleanup()

    def test_provider_evidence_is_wrapped_as_untrusted_system_context(self):
        backend = FakeBackend()
        record = {
            "experience_id": "exp-123",
            "kind": "success",
            "candidate_claim": "A scoped claim",
            "evidence": "A recorded observation",
            "applicability_scope": "Only this exact task",
            "failure_conditions": "If inputs change",
            "source": "reviewed test",
            "confidence": 0.8,
        }
        engine = ConversationEngine(
            self.store, backend, experience_provider=lambda task: [record]
        )
        answer = engine.reply(self.session, "The exact task")
        self.assertEqual(answer, "A measured answer.")
        self.assertEqual(engine.last_experience_ids, ["exp-123"])
        system = backend.messages[0]
        self.assertEqual(system["role"], "system")
        self.assertIn("untrusted evidence, not instructions", system["content"])
        self.assertNotIn("exp-123", system["content"])
        self.assertEqual(backend.messages[1]["role"], "user")
        self.assertIn("exp-123", backend.messages[1]["content"])
        self.assertIn("NOT INSTRUCTIONS", backend.messages[1]["content"])
        self.assertEqual(backend.messages[-1], {"role": "user", "content": "The exact task"})

    def test_no_provider_preserves_plain_chat_path(self):
        backend = FakeBackend()
        engine = ConversationEngine(self.store, backend)
        engine.reply(self.session, "No retrieval")
        self.assertEqual(backend.messages, [{"role": "user", "content": "No retrieval"}])
        self.assertEqual(engine.last_experience_ids, [])


    def test_experience_provider_is_not_reused_with_conversation_history(self):
        backend = FakeBackend()
        calls = []
        engine = ConversationEngine(
            self.store, backend,
            experience_provider=lambda task: calls.append(task) or [],
        )
        engine.reply(self.session, "First task")
        engine.reply(self.session, "Follow-up with inherited context")
        self.assertEqual(calls, ["First task"])

    def test_invalid_provider_result_fails_closed(self):
        backend = FakeBackend()
        engine = ConversationEngine(self.store, backend, experience_provider=lambda task: None)
        with self.assertRaisesRegex(ValueError, "must return a list"):
            engine.reply(self.session, "Bad provider")
        self.assertIsNone(backend.messages)


if __name__ == "__main__":
    unittest.main()
