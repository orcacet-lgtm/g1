import json
import tempfile
import unittest
from pathlib import Path

from conversation import ConversationStore
from individual import IndividualStore
from web_chat import make_respond


class FakeBackend:
    backend_name = "fake"

    def __init__(self):
        self.calls = []
        self.base_model = "fake-model"
        self.resolved_base_revision = "fake-revision"
        self.adapter_path = None
        self.adapter_fingerprint = None
        self.last_metrics = {
            "generation_seconds": 0.02, "prompt_tokens": 8,
            "completion_tokens": 3, "device": "cpu", "compute_dtype": "torch.float32",
        }

    def generate(self, messages, max_new_tokens=256):
        self.calls.append(messages)
        return f"answer-{len(self.calls)}"


class WebChatCallbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "store"
        self.individual = IndividualStore(self.root)
        self.individual.initialize("Browser test")
        self.conversations = ConversationStore(self.root)
        self.backend = FakeBackend()
        self.respond = make_respond(
            self.conversations, self.backend, self.individual,
            max_new_tokens=48, history_turns=4,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_callback_creates_and_reuses_persistent_session(self):
        first_answer, session_id = self.respond("hello", [], None)
        second_answer, same_session_id = self.respond("follow up", [], session_id)

        self.assertEqual(first_answer, "answer-1")
        self.assertEqual(second_answer, "answer-2")
        self.assertEqual(session_id, same_session_id)
        turns = self.conversations.turns(session_id)
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["user"], "hello")
        self.assertEqual(turns[1]["user"], "follow up")
        self.assertEqual(self.backend.calls[1][0]["content"], "hello")

    def test_callback_appends_privacy_minimized_route_measurement(self):
        path = self.root / "metrics" / "route_measurements.jsonl"
        respond = make_respond(
            self.conversations, self.backend, self.individual,
            route_measurements_path=path, task_class="unit-test",
        )
        answer, session_id = respond("do not persist this prompt", [], None)
        row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(answer, "answer-1")
        self.assertEqual(row["route"], "reasoning_only_generation")
        self.assertEqual(row["task_class"], "unit-test")
        self.assertEqual(row["metadata"]["generation_seconds"], 0.02)
        self.assertEqual(row["metadata"]["retrieval_seconds"], 0.0)
        self.assertNotIn("do not persist this prompt", json.dumps(row))
        self.assertEqual(row["task_id"], self.conversations.turns(session_id)[0]["turn_id"])

    def test_blank_message_does_not_create_session(self):
        answer, session_id = self.respond("  ", [], None)
        self.assertEqual(answer, "")
        self.assertIsNone(session_id)
        self.assertEqual(self.backend.calls, [])

    def test_paused_individual_rejects_callback(self):
        self.individual.set_lifecycle("paused")
        with self.assertRaisesRegex(RuntimeError, "paused"):
            self.respond("hello", [], None)


    def test_experience_view_exposes_review_and_active_state(self):
        from judgment import JudgmentStore
        from web_chat import experience_view
        record = self.individual.remember(
            context="browser UI memory", claim="test claim", evidence="test evidence",
            outcome="observed", scope="exact scope", failure_condition="scope changes",
            confidence=0.7, source="unit test")
        judgments = JudgmentStore(self.root)
        view = experience_view(self.individual, judgments)
        self.assertEqual(view[0]["runtime_status"], "active")
        self.assertEqual(view[0]["experience_id"], record["experience_id"])
        self.individual.set_experience_active(record["experience_id"], False)
        view = experience_view(self.individual, judgments)
        self.assertEqual(view[0]["runtime_status"], "inactive")

if __name__ == "__main__":
    unittest.main()
