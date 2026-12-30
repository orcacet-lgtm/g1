import json
import tempfile
import unittest
from pathlib import Path

from individual import IndividualStore


class IndividualStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = IndividualStore(Path(self.temp.name) / "g1")
        self.store.initialize("G1")

    def tearDown(self):
        self.temp.cleanup()

    def test_identity_is_persistent(self):
        first = self.store.identity()
        second = IndividualStore(self.store.root).identity()
        self.assertEqual(first["individual_id"], second["individual_id"])

    def test_experience_is_append_only_and_retrievable(self):
        record = self.store.remember(
            context="conflicting evidence in a test",
            claim="Do not overwrite a stable conclusion from one example",
            evidence="A counterexample may be local",
            outcome="Record a candidate exception",
            scope="the tested context",
            failure_condition="repeated independent contradictions",
            confidence=0.65,
            source="unit test",
        )
        self.assertEqual(len(self.store.experiences()), 1)
        results = self.store.recall("conflicting evidence")
        self.assertEqual(results[0]["experience_id"], record["experience_id"])
        raw = self.store.experiences_path.read_text(encoding="utf-8")
        self.assertEqual(len(raw.splitlines()), 1)
        self.assertEqual(record["kind"], "unclassified")

    def test_chinese_recall_uses_han_bigrams(self):
        record = self.store.remember(
            context="中文经验检索的测试记录",
            claim="经验检索应支持中文短语",
            evidence="采用相邻汉字二元组，不依赖额外分词库",
            outcome="中文查询可以命中相关记录",
            scope="仅作为词面检索提示",
            failure_condition="不同表达的同义语义仍可能漏检",
            confidence=0.5,
            source="unit test",
        )
        results = self.store.recall("经验检索")
        self.assertTrue(results)
        self.assertEqual(results[0]["experience_id"], record["experience_id"])

    def test_experience_kinds_can_be_recalled_separately(self):
        success = self.store.remember(
            context="cache hit in a repeated task",
            claim="A verified cache result can save compute",
            evidence="The same input and version produced the same output",
            outcome="The task completed with lower latency",
            scope="Only for identical inputs and versioned dependencies",
            failure_condition="Input or dependency version changes",
            confidence=0.8,
            source="unit test",
            experience_kind="success",
        )
        counterexample = self.store.remember(
            context="stale cache hit in a changed task",
            claim="A cache hit may be invalid after a dependency update",
            evidence="The dependency version changed",
            outcome="The cached answer was wrong",
            scope="Tasks whose dependencies can change",
            failure_condition="None recorded",
            confidence=0.9,
            source="unit test",
            experience_kind="counterexample",
        )
        all_results = self.store.recall("cache dependency")
        counterexamples = self.store.recall("cache dependency", experience_kind="counterexample")
        successes = self.store.recall("cache dependency", experience_kind="success")
        self.assertEqual({row["experience_id"] for row in all_results},
                         {success["experience_id"], counterexample["experience_id"]})
        self.assertEqual([row["experience_id"] for row in counterexamples],
                         [counterexample["experience_id"]])
        self.assertEqual([row["experience_id"] for row in successes],
                         [success["experience_id"]])

    def test_recall_requires_two_distinct_terms_by_default(self):
        self.store.remember(
            context="alpha topic",
            claim="beta subject",
            evidence="alpha and beta were observed together",
            outcome="The paired observation was recorded",
            scope="Only this synthetic test",
            failure_condition="Either term is absent",
            confidence=0.5,
            source="unit test",
        )
        self.store.remember(
            context="alpha only",
            claim="unrelated subject",
            evidence="single matching term",
            outcome="No second query term is present",
            scope="Only this synthetic test",
            failure_condition="A second term becomes relevant",
            confidence=0.5,
            source="unit test",
        )
        self.assertEqual(len(self.store.recall("alpha beta")), 1)
        self.assertEqual(len(self.store.recall("alpha beta", min_overlap=1)), 2)
        self.assertEqual(len(self.store.recall("alpha")), 2)

    def test_empty_lexical_query_returns_no_results(self):
        self.assertEqual(self.store.recall("!?。 ，"), [])

    def test_invalid_experience_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.remember("c", "claim", "evidence", "outcome", "scope",
                                "failure", 0.5, "test", experience_kind="made-up")
        with self.assertRaises(ValueError):
            self.store.recall("query", experience_kind="made-up")

    def test_pause_blocks_new_experiences_until_resume(self):
        self.store.set_lifecycle("paused")
        with self.assertRaises(RuntimeError):
            self.store.remember("c", "claim", "evidence", "outcome", "scope",
                                "failure", 0.5, "test")
        self.store.set_lifecycle("running")
        self.store.remember("c", "claim", "evidence", "outcome", "scope",
                            "failure", 0.5, "test")
        self.assertEqual(len(self.store.experiences()), 1)

    def test_lifecycle_version_increments_on_every_transition(self):
        initial = self.store.state()["state_version"]
        paused = self.store.set_lifecycle("paused")
        resumed = self.store.set_lifecycle("running")
        self.assertEqual(paused["state_version"], initial + 1)
        self.assertEqual(resumed["state_version"], initial + 2)

    def test_commit_guard_refuses_to_commit_while_paused(self):
        self.store.set_lifecycle("paused")
        with self.assertRaisesRegex(RuntimeError, "paused"):
            with self.store.commit_guard():
                self.fail("Commit guard must not yield for a paused individual.")

    def test_invalid_confidence_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.remember("c", "claim", "evidence", "outcome", "scope",
                                "failure", 1.5, "test")

    def test_event_log_is_valid_jsonl(self):
        lines = self.store.events_path.read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        self.assertEqual(events[0]["type"], "initialized")


    def test_deactivation_hides_experience_from_recall_without_erasing_record(self):
        record = self.store.remember(
            context="persistent cache experience", claim="cache reuse is safe",
            evidence="same version was tested", outcome="success",
            scope="same inputs and dependencies", failure_condition="version changes",
            confidence=0.8, source="unit test")
        result = self.store.set_experience_active(record["experience_id"], False)
        self.assertTrue(result["changed"])
        self.assertEqual(self.store.experiences(), [])
        self.assertEqual(self.store.recall("persistent cache"), [])
        self.assertEqual(len(self.store.experiences(include_inactive=True)), 1)
        self.assertEqual(len(self.store.experiences_path.read_text(encoding="utf-8").splitlines()), 1)

    def test_deactivated_experience_can_be_reactivated(self):
        record = self.store.remember(
            context="recoverable memory entry", claim="reactivation test",
            evidence="unit test", outcome="recorded", scope="test",
            failure_condition="none", confidence=0.5, source="unit test")
        self.store.set_experience_active(record["experience_id"], False)
        result = self.store.set_experience_active(record["experience_id"], True)
        self.assertTrue(result["changed"])
        self.assertEqual(len(self.store.experiences()), 1)
        events = [json.loads(line) for line in self.store.experience_status_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([event["status"] for event in events], ["inactive", "active"])

    def test_deactivation_rejects_unknown_experience(self):
        with self.assertRaises(KeyError):
            self.store.set_experience_active("missing-id", False)
if __name__ == "__main__":
    unittest.main()
