import tempfile
import unittest
from pathlib import Path

from individual import IndividualStore
from judgment import JudgmentStore


class JudgmentStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "g1"
        self.individual = IndividualStore(self.root)
        self.individual.initialize("G1")
        self.experience = self.individual.remember(
            context="A previous test context",
            claim="A candidate claim",
            evidence="A recorded observation",
            outcome="A measured result",
            scope="Only the same test conditions",
            failure_condition="A changed input distribution",
            confidence=0.6,
            source="unit test",
        )
        self.judgments = JudgmentStore(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_review_is_append_only_and_latest_review_is_visible(self):
        before = self.individual.experiences_path.read_text(encoding="utf-8")
        first = self.judgments.review(
            self.experience["experience_id"], "reviewer-a", "needs-more-evidence",
            "The source is incomplete.",
        )
        second = self.judgments.review(
            self.experience["experience_id"], "reviewer-b", "limited",
            "Accept only inside the documented test scope.",
        )
        after = self.individual.experiences_path.read_text(encoding="utf-8")
        self.assertEqual(before, after)
        self.assertNotEqual(first["review_id"], second["review_id"])
        self.assertEqual(self.judgments.latest_review(self.experience["experience_id"])["decision"], "limited")
        self.assertEqual(len(self.judgments.reviews(self.experience["experience_id"])), 2)

    def test_review_requires_existing_experience(self):
        with self.assertRaises(KeyError):
            self.judgments.review("missing-id", "reviewer", "accepted", "reason")

    def test_review_requires_reviewer_and_rationale(self):
        with self.assertRaises(ValueError):
            self.judgments.review(self.experience["experience_id"], " ", "accepted", "reason")
        with self.assertRaises(ValueError):
            self.judgments.review(self.experience["experience_id"], "reviewer", "accepted", " ")

    def test_applicable_requires_accepted_or_limited_review(self):
        with self.assertRaisesRegex(RuntimeError, "accepted or limited"):
            self.judgments.assess_applicability(
                self.experience["experience_id"], "assessor", "Same test conditions",
                "satisfied", "not-triggered", "Scope appears to match.",
            )

    def test_applicability_is_derived_from_scope_and_failure_checks(self):
        experience_id = self.experience["experience_id"]
        self.judgments.review(experience_id, "reviewer", "accepted", "Evidence reviewed.")
        applicable = self.judgments.assess_applicability(
            experience_id, "assessor", "Same test conditions",
            "satisfied", "not-triggered", "The known scope is satisfied and no failure condition is present.",
        )
        uncertain = self.judgments.assess_applicability(
            experience_id, "assessor", "Partially described conditions",
            "unknown", "not-triggered", "The scope cannot yet be confirmed.",
        )
        not_applicable = self.judgments.assess_applicability(
            experience_id, "assessor", "Changed input distribution",
            "satisfied", "triggered", "The recorded failure condition is present.",
        )
        self.assertEqual(applicable["decision"], "applicable")
        self.assertEqual(uncertain["decision"], "uncertain")
        self.assertEqual(not_applicable["decision"], "not-applicable")

    def test_rejected_experience_cannot_be_marked_applicable(self):
        experience_id = self.experience["experience_id"]
        self.judgments.review(experience_id, "reviewer", "rejected", "The record is unreliable.")
        with self.assertRaisesRegex(RuntimeError, "accepted or limited"):
            self.judgments.assess_applicability(
                experience_id, "assessor", "Same test conditions",
                "satisfied", "not-triggered", "Attempted positive use.",
            )
        warning = self.judgments.assess_applicability(
            experience_id, "assessor", "Changed test conditions",
            "violated", "unknown", "Keep this as a non-applicable warning record.",
        )
        self.assertEqual(warning["decision"], "not-applicable")

    def test_history_keeps_review_and_task_assessments_separate(self):
        experience_id = self.experience["experience_id"]
        self.judgments.review(experience_id, "reviewer", "limited", "Narrowly supported.")
        self.judgments.assess_applicability(
            experience_id, "assessor", "Specific task", "unknown", "unknown",
            "Need more context.",
        )
        history = self.judgments.history(experience_id)
        self.assertEqual(history["latest_review"]["decision"], "limited")
        self.assertEqual(history["applicability_history"][0]["decision"], "uncertain")

    def test_candidates_include_review_labels_without_hiding_rejected_records(self):
        experience_id = self.experience["experience_id"]
        self.judgments.review(experience_id, "reviewer", "rejected", "The record is unreliable.")
        candidates = self.judgments.recall_candidates("previous test context")
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["experience_id"], experience_id)
        self.assertEqual(candidates[0]["review_decision"], "rejected")
        self.assertFalse(candidates[0]["prior_assessment_is_current_authorization"])


    def test_authorized_candidates_require_exact_context_and_current_review(self):
        experience_id = self.experience["experience_id"]
        self.judgments.review(experience_id, "reviewer", "limited", "Evidence is narrowly supported.")
        task = "Previous test context: how should this cache dependency be handled?"
        self.judgments.assess_applicability(
            experience_id, "assessor", task, "satisfied", "not-triggered",
            "The current task matches the documented scope.",
        )
        self.assertEqual(
            [row["experience_id"] for row in self.judgments.authorized_candidates(task, task)],
            [experience_id],
        )
        self.assertEqual(self.judgments.authorized_candidates(task, "A different task"), [])

    def test_authorized_candidates_fail_closed_after_review_rejection(self):
        experience_id = self.experience["experience_id"]
        self.judgments.review(experience_id, "reviewer-a", "accepted", "Evidence checked.")
        task = "Previous test context: exact approved task"
        self.judgments.assess_applicability(
            experience_id, "assessor", task, "satisfied", "not-triggered", "Scope matches.",
        )
        self.judgments.review(experience_id, "reviewer-b", "rejected", "New evidence invalidates it.")
        self.assertEqual(self.judgments.authorized_candidates(task, task), [])

    def test_candidate_context_exposes_old_assessment_as_history_only(self):
        experience_id = self.experience["experience_id"]
        self.judgments.review(experience_id, "reviewer", "accepted", "Evidence checked.")
        assessment = self.judgments.assess_applicability(
            experience_id, "assessor", "Old task context", "satisfied", "not-triggered",
            "It applied to this historical task.",
        )
        candidate = self.judgments.recall_candidates("previous test context")[0]
        self.assertEqual(candidate["prior_applicability_assessment"]["assessment_id"], assessment["assessment_id"])
        self.assertFalse(candidate["prior_assessment_is_current_authorization"])

    def test_invalid_assessment_values_are_rejected(self):
        with self.assertRaises(ValueError):
            self.judgments.assess_applicability(
                self.experience["experience_id"], "assessor", "Task", "maybe",
                "unknown", "Invalid scope marker.",
            )


if __name__ == "__main__":
    unittest.main()
