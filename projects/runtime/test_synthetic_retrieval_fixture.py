import json
import tempfile
import unittest
from pathlib import Path

from individual import IndividualStore
from recall_benchmark import evaluate_cases, validate_cases


ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"


class SyntheticRetrievalFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = IndividualStore(self.temp.name)
        self.store.initialize("synthetic-retrieval-fixture")
        corpus = [
            json.loads(line)
            for line in (FIXTURES / "synthetic_experiences.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.store.experiences_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in corpus),
            encoding="utf-8",
        )
        self.cases = validate_cases(
            json.loads((FIXTURES / "synthetic_recall_cases.json").read_text(encoding="utf-8"))
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_all_positive_queries_retrieve_the_manually_labeled_record(self):
        report = evaluate_cases(self.cases, lambda query, k: self.store.recall(query, k), k=3)
        self.assertEqual(report["query_count"], 10)
        self.assertEqual(report["overall"]["positive_query_count"], 8)
        self.assertEqual(report["overall"]["negative_query_count"], 2)
        self.assertEqual(report["overall"]["macro_recall_at_k_positive_queries"], 1.0)
        self.assertEqual(report["overall"]["macro_precision_at_returned_positive_queries"], 1.0)
        self.assertEqual(report["overall"]["negative_query_false_positive_rate"], 0.0)
        self.assertTrue(all(not row["false_positive_ids"] for row in report["cases"]))

    def test_counterexample_queries_preserve_counterexample_records(self):
        en = self.store.recall("cache stale dependency version", 3)
        zh = self.store.recall("依赖 版本 变化 旧缓存", 3)
        self.assertEqual(en[0]["experience_id"], "EN-CACHE-001")
        self.assertEqual(en[0]["kind"], "counterexample")
        self.assertEqual(zh[0]["experience_id"], "ZH-CACHE-001")
        self.assertEqual(zh[0]["kind"], "counterexample")

    def test_negative_queries_do_not_retrieve_unrelated_records(self):
        for query in ("capital Norway geography", "mango sticky rice recipe"):
            self.assertEqual(self.store.recall(query, 3), [])


if __name__ == "__main__":
    unittest.main()
