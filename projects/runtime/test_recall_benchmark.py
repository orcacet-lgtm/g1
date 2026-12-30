import unittest

from recall_benchmark import evaluate_cases, validate_cases


class RecallBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.cases = [
            {
                "case_id": "en-cache",
                "query": "cache dependency version",
                "language": "en",
                "expected_experience_ids": ["e1", "e2"],
            },
            {
                "case_id": "zh-memory",
                "query": "经验检索 中文",
                "language": "zh",
                "expected_experience_ids": ["z1"],
            },
            {
                "case_id": "negative",
                "query": "unrelated query",
                "language": "en",
                "expected_experience_ids": [],
            },
        ]

    def test_metrics_report_precision_recall_mrr_and_false_positives(self):
        results = {
            "cache dependency version": [
                {"experience_id": "e1"}, {"experience_id": "wrong"}, {"experience_id": "e2"}
            ],
            "经验检索 中文": [{"experience_id": "z1"}],
            "unrelated query": [{"experience_id": "noise"}],
        }
        report = evaluate_cases(self.cases, lambda query, k: results[query][:k], k=3)
        en = report["by_language"]["en"]
        zh = report["by_language"]["zh"]
        self.assertEqual(report["query_count"], 3)
        self.assertAlmostEqual(en["macro_precision_at_k_positive_queries"], 2/3)
        self.assertAlmostEqual(en["macro_precision_at_returned_positive_queries"], 2/3)
        self.assertAlmostEqual(en["macro_recall_at_k_positive_queries"], 1.0)
        self.assertAlmostEqual(zh["macro_recall_at_k_positive_queries"], 1.0)
        self.assertEqual(en["negative_query_false_positive_rate"], 1.0)
        self.assertIsNone(report["cases"][2]["precision_at_k"])
        self.assertIsNone(report["cases"][2]["recall_at_k"])
        self.assertEqual(report["cases"][0]["false_positive_ids"], ["wrong"])
        self.assertEqual(report["cases"][2]["false_positive_ids"], ["noise"])

    def test_empty_retrieval_has_zero_precision_and_mrr(self):
        report = evaluate_cases(self.cases[:1], lambda query, k: [], k=5)
        self.assertEqual(report["overall"]["macro_precision_at_k_positive_queries"], 0)
        self.assertEqual(report["overall"]["macro_precision_at_returned_positive_queries"], 0)
        self.assertEqual(report["overall"]["mrr_positive_queries"], 0)

    def test_negative_query_is_scored_separately_from_positive_recall(self):
        report = evaluate_cases([self.cases[2]], lambda query, k: [], k=5)
        self.assertIsNone(report["overall"]["macro_recall_at_k_positive_queries"])
        self.assertEqual(report["overall"]["negative_query_false_positive_rate"], 0.0)

    def test_invalid_k_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_cases(self.cases, lambda query, k: [], k=0)

    def test_duplicate_case_ids_are_rejected(self):
        rows = [self.cases[0], {**self.cases[1], "case_id": self.cases[0]["case_id"]}]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_cases(rows)

    def test_invalid_language_and_duplicate_expected_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_cases([{**self.cases[0], "language": "fr"}])
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_cases([{**self.cases[0], "expected_experience_ids": ["e1", "e1"]}])


if __name__ == "__main__":
    unittest.main()
