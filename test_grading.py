import json
from unittest import TestCase

from scripts.grade_routes import grade, ROOT


class GradingTests(TestCase):
    def test_benchmark(self):
        raw = json.loads((ROOT / "results/qwen.json").read_text(encoding="utf-8"))
        self.assertEqual(grade(raw["cases"]), {
            "total": 32, "valid": 28, "strict": 16, "routed": 17, "changed": [27],
        })

    def test_exact_alias_independent_of_gold_and_saved_flags(self):
        rows = [
            dict(query="a", label="检索", output=" 向量查找\n", correct=True),
            dict(query="b", label="评测", output="向量查找"),
            dict(query="c", label="检索", output="向量查找。"),
            dict(query="d", label="部署", output="部署 ", correct=False),
            dict(query="e", label="微调", output="评测"),
        ]
        self.assertEqual(grade(rows), {
            "total": 5, "valid": 2, "strict": 1, "routed": 2, "changed": [1, 2],
        })
        self.assertEqual(rows[0]["output"], " 向量查找\n")

    def test_reject_bad_data(self):
        row = dict(query="a", label="微调", output="错")
        for rows in ([], [row, row], [dict(row, label="?")], [dict(row, output=None)]):
            with self.assertRaises(ValueError):
                grade(rows)
