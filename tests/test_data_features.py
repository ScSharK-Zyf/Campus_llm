"""数据与特征工程回归测试（使用标准库 unittest，无需额外依赖）。

运行：
    .venv/Scripts/python.exe -m unittest discover -s tests -v
"""
import csv
import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import lexicon  # noqa: E402


def _read(name):
    with open(ROOT / "data" / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestContextSemantics(unittest.TestCase):
    """D4 context 字段语义：is_evening=hour>=18，is_weekend=真实日历周末。"""

    def test_context_alignment_and_semantics(self):
        inter = _read("interactions.csv")
        ctx = _read("context.csv")
        self.assertEqual(len(inter), len(ctx))
        self.assertEqual(list(ctx[0].keys()),
                         ["user_id", "item_id", "hour", "device", "is_evening", "is_weekend"])
        for r, c in zip(inter, ctx):
            self.assertEqual((r["user_id"], r["item_id"]), (c["user_id"], c["item_id"]))
            hour = int(r["hour"])
            wd = datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S").weekday()
            self.assertEqual(int(c["is_evening"]), int(hour >= 18))
            self.assertEqual(int(c["is_weekend"]), int(wd >= 5))


class TestTextFeatures(unittest.TestCase):
    def test_bigram_features(self):
        texts = [
            {"text": "ab", "label": "x"},
            {"text": "aba", "label": "y"},
        ]
        X, y, vocab, labels = D.build_text_matrix(texts, use_bigram=True)
        self.assertEqual(labels, ["x", "y"])
        # 1-gram: a,b；2-gram: ab,ba
        self.assertEqual(set(vocab), {"a", "b", "ab", "ba"})
        # 第 1 行: a=1,b=1,ab=1,ba=0
        self.assertEqual(X[0, vocab["a"]], 1.0)
        self.assertEqual(X[0, vocab["b"]], 1.0)
        self.assertEqual(X[0, vocab["ab"]], 1.0)
        self.assertEqual(X[0, vocab["ba"]], 0.0)
        # 第 2 行: a=2,b=1,ab=1,ba=1（bigram 是二元特征不累计）
        self.assertEqual(X[1, vocab["a"]], 2.0)
        self.assertEqual(X[1, vocab["ab"]], 1.0)
        self.assertEqual(X[1, vocab["ba"]], 1.0)

    def test_unigram_only_matches_legacy(self):
        texts = [{"text": "aba", "label": "x"}]
        X, _, vocab, _ = D.build_text_matrix(texts, use_bigram=False)
        self.assertEqual(set(vocab), {"a", "b"})
        self.assertEqual(X[0, vocab["a"]], 2.0)
        self.assertEqual(X[0, vocab["b"]], 1.0)

    def test_dimensions_consistent_with_dataset(self):
        texts = _read("texts.csv")
        X, y, vocab, labels = D.build_text_matrix(texts)
        self.assertEqual(X.shape[0], len(texts))
        self.assertEqual(X.shape[1], len(vocab))
        self.assertEqual(set(labels), {"normal", "ad", "abuse", "privacy"})
        self.assertEqual(len(y), len(texts))


class TestLexicon(unittest.TestCase):
    def test_priority_rules(self):
        self.assertEqual(lexicon.KEYWORD_PATTERNS["normal"], [])
        self.assertIn("微信", lexicon.KEYWORD_PATTERNS["ad"])
        self.assertIn("身份证", lexicon.KEYWORD_PATTERNS["privacy"])
        self.assertEqual(lexicon.PRIORITY[-1], "normal")


if __name__ == "__main__":
    unittest.main()
