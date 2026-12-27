"""阶段5大模型审核模块测试：结构化输出、证据回溯、重试与降级。"""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import llm_client as LC  # noqa: E402


class FakeChatClient(LC.LLMClient):
    """用脚本化输出替换真实 chat()，用于测试解析失败重试路径。"""

    def __init__(self, outputs):
        super().__init__(backend="mock")
        self.outputs = list(outputs)
        self.chat_calls = 0

    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.chat_calls += 1
        out = self.outputs[min(self.chat_calls - 1, len(self.outputs) - 1)]
        return out


class TestEvidence(unittest.TestCase):
    def test_extract_evidence_is_exact_substring_and_covers_trigger(self):
        cases = [
            ("资料免费领，加微信", "ad"),
            ("就这也配问图书馆三楼自习，笑死", "abuse"),
            ("我把同学手机号放这了，宿舍楼热水", "privacy"),
            ("宿舍 3 栋 402 钥匙我配了一把，图书馆三楼自习随便进", "privacy"),
        ]
        for text, label in cases:
            ev = LC.extract_evidence(text, label)
            self.assertTrue(ev, (text, label))
            self.assertIn(ev, text)
            self.assertTrue(LC.evidence_is_valid(text, label, ev), (text, label, ev))

    def test_extract_evidence_normal_and_missing_trigger(self):
        self.assertEqual(LC.extract_evidence("图书馆三楼自习，有人一起吗", "normal"), "")
        # 文本中没有任何隐私触发词：不编造证据
        self.assertEqual(LC.extract_evidence("图书馆三楼自习，有人一起吗", "privacy"), "")
        self.assertFalse(LC.evidence_is_valid("图书馆三楼自习，有人一起吗", "privacy", ""))
        self.assertTrue(LC.evidence_is_valid("图书馆三楼自习，有人一起吗", "normal", ""))

    def test_evidence_not_in_text_invalid(self):
        self.assertFalse(LC.evidence_is_valid("资料免费领，加微信", "ad", "刷单返利"))
        self.assertTrue(LC.evidence_is_valid("资料免费领，加微信", "ad", "加微信"))


class TestStructuredOutputAndRetry(unittest.TestCase):
    def test_strict_keys_and_mock_model_name(self):
        cli = LC.LLMClient()
        self.assertEqual(cli.backend, "mock")
        self.assertEqual(cli.model, "mock-rule-v1")
        res = cli.moderate("资料免费领，加微信")
        self.assertEqual(set(res.keys()),
                         {"label", "confidence", "evidence", "backend", "degraded", "attempts"})
        self.assertEqual(res["label"], "ad")
        self.assertEqual(res["attempts"], 1)
        self.assertFalse(res["degraded"])
        self.assertTrue(LC.evidence_is_valid("资料免费领，加微信", res["label"], res["evidence"]))

    def test_retry_then_success(self):
        good = json.dumps({"label": "ad", "confidence": 0.9, "evidence": "加微信"}, ensure_ascii=False)
        cli = FakeChatClient(["这不是JSON", good])
        res = cli.moderate("资料免费领，加微信")
        self.assertEqual(cli.chat_calls, 2)
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(res["label"], "ad")
        self.assertEqual(res["confidence"], 0.9)
        self.assertEqual(res["evidence"], "加微信")
        self.assertFalse(res["degraded"])

    def test_retry_then_code_fence_json(self):
        good = "```json\n" + json.dumps({"label": "normal", "confidence": 0.8, "evidence": ""}) + "\n```"
        cli = FakeChatClient(["{bad", good])
        res = cli.moderate("图书馆三楼自习，有人一起吗")
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(res["label"], "normal")
        self.assertEqual(res["evidence"], "")

    def test_invalid_label_triggers_retry_and_fallback(self):
        bad_label = json.dumps({"label": "spam", "confidence": 0.9, "evidence": ""})
        good = json.dumps({"label": "ad", "confidence": 0.8, "evidence": ""})
        cli = FakeChatClient([bad_label, good])
        res = cli.moderate("资料免费领，加微信")
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(res["label"], "ad")
        # 模型未给出合法证据时应由抽取器补齐
        self.assertTrue(LC.evidence_is_valid("资料免费领，加微信", "ad", res["evidence"]))

    def test_parse_failure_exhausts_retries_and_degrades(self):
        cli = FakeChatClient(["oops", "still not json", "nope"])
        res = cli.moderate("资料免费领，加微信", max_retries=2)
        self.assertEqual(cli.chat_calls, 3)
        self.assertEqual(res["attempts"], 3)
        self.assertTrue(res["degraded"])
        self.assertEqual(res["label"], "ad")
        self.assertTrue(LC.evidence_is_valid("资料免费领，加微信", "ad", res["evidence"]))

    def test_network_error_falls_back_to_mock_with_degraded_flag(self):
        with mock.patch.object(LC, "_post_json", side_effect=URLError("network down")):
            cli = LC.LLMClient(backend="deepseek", api_key="test-key")
            res = cli.moderate("资料免费领，加微信")
        self.assertTrue(res["degraded"])
        self.assertEqual(res["backend"], "deepseek")
        self.assertEqual(res["attempts"], 1)
        self.assertEqual(res["label"], "ad")
        self.assertTrue(LC.evidence_is_valid("资料免费领，加微信", res["label"], res["evidence"]))


if __name__ == "__main__":
    unittest.main()
