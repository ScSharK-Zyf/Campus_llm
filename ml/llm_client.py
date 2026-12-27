"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则替身, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx

本项目改造（对应不一致项 I-03/I-04/I-05）:
  1. 证据抽取: 不再固定截取 text[:12]，而是按标签触发词定位命中分句/片段，
     并严格校验"证据是原文子串且包含该类触发词"；
  2. 结构化输出: moderate() 固定返回 label/confidence/evidence/backend/degraded/attempts；
  3. 解析失败重试: JSON 解析/字段校验失败时最多重试 max_retries 次，仍失败则降级到规则替身并标记 degraded=True；
  4. 离线降级: 在线后端网络/协议异常时自动使用规则替身，并在结果中体现 degraded=True；
  5. mock 后端模型名单独定义为 mock-rule-v1，避免误显示为 Qwen 模型。
"""
import json
import os
import re
import urllib.error
import urllib.request

import lexicon

PROFILES = {
    "mock": ("", "mock-rule-v1"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

VALID_LABELS = ("normal", "ad", "abuse", "privacy")
PUNCT = "，。！？；,.!?;\n"
_TRIGGER_CACHE = {}

# 规则替身判定使用 lexicon 词表（优先 ad -> abuse -> privacy -> normal）。
# 修正记录(I-15): 基线 mock 用单字"配"匹配 abuse，会把隐私模板"钥匙我配了一把"误判为 abuse，
# 导致此类样本既判错又没有合法证据；现改用更精确的词表规则（如"也配/配问"而非裸"配"）。


def _trigger_pattern(label):
    """返回某标签的触发词正则（来自 lexicon 词表），无触发词返回 None。"""
    if label not in _TRIGGER_CACHE:
        terms = lexicon.KEYWORD_PATTERNS.get(label, [])
        _TRIGGER_CACHE[label] = (
            re.compile("|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)))
            if terms else None
        )
    return _TRIGGER_CACHE[label]


def _rule_label(text):
    for label in lexicon.PRIORITY:
        if label == "normal":
            continue
        pat = _trigger_pattern(label)
        if pat is not None and pat.search(text):
            return label
    return "normal"


def _clause_bounds(text, start, end):
    left = start
    while left > 0 and text[left - 1] not in PUNCT:
        left -= 1
    right = end
    while right < len(text) and text[right] not in PUNCT:
        right += 1
    return left, right


def extract_evidence(text, label):
    """从原文中抽取出触发该标签的证据片段。

    规则（修正 I-03）:
      - normal 无证据，返回空串；
      - 有害标签按 lexicon 词表寻找所有命中词，取它们所在分句的连续区间作为片段；
        片段一定是原文的连续子串，且尽量覆盖全部命中词；
      - 若原文中找不到任何该类触发词，返回空串（不编造证据）。
    """
    if label == "normal" or not text:
        return ""
    pat = _trigger_pattern(label)
    if pat is None:
        return ""
    hits = list(pat.finditer(text))
    if not hits:
        return ""
    left, right = None, None
    for m in hits:
        l, r = _clause_bounds(text, m.start(), m.end())
        left = l if left is None else min(left, l)
        right = r if right is None else max(right, r)
    snippet = text[left:right].strip()
    return snippet if snippet and snippet in text else ""


def evidence_is_valid(text, label, evidence):
    """严格校验证据: normal 必须为空; 有害类必须是原文子串且覆盖该类触发词。"""
    if label == "normal":
        return evidence == ""
    if not isinstance(evidence, str) or not evidence.strip():
        return False
    pat = _trigger_pattern(label)
    return (evidence in text) and pat is not None and pat.search(evidence) is not None


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _parse_json_object(raw):
    """从模型输出中解析严格 JSON 对象; 容忍 ```json 代码块包裹。"""
    if not isinstance(raw, str):
        raise ValueError("raw output is not a string")
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    obj = json.loads(s[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object")
    return obj


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        if self.backend not in PROFILES:
            self.backend = "mock"
        default_url, default_model = PROFILES[self.backend]
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.calls = 0
        self._last_chat_degraded = False

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self._last_chat_degraded = False
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("empty content")
            return content
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError,
                json.JSONDecodeError):
            # 线上模型不可用时自动降级到离线规则替身，保证课堂演示不中断；并打降级标记
            self._last_chat_degraded = True
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = _rule_label(text)
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": extract_evidence(text, label)}, ensure_ascii=False)

    def _rule_audit(self, text):
        label = _rule_label(text)
        return {"label": label, "confidence": 0.62,
                "evidence": extract_evidence(text, label)}

    def _normalize(self, obj, text):
        """校验模型 JSON 字段并把 evidence 规范化；不合法时抛 ValueError 触发重试。"""
        label = obj.get("label")
        if label not in VALID_LABELS:
            raise ValueError(f"invalid label: {label!r}")
        try:
            conf = float(obj.get("confidence"))
        except (TypeError, ValueError):
            raise ValueError("invalid confidence")
        if not (0.0 <= conf <= 1.0):
            raise ValueError("confidence out of range")
        raw_ev = obj.get("evidence", "")
        raw_ev = raw_ev.strip() if isinstance(raw_ev, str) else ""
        if label == "normal":
            evidence = ""
        elif evidence_is_valid(text, label, raw_ev):
            evidence = raw_ev
        else:
            # 模型给的证据为空/不在原文/未覆盖触发词 -> 用抽取器补合法证据
            evidence = extract_evidence(text, label)
        return label, round(conf, 4), evidence

    # ---------- 业务方法 ----------
    def moderate(self, text, max_retries=2):
        """审核并输出严格结构化 JSON: label/confidence/evidence/backend/degraded/attempts。

        解析失败重试策略: 最多尝试 1 + max_retries 次; 每次失败后重发并要求只输出合法 JSON;
        若仍失败则降级到规则替身, 标记 degraded=True, 并在 attempts 记录实际尝试次数。
        """
        total_attempts = 1 + max(int(max_retries), 0)
        last_err = None
        for attempt in range(1, total_attempts + 1):
            system = ("你是校园社群内容审核员, 只输出 JSON, "
                      "字段为 label(normal/ad/abuse/privacy), "
                      "confidence(0-1), evidence(原文片段)。")
            if attempt > 1:
                system += " 上一次输出无法解析或字段不合法，本次必须只输出一个合法 JSON 对象。"
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ]
            self._last_chat_degraded = False
            raw = self.chat(messages)
            net_degraded = self._last_chat_degraded
            try:
                obj = _parse_json_object(raw)
                label, conf, evidence = self._normalize(obj, text)
                return {"label": label, "confidence": conf, "evidence": evidence,
                        "backend": self.backend, "degraded": bool(net_degraded),
                        "attempts": attempt}
            except (ValueError, json.JSONDecodeError) as e:
                last_err = str(e)
                continue
        # 全部尝试解析失败 -> 离线规则降级
        fallback = self._rule_audit(text)
        return {"label": fallback["label"], "confidence": fallback["confidence"],
                "evidence": fallback["evidence"], "backend": self.backend,
                "degraded": True, "attempts": total_attempts}

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')
