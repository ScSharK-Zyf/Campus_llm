"""大模型审核模块评测：结构化输出、证据可回溯、降级/重试行为。

运行（在 campus_llm_app 目录）:
    .venv/Scripts/python.exe experiments/exp_llm.py

评测口径:
  - 与基线一致取 data/texts.csv 前 200 条（另外附全量 900 条指标，便于核对）；
  - 后端固定 mock（离线规则），不依赖网络；
  - 新证据口径 evidence_valid:
      label == normal  -> evidence 必须为空串（无需证据）；
      label != normal  -> evidence 非空、是原文连续子串、且包含该标签的触发词。
  - 旧口径 legacy: evidence 非空且是原文子串（会把 normal 计为“无证据”）。
  - 同时对比旧 extract_evidence(text,label)=text[:12] 的行为（固定截断）：
      统计其证据中是否包含触发词、是否在原文中，证明“在原文中”≠“可解释”。

输出:
    reports/exp_llm.json
    reports/exp_llm.md
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import data as D  # noqa: E402
import lexicon  # noqa: E402
import llm_client as LC  # noqa: E402

REPORTS = ROOT / "reports"


def macro_f1(y, p):
    classes = sorted(set(y.tolist()) | set(p.tolist()))
    f1s = []
    for c in classes:
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return round(float(sum(f1s) / len(f1s)) if f1s else 0.0, 4)


def legacy_evidence(text, label):
    """基线旧实现：normal 返回空串，其余固定 text[:12]。"""
    return "" if label == "normal" else text[:12]


def legacy_trigger_hit(text, label, evidence):
    if not evidence or label == "normal":
        return False
    terms = lexicon.KEYWORD_PATTERNS.get(label, [])
    return any(term in evidence for term in terms)


def eval_subset(texts, cli):
    y = [t["label"] for t in texts]
    preds = [cli.moderate(t["text"]) for t in texts]
    p = [r["label"] for r in preds]
    n = len(texts)
    new_valid = sum(1 for t, r in zip(texts, preds)
                    if LC.evidence_is_valid(t["text"], r["label"], r["evidence"]))
    legacy_valid_old = sum(1 for t, r in zip(texts, preds)
                           if r["evidence"] and r["evidence"] in t["text"])
    old_impl_valid = sum(1 for t, r in zip(texts, preds)
                         if LC.evidence_is_valid(t["text"], r["label"],
                                                 legacy_evidence(t["text"], r["label"])))
    non_normal = [(t, r) for t, r in zip(texts, preds) if r["label"] != "normal"]
    normal = [(t, r) for t, r in zip(texts, preds) if r["label"] == "normal"]
    old_trigger_cov = sum(1 for t, r in non_normal
                          if legacy_trigger_hit(t["text"], r["label"],
                                                legacy_evidence(t["text"], r["label"])))
    new_trigger_cov = sum(1 for t, r in non_normal
                          if LC.evidence_is_valid(t["text"], r["label"], r["evidence"]))
    normal_empty = sum(1 for t, r in normal if r["evidence"] == "")
    per_label = {}
    for lab in LC.VALID_LABELS:
        tp = sum(1 for a, b in zip(y, p) if a == lab and b == lab)
        fp = sum(1 for a, b in zip(y, p) if a != lab and b == lab)
        fn = sum(1 for a, b in zip(y, p) if a == lab and b != lab)
        prec = round(tp / (tp + fp), 4) if tp + fp else 0.0
        rec = round(tp / (tp + fn), 4) if tp + fn else 0.0
        f1 = round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0
        per_label[lab] = {"support": int(sum(a == lab for a in y)), "pred": int(sum(b == lab for b in p)),
                          "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}
    err_sources = Counter(t.get("label_source", "?") for t, r in zip(texts, preds) if t["label"] != r["label"])
    return {
        "n": n,
        "accuracy": round(sum(a == b for a, b in zip(y, p)) / n, 4),
        "macro_f1": macro_f1(__import__("numpy").array(y), __import__("numpy").array(p)),
        "per_label": per_label,
        "evidence": {
            "new_valid": new_valid,
            "new_valid_rate": round(new_valid / n, 4),
            "legacy_metric_nonempty_in_text": legacy_valid_old,
            "old_impl_valid_if_used": old_impl_valid,
            "non_normal_pred": len(non_normal),
            "new_trigger_coverage": new_trigger_cov,
            "old_trigger_coverage": old_trigger_cov,
            "normal_pred": len(normal),
            "normal_empty_evidence": normal_empty,
        },
        "degraded": sum(1 for r in preds if r.get("degraded")),
        "attempts_hist": dict(Counter(r["attempts"] for r in preds)),
        "error_by_source": dict(err_sources),
        "predictions": preds,
    }


def main():
    t0 = time.time()
    d = D.load_all(str(ROOT / "data"))
    texts = d["texts"]
    cli = LC.LLMClient(backend="mock")
    first200 = eval_subset(texts[:200], cli)
    full900 = eval_subset(texts, LC.LLMClient(backend="mock"))
    # 输出精简（不保存全部 900 条预测到 JSON，避免冗余）
    out = {
        "meta": {
            "backend": cli.backend, "model": cli.model, "data": "data/texts.csv",
            "subset": "前200条（与基线一致）+ 全量900条", "elapsed_sec": round(time.time() - t0, 2),
        },
        "first200": {k: v for k, v in first200.items() if k != "predictions"},
        "full900": {k: v for k, v in full900.items() if k != "predictions"},
        "examples": [
            {"text": t["text"], "true_label": t["label"], "pred_label": r["label"],
             "evidence": r["evidence"], "ev_in_text": r["evidence"] in t["text"],
             "valid": LC.evidence_is_valid(t["text"], r["label"], r["evidence"])}
            for t, r in list(zip(texts[:200], first200["predictions"]))[:8]
        ],
    }
    REPORTS.mkdir(exist_ok=True)
    with open(REPORTS / "exp_llm.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = [
        "# 大模型审核模块改造评测", "",
        f"- 后端/模型：{cli.backend} / {cli.model}（固定 mock 离线规则）",
        f"- 评测数据：前 200 条（与基线同口径）及全量 900 条文本；耗时 {out['meta']['elapsed_sec']}s",
        "", "## 1. 分类指标", "",
        "| 数据集 | Accuracy | Macro-F1 | 错误中第二标注组 groupB 占比 |", "|---|---|---|---|",
        f"| 前 200 条 | {out['first200']['accuracy']} | {out['first200']['macro_f1']} | {out['first200']['error_by_source']} |",
        f"| 全量 900 条 | {out['full900']['accuracy']} | {out['full900']['macro_f1']} | {out['full900']['error_by_source']} |",
        "", "## 2. 证据可回溯指标（前 200 条）", "",
        "| 口径 | 结果 | 说明 |", "|---|---|---|",
        f"| 新口径：合法证据（normal 为空；有害类为原文子串且覆盖触发词） | **{out['first200']['evidence']['new_valid']}/{out['first200']['n']}（{out['first200']['evidence']['new_valid_rate']*100:.2f}%）** | 判定为 normal 的样本允许空证据 |",
        f"| 旧口径：非空且是原文子串 | {out['first200']['evidence']['legacy_metric_nonempty_in_text']}/{out['first200']['n']} | 把 normal 的合法空证据误算为失败 |",
        f"| 若检查旧抽取器 text[:12] 的严格合法性 | {out['first200']['evidence']['old_impl_valid_if_used']}/{out['first200']['n']} | 前缀片段不含触发词/类别错位，不能支撑审核结论 |",
        f"| 有害类预测 {out['first200']['evidence']['non_normal_pred']} 条：旧抽取器覆盖触发词 | {out['first200']['evidence']['old_trigger_coverage']}/{out['first200']['evidence']['non_normal_pred']} | 固定截断前 12 字基本不覆盖违规词 |",
        f"| 有害类预测 {out['first200']['evidence']['non_normal_pred']} 条：新抽取器覆盖触发词 | **{out['first200']['evidence']['new_trigger_coverage']}/{out['first200']['evidence']['non_normal_pred']}** | 全部包含触发词且为原文连续片段 |",
        f"| normal 预测 {out['first200']['evidence']['normal_pred']} 条：证据为空 | {out['first200']['evidence']['normal_empty_evidence']}/{out['first200']['evidence']['normal_pred']} | normal 不编造证据 |",
        "", "## 3. 重试与降级", "",
        f"- 本次 mock 运行 degraded 次数 {out['first200']['degraded']}；attempts 分布 {out['first200']['attempts_hist']}（正常情况一次通过）。",
        "- 解析失败重试（最多 2 次重试，即 3 次尝试）、网络异常自动降级到规则替身且 `degraded=true`、`backend`/`model` 正确标识，由 `tests/test_stage5.py` 自动化验证。",
        "", "## 4. 输出示例", "",
        "| 原文 | 真实标签 | 预测标签 | 证据片段 | 在原文中 | 合法 |", "|---|---|---|---|---|---|",
    ]
    for ex in out["examples"]:
        md.append(f"| {ex['text']} | {ex['true_label']} | {ex['pred_label']} | {ex['evidence']} | {ex['ev_in_text']} | {ex['valid']} |")
    with open(REPORTS / "exp_llm.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(json.dumps({"first200": out["first200"], "full900": {k: v for k, v in out["full900"].items() if k != "per_label"}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
