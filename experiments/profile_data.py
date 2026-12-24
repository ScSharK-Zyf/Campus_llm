"""数据说明书生成脚本：统计 D1–D4 数据规模、分布、噪声与标注一致性。

运行（在 campus_llm_app 目录）:
    .venv/Scripts/python.exe experiments/profile_data.py
输出:
    reports/data_profile.json  机器可读统计（供报告引用）
    reports/data_profile.md    人可读摘要
"""
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import lexicon  # noqa: E402

DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FILES = ["users.csv", "items.csv", "interactions.csv", "texts.csv", "social.csv", "context.csv"]


def read_csv(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


COMPILED = {k: [re.compile(p) for p in v] for k, v in lexicon.KEYWORD_PATTERNS.items()}


def keyword_label(text):
    """按关键词词表给一段文本打“内容线索标签”（独立于人工给定标签）。"""
    for label in lexicon.PRIORITY:
        if label == "normal":
            continue
        if any(p.search(text) for p in COMPILED[label]):
            return label
    return "normal"


def cohen_kappa(pairs):
    """pairs: [(label, clue_label), ...] -> 一致率与 Cohen's kappa。"""
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in lexicon.LABELS)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    return round(po, 4), round(kappa, 4)


def distribution(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return {}
    return {
        "min": int(s[0]), "max": int(s[-1]),
        "mean": round(sum(s) / n, 2),
        "median": s[n // 2],
        "p90": s[int(n * 0.9) - 1 if n else 0],
    }


def connected_components(users, edges):
    parent = {u: u for u in users}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return len({find(u) for u in users})


def main():
    users, items = read_csv("users.csv"), read_csv("items.csv")
    inter, texts = read_csv("interactions.csv"), read_csv("texts.csv")
    social, context = read_csv("social.csv"), read_csv("context.csv")

    out = {"files": {}}
    for name in FILES:
        out["files"][name] = {
            "rows": len(read_csv(name)),
            "cols": list(read_csv(name)[0].keys()) if read_csv(name) else [],
            "sha256": sha256_file(DATA / name)[:16],
        }

    # ---------- D1 交互 ----------
    user_inter = Counter(r["user_id"] for r in inter)
    item_inter = Counter(r["item_id"] for r in inter)
    n_users, n_items = len(users), len(items)
    cold_raw = sum(1 for u in users if user_inter.get(u["user_id"], 0) < 3)
    out["D1"] = {
        "rows": len(inter),
        "distinct_users": len(user_inter),
        "distinct_items": len(item_inter),
        "noise_rows": sum(int(r["is_noise"]) for r in inter),
        "noise_rate": round(sum(int(r["is_noise"]) for r in inter) / len(inter), 4),
        "action_dist": dict(Counter(r["action"] for r in inter)),
        "device_dist": dict(Counter(r["device"] for r in inter)),
        "dwell_sec": distribution([int(r["dwell_sec"]) for r in inter]),
        "interactions_per_user": distribution(list(user_inter.values()) + [0] * (n_users - len(user_inter))),
        "interactions_per_item": distribution(list(item_inter.values()) + [0] * (n_items - len(item_inter))),
        "users_with_lt3_raw": cold_raw,
        "users_with_zero_raw": sum(1 for u in users if user_inter.get(u["user_id"], 0) == 0),
        "duplicate_user_item_pairs": len(inter) - len({(r["user_id"], r["item_id"]) for r in inter}),
        "hour_dist": {str(h): sum(int(r["hour"]) == h for r in inter) for h in range(24) if sum(int(r["hour"]) == h for r in inter)},
    }

    # ---------- D2 文本与标注一致性 ----------
    label_dist = dict(Counter(r["label"] for r in texts))
    source_dist = dict(Counter(r["label_source"] for r in texts))
    pairs_all = [(r["label"], keyword_label(r["text"])) for r in texts]
    pairs_a = [(r["label"], keyword_label(r["text"])) for r in texts if r["label_source"] == "groupA"]
    pairs_b = [(r["label"], keyword_label(r["text"])) for r in texts if r["label_source"] == "groupB"]
    acc_all, kappa_all = cohen_kappa(pairs_all)
    acc_a, kappa_a = cohen_kappa(pairs_a)
    acc_b, kappa_b = cohen_kappa(pairs_b)
    conflicts_b = [
        {"text_id": r["text_id"], "given_label": r["label"], "clue_label": keyword_label(r["text"]),
         "text": r["text"]}
        for r in texts if r["label_source"] == "groupB"
    ]
    out["D2"] = {
        "rows": len(texts),
        "label_dist": label_dist,
        "source_dist": source_dist,
        "label_source_cross": {f"{r['label']}/{r['label_source']}": 0 for r in texts},
        "agreement_all": {"accuracy_vs_keyword": acc_all, "cohen_kappa": kappa_all},
        "agreement_groupA": {"n": len(pairs_a), "accuracy_vs_keyword": acc_a, "cohen_kappa": kappa_a},
        "agreement_groupB": {"n": len(pairs_b), "accuracy_vs_keyword": acc_b, "cohen_kappa": kappa_b},
        "groupB_conflicts": len(conflicts_b),
        "groupB_examples": conflicts_b[:6],
        "char_len": distribution([len(r["text"]) for r in texts]),
    }
    # 交叉计数
    cross = Counter(f"{r['label']}/{r['label_source']}" for r in texts)
    out["D2"]["label_source_cross"] = dict(sorted(cross.items()))

    # ---------- D3 社交关系 ----------
    deg = Counter()
    edges = []
    for e in social:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
        edges.append((e["src"], e["dst"]))
    weights = [float(e["weight"]) for e in social]
    out["D3"] = {
        "edges": len(social),
        "users_with_edges": len(deg),
        "components": connected_components([u["user_id"] for u in users], edges),
        "degree": distribution(list(deg.values()) + [0] * (n_users - len(deg))),
        "weight": {"min": min(weights), "max": max(weights), "mean": round(sum(weights) / len(weights), 4)},
        "isolated_users": n_users - len(deg),
        "duplicate_edges": len(edges) - len({tuple(sorted(e)) for e in edges}),
    }

    # ---------- D4 情境特征（修正后校验） ----------
    mis_weekend = mis_evening = 0
    true_weekend = true_evening = 0
    for r, c in zip(inter, context):
        assert (r["user_id"], r["item_id"]) == (c["user_id"], c["item_id"])
        wd = datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S").weekday()
        exp_weekend = int(wd >= 5)
        exp_evening = int(int(r["hour"]) >= 18)
        true_weekend += exp_weekend
        true_evening += exp_evening
        mis_weekend += int(int(c["is_weekend"]) != exp_weekend)
        mis_evening += int(int(c["is_evening"]) != exp_evening)
    out["D4"] = {
        "columns": list(context[0].keys()),
        "rows": len(context),
        "aligned_with_D1": len(context) == len(inter),
        "is_evening_positive": true_evening,
        "is_weekend_positive": true_weekend,
        "mismatch_evening": mis_evening,
        "mismatch_weekend": mis_weekend,
        "note": "修正前 is_weekend 实际取 hour>=18（1333 条=25.2%，与晚间完全重合）；修正后 is_evening 为晚间、is_weekend 为真实日历周末。",
    }

    # ---------- 用户/内容属性 ----------
    out["users"] = {
        "rows": n_users, "dept": dict(Counter(u["dept"] for u in users)),
        "device": dict(Counter(u["device"] for u in users)),
        "group_id": dict(Counter(u["group_id"] for u in users)),
        "age": distribution([int(u["age"]) for u in users]),
    }
    out["items"] = {
        "rows": n_items, "category": dict(Counter(i["category"] for i in items)),
    }

    REPORTS.mkdir(exist_ok=True)
    with open(REPORTS / "data_profile.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = [
        "# 数据概览（由 experiments/profile_data.py 自动生成）", "",
        "## 文件规模与校验（sha256 前 16 位）", "",
        "| 文件 | 行数 | 字段数 | sha256(前16) |", "|---|---|---|---|",
    ]
    for name, meta in out["files"].items():
        md.append(f"| {name} | {meta['rows']} | {len(meta['cols'])} | {meta['sha256']} |")
    d1, d2, d3, d4 = out["D1"], out["D2"], out["D3"], out["D4"]
    md += ["", "## D1 交互数据", "",
           f"- 记录 {d1['rows']} 条，覆盖用户 {d1['distinct_users']}/{n_users}，内容 {d1['distinct_items']}/{n_items}；重复(user,item)对 {d1['duplicate_user_item_pairs']} 条。",
           f"- 误点噪声 is_noise=1：{d1['noise_rows']} 条（{d1['noise_rate']*100:.2f}%）。",
           f"- 行为分布：{d1['action_dist']}；设备分布：{d1['device_dist']}。",
           f"- 停留时长（秒）：{d1['dwell_sec']}。",
           f"- 每用户交互数：{d1['interactions_per_user']}；<3 条用户（原始）{d1['users_with_lt3_raw']} 人，0 条用户 {d1['users_with_zero_raw']} 人。",
           f"- 每内容交互数：{d1['interactions_per_item']}。",
           "", "## D2 文本语料与标注一致性", "",
           f"- 记录 {len(texts)} 条；标签分布 {d2['label_dist']}。",
           f"- 标注来源：{d2['source_dist']}；交叉分布 {d2['label_source_cross']}。",
           f"- 全量 vs 关键词线索一致率 {d2['agreement_all']['accuracy_vs_keyword']}，kappa {d2['agreement_all']['cohen_kappa']}。",
           f"- groupA（n={d2['agreement_groupA']['n']}）：一致率 {d2['agreement_groupA']['accuracy_vs_keyword']}，kappa {d2['agreement_groupA']['cohen_kappa']}。",
           f"- groupB（n={d2['agreement_groupB']['n']}）：一致率 {d2['agreement_groupB']['accuracy_vs_keyword']}，kappa {d2['agreement_groupB']['cohen_kappa']}。",
           f"- groupB 与内容线索冲突 {d2['groupB_conflicts']} 条，示例：",
           ]
    for ex in d2["groupB_examples"]:
        md.append(f"  - {ex['text_id']}：给定 {ex['given_label']} / 线索 {ex['clue_label']}：「{ex['text']}」")
    md += ["", "## D3 社交关系", "",
           f"- 边数 {d3['edges']}；有社交关系用户 {d3['users_with_edges']} 人，孤立用户 {d3['isolated_users']} 人，连通分量 {d3['components']} 个。",
           f"- 度分布：{d3['degree']}；权重：{d3['weight']}。",
           "", "## D4 情境特征", "",
           f"- 字段：{d4['columns']}；行数 {d4['rows']}；与 D1 对齐：{d4['aligned_with_D1']}。",
           f"- 晚间（hour>=18）{d4['is_evening_positive']} 条，真实周末 {d4['is_weekend_positive']} 条；is_evening 不一致 {d4['mismatch_evening']}，is_weekend 不一致 {d4['mismatch_weekend']}。",
           f"- 说明：{d4['note']}",
           ]
    with open(REPORTS / "data_profile.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(json.dumps({"D1": {k: out["D1"][k] for k in ("rows", "noise_rate", "users_with_lt3_raw")},
                      "D2": {k: out["D2"][k] for k in ("label_dist", "source_dist", "agreement_all", "agreement_groupA", "agreement_groupB", "groupB_conflicts")},
                      "D3": {k: out["D3"][k] for k in ("edges", "users_with_edges", "components")},
                      "D4": {k: out["D4"][k] for k in ("is_evening_positive", "is_weekend_positive", "mismatch_evening", "mismatch_weekend")}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
