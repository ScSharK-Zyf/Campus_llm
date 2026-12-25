"""K-Means 网格搜索：候选 k × 多随机初始化重启，输出搜索日志、收敛曲线数据与簇画像。

运行（在 campus_llm_app 目录）:
    .venv/Scripts/python.exe experiments/exp_cluster.py

设计:
  - 特征与基线一致: 每用户 0/1 交互向量做 L2 归一化 (320 × 60)；
  - 网格: k ∈ {2,3,4,5,6,7,8,9,10}，每个 k 用 5 个初始化种子 {42,43,44,45,46} 各跑一次；
  - 选择最优重启 = inertia 最小；记录每次迭代 inertia 收敛序列与迭代次数；
  - 同时统计不同初始化之间 inertia 的均值/标准差(稳定性)与轮廓系数(以最优重启标签计算)；
  - 对 k=2..6 输出簇画像(规模/院系分布/类别偏好)，用于解释“为什么最终不一定选轮廓系数最高的 k”。

输出:
    reports/exp_cluster_search.json
    reports/exp_cluster_search.md
    reports/curves/cluster_convergence.json
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import cluster as CL  # noqa: E402
import data as D  # noqa: E402

REPORTS = ROOT / "reports"
CURVES = REPORTS / "curves"
KS = [2, 3, 4, 5, 6, 7, 8, 9, 10]
SEEDS = (42, 43, 44, 45, 46)
ITERS = 100


def main():
    t0 = time.time()
    d = D.load_all(str(ROOT / "data"))
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)

    cats = [it["category"] for it in items]
    cat_names = sorted(set(cats))
    rows, curves, profiles = [], {}, {}
    for k in KS:
        detail = CL.kmeans_detail(X, k, seeds=SEEDS, iters=ITERS)
        best = detail["best"]
        labels = best["labels"]
        sil = round(float(CL.silhouette(X, labels)), 4)
        restarts = []
        for r in detail["restarts"]:
            restarts.append({"seed": r["seed"], "inertia": r["inertia"],
                             "n_iter": r["n_iter"]})
        inertias = [r["inertia"] for r in detail["restarts"]]
        rows.append({
            "k": k,
            "best_seed": detail["best_seed"],
            "best_inertia": round(float(best["inertia"]), 4),
            "mean_inertia": round(float(np.mean(inertias)), 4),
            "std_inertia": round(float(np.std(inertias)), 4),
            "silhouette": sil,
            "best_n_iter": best["n_iter"],
            "restarts": restarts,
        })
        curves[str(k)] = {
            "best_seed": detail["best_seed"],
            "history_best": best["iterations"],
            "history_all": [{"seed": r["seed"], "n_iter": r["n_iter"], "history": r["iterations"]}
                            for r in detail["restarts"]],
        }
        if k <= 6:
            # 簇画像：规模、平均交互数、院系 top2、类别偏好占比
            prof = []
            for c in range(k):
                idx = np.where(labels == c)[0]
                sub = R[idx]
                item_counts = sub.sum(axis=0)
                cnt = Counter()
                for j, it_count in enumerate(item_counts):
                    if it_count > 0:
                        cnt[cats[j]] += int(it_count)
                total = max(sum(cnt.values()), 1)
                cat_share = {name: round(cnt.get(name, 0) / total, 3) for name in cat_names}
                depts = Counter(users[i]["dept"] for i in idx)
                prof.append({
                    "cluster": c,
                    "size": int(len(idx)),
                    "avg_user_interactions": round(float(R[idx].sum(axis=1).mean()), 2) if len(idx) else 0.0,
                    "dept_top": depts.most_common(2),
                    "dept_dist": dict(depts),
                    "category_share": cat_share,
                })
            profiles[str(k)] = prof

    out = {
        "meta": {
            "feature": "R 行向 L2 归一化（320×60 二值交互矩阵）",
            "ks": KS, "init_seeds": list(SEEDS), "iters": ITERS,
            "n_restarts_per_k": len(SEEDS),
            "selection_metric": "silhouette（轮廓系数）与 inertia（簇内平方和）",
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "search_log": rows,
        "profiles": profiles,
    }
    REPORTS.mkdir(exist_ok=True)
    CURVES.mkdir(exist_ok=True)
    with open(REPORTS / "exp_cluster_search.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(CURVES / "cluster_convergence.json", "w", encoding="utf-8") as f:
        json.dump(curves, f, ensure_ascii=False, indent=1)

    md = [
        "# 超参数搜索日志：K-Means 用户分群", "",
        f"- 特征：{out['meta']['feature']}",
        f"- 网格：k ∈ {KS}；每个 k 用初始化种子 {list(SEEDS)} 各跑一次（共 {len(KS) * len(SEEDS)} 次拟合），最大迭代 {ITERS}",
        "- 最优重启：inertia 最小者；轮廓系数用最优重启的簇标签计算", "",
        "## 1. 完整搜索日志", "",
        "| k | 最优种子 | 最优 inertia | 5 次重启 inertia 均值±标准差 | 轮廓系数 | 最优迭代轮数 | 各重启 inertia |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        rest = ", ".join(f"{x['seed']}:{x['inertia']}" for x in r["restarts"])
        md.append(f"| {r['k']} | {r['best_seed']} | {r['best_inertia']} | {r['mean_inertia']}±{r['std_inertia']} | {r['silhouette']} | {r['best_n_iter']} | {rest} |")
    best_sil = max(rows, key=lambda r: r["silhouette"])
    elbow = None
    md += ["", f"- 轮廓系数最高：k={best_sil['k']}（{best_sil['silhouette']}）",
           "", "## 2. 簇画像（k=2..6）", ""]
    for k in range(2, 7):
        md.append(f"### k={k}")
        for p in profiles[str(k)]:
            topcat = sorted(p["category_share"].items(), key=lambda kv: -kv[1])[:2]
            md.append(f"- 簇{p['cluster']}：人数 {p['size']}，人均交互 {p['avg_user_interactions']}，"
                      f"院系top2 {p['dept_top']}，类别偏好top2 {topcat}")
        md.append("")
    with open(REPORTS / "exp_cluster_search.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(json.dumps({
        "best_sil": best_sil,
        "summary": [{k: r[k] for k in ("k", "silhouette", "best_inertia", "mean_inertia", "std_inertia", "best_n_iter")} for r in rows],
        "elapsed_sec": out["meta"]["elapsed_sec"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
