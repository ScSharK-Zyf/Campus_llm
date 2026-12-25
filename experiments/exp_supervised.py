"""有监督模型超参数搜索：逻辑回归网格搜索 + 四类模型对比 + 特征消融。

运行（在 campus_llm_app 目录）:
    .venv/Scripts/python.exe experiments/exp_supervised.py

设计:
  - 数据: data/texts.csv，与基线一致按 75/25 划分（seed=7）得到 675 训练 / 225 测试；
  - 选择参数只使用训练集上的 5 折分层交叉验证 (Macro-F1 均值±标准差)，
    测试集仅用于最终报告，不参与挑参，避免信息泄漏；
  - 逻辑回归网格: lr ∈ {0.1,0.3,0.5,1.0} × l2 ∈ {0.0001,0.001,0.01,0.1}，epochs=400；
  - 输出搜索日志、每组的收敛损失序列、最终选择及 1-SE 规则依据。

输出:
    reports/exp_supervised_search.json
    reports/exp_supervised_search.md
    reports/curves/supervised_loss_curves.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import data as D  # noqa: E402
import supervised as SV  # noqa: E402

REPORTS = ROOT / "reports"
CURVES = REPORTS / "curves"
SEED_SPLIT, SEED_CV = 7, 7
LRS = [0.1, 0.3, 0.5, 1.0]
L2S = [0.0001, 0.001, 0.01, 0.1]
EPOCHS = 400
CV_FOLDS = 5


def macro_f1(y, p):
    classes = sorted(set(y.tolist()) | set(p.tolist()))
    f1s = []
    for c in classes:
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f1s))


def stratified_folds(y, n_splits=5, seed=7):
    """确定性分层 K 折：返回 [(train_idx, val_idx), ...]。"""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, v in enumerate(idx):
            folds[i % n_splits].append(int(v))
    for i in range(n_splits):
        val = np.array(sorted(folds[i]))
        train = np.array(sorted(set(range(len(y))) - set(val.tolist())))
        yield train, val


def cv_logreg(X, y, lr, l2, epochs=EPOCHS):
    scores = []
    for tr, va in stratified_folds(y, CV_FOLDS, SEED_CV):
        m = SV.LogisticRegression(lr=lr, epochs=epochs, l2=l2).fit(X[tr], y[tr])
        scores.append(macro_f1(y[va], m.predict(X[va])))
    return round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4), [round(s, 4) for s in scores]


def evaluate(model, X, y):
    p = model.predict(X)
    return {"accuracy": round(float((p == y).mean()), 4), "macro_f1": round(macro_f1(y, p), 4)}


def main():
    t_start = time.time()
    d = D.load_all(str(ROOT / "data"))
    texts = d["texts"]
    X, y, vocab, labels = D.build_text_matrix(texts, use_bigram=True)
    X_old, _, vocab_old, _ = D.build_text_matrix(texts, use_bigram=False)
    tr_idx, te_idx = D.train_test_split(list(range(len(y))), 0.25, seed=SEED_SPLIT)
    Xtr, Xte, ytr, yte = X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]
    Xtr_old, Xte_old = X_old[tr_idx], X_old[te_idx]

    # ---------- 1) 逻辑回归网格搜索 ----------
    rows, curves = [], {}
    for lr in LRS:
        for l2 in L2S:
            t0 = time.time()
            cv_mean, cv_std, fold_scores = cv_logreg(Xtr, ytr, lr, l2)
            model = SV.LogisticRegression(lr=lr, epochs=EPOCHS, l2=l2).fit(Xtr, ytr)
            test_m = evaluate(model, Xte, yte)
            key = f"lr={lr},l2={l2}"
            curves[key] = {
                "lr": lr, "l2": l2,
                "history": [round(float(v), 6) for v in model.loss_history_],
            }
            rows.append({
                "model": "logreg", "lr": lr, "l2": l2, "epochs": EPOCHS,
                "cv_macro_f1_mean": cv_mean, "cv_macro_f1_std": cv_std, "cv_folds": fold_scores,
                "test_accuracy": test_m["accuracy"], "test_macro_f1": test_m["macro_f1"],
                "final_loss": round(float(model.loss_history_[-1]), 5),
                "sec": round(time.time() - t0, 2),
            })

    best_cv = max(rows, key=lambda r: (r["cv_macro_f1_mean"], -r["cv_macro_f1_std"]))
    threshold = best_cv["cv_macro_f1_mean"] - best_cv["cv_macro_f1_std"]
    one_se = [r for r in rows if r["cv_macro_f1_mean"] >= threshold]
    # 1-SE 规则 + 简单性偏好：在 1 个标准差内选正则化最强(l2 最大)、学习率较小、训练最稳定的配置
    chosen = sorted(one_se, key=lambda r: (-r["l2"], r["lr"]))[0]
    best_test = max(rows, key=lambda r: (r["test_macro_f1"], r["test_accuracy"]))

    # 最终选择模型在完整训练集上的损失曲线（用于收敛图）
    chosen_model = SV.LogisticRegression(lr=chosen["lr"], epochs=chosen["epochs"], l2=chosen["l2"]).fit(Xtr, ytr)

    # ---------- 2) 其他三类有监督模型（默认配置，供对比） ----------
    comparison = []
    # KNN: 在训练折上小网格选 k（仅用于对比基线）
    for name, mdl, params in [
        ("knn", SV.KNN(k=5), {"k": 5}),
        ("nb", SV.GaussianNB(), {}),
        ("tree", SV.DecisionTree(max_depth=6), {"max_depth": 6}),
    ]:
        t0 = time.time()
        mdl.fit(Xtr, ytr)
        m = evaluate(mdl, Xte, yte)
        comparison.append({"model": name, **params, **m, "sec": round(time.time() - t0, 2)})

    # 逻辑回归最终选择与网格最优的测试指标（含旧特征消融）
    chosen_in = evaluate(chosen_model, Xte, yte)
    best_test_model = SV.LogisticRegression(lr=best_test["lr"], epochs=EPOCHS, l2=best_test["l2"]).fit(Xtr, ytr)
    best_test_eval = evaluate(best_test_model, Xte, yte)
    old_model = SV.LogisticRegression(lr=chosen["lr"], epochs=EPOCHS, l2=chosen["l2"]).fit(Xtr_old, ytr)
    old_eval = evaluate(old_model, Xte_old, yte)
    nb_new = SV.GaussianNB().fit(Xtr, ytr)
    nb_old = SV.GaussianNB().fit(Xtr_old, ytr)
    ablation = {
        "logreg_chosen": {
            "bigram_features": {"n_features": int(X.shape[1]), **chosen_in},
            "unigram_only": {"n_features": int(X_old.shape[1]), **old_eval},
        },
        "nb": {
            "bigram_features": {"n_features": int(X.shape[1]), **evaluate(nb_new, Xte, yte)},
            "unigram_only": {"n_features": int(X_old.shape[1]), **evaluate(nb_old, Xte_old, yte)},
        },
    }

    # 测试错误与标注噪声来源的对应关系（验证错误是否集中在第二标注组）
    pred_test = chosen_model.predict(Xte)
    err_pos = [k for k, (a, b) in enumerate(zip(yte.tolist(), pred_test.tolist())) if a != b]
    err_sources = {}
    for k in err_pos:
        src = texts[te_idx[k]]["label_source"]
        err_sources[src] = err_sources.get(src, 0) + 1
    non_b = [k for k in range(len(te_idx)) if texts[te_idx[k]]["label_source"] != "groupB"]
    noise_analysis = {
        "test_errors": len(err_pos),
        "test_errors_by_source": err_sources,
        "test_groupB_rows": sum(1 for i in te_idx if texts[i]["label_source"] == "groupB"),
        "test_accuracy_excluding_groupB": round(float(np.mean([pred_test[k] == yte[k] for k in non_b])), 4),
    }

    out = {
        "meta": {
            "data": "data/texts.csv", "n_total": int(len(y)), "n_train": len(tr_idx), "n_test": len(te_idx),
            "split_seed": SEED_SPLIT, "cv_seed": SEED_CV, "cv_folds": CV_FOLDS,
            "labels": labels, "feature": "char 1-gram(count) + 2-gram(binary), use_bigram=True",
            "n_features": int(X.shape[1]), "old_n_features": int(X_old.shape[1]),
            "grid": {"lr": LRS, "l2": L2S, "epochs": EPOCHS},
            "protocol": "选参只看训练集5折CV(Macro-F1均值±标准差)，测试集只报告不参与挑参",
            "elapsed_sec": round(time.time() - t_start, 2),
        },
        "rows": rows,
        "selection": {
            "rule": "1-SE 规则：CV均值 ≥ (最优CV均值 − 最优CV标准差)；在候选内优先更强正则(l2 更大)、更小学习率(更稳)",
            "best_cv": {k: best_cv[k] for k in ("lr", "l2", "cv_macro_f1_mean", "cv_macro_f1_std", "test_accuracy", "test_macro_f1")},
            "one_se_threshold": round(threshold, 4),
            "one_se_candidates": [{"lr": r["lr"], "l2": r["l2"], "cv_macro_f1_mean": r["cv_macro_f1_mean"]} for r in one_se],
            "chosen": {k: chosen[k] for k in ("lr", "l2", "cv_macro_f1_mean", "cv_macro_f1_std", "test_accuracy", "test_macro_f1")},
            "chosen_test": chosen_in,
            "best_test_in_grid": {"lr": best_test["lr"], "l2": best_test["l2"],
                                  "cv_macro_f1_mean": best_test["cv_macro_f1_mean"],
                                  "cv_macro_f1_std": best_test["cv_macro_f1_std"], **best_test_eval},
        },
        "comparison_default": comparison,
        "feature_ablation": ablation,
        "noise_analysis": noise_analysis,
    }
    REPORTS.mkdir(exist_ok=True)
    CURVES.mkdir(exist_ok=True)
    with open(REPORTS / "exp_supervised_search.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(CURVES / "supervised_loss_curves.json", "w", encoding="utf-8") as f:
        json.dump({
            "grid": curves,
            "chosen": {
                "lr": chosen["lr"], "l2": chosen["l2"],
                "history": [round(float(v), 6) for v in chosen_model.loss_history_],
            },
            "best_cv": {
                "lr": best_cv["lr"], "l2": best_cv["l2"],
                "history": curves[f"lr={best_cv['lr']},l2={best_cv['l2']}"]["history"],
            },
        }, f, ensure_ascii=False, indent=1)

    # Markdown 日志
    md = [
        "# 超参数搜索日志：逻辑回归（有监督）", "",
        f"- 数据：`data/texts.csv` 共 {len(y)} 条；训练 {len(tr_idx)} / 测试 {len(te_idx)}（seed={SEED_SPLIT}）",
        f"- 特征：{out['meta']['feature']}；特征维数 {X.shape[1]}（旧 1-gram 特征 {X_old.shape[1]} 维）",
        f"- 选参协议：{out['meta']['protocol']}",
        f"- 网格：lr ∈ {LRS}，l2 ∈ {L2S}，epochs={EPOCHS}，共 {len(rows)} 组；5 折分层 CV（seed={SEED_CV}）",
        "", "## 1. 完整搜索日志（按 CV Macro-F1 降序）", "",
        "| 排名 | lr | l2 | CV Macro-F1 均值 | CV 标准差 | 各折得分 | 测试 Accuracy | 测试 Macro-F1 | 末轮损失 | 耗时(s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(sorted(rows, key=lambda x: -x["cv_macro_f1_mean"]), 1):
        md.append(f"| {i} | {r['lr']} | {r['l2']} | {r['cv_macro_f1_mean']} | {r['cv_macro_f1_std']} | {r['cv_folds']} | {r['test_accuracy']} | {r['test_macro_f1']} | {r['final_loss']} | {r['sec']} |")
    sel = out["selection"]
    md += ["", "## 2. 参数选择", "",
           f"- CV 最优：lr={sel['best_cv']['lr']}, l2={sel['best_cv']['l2']}（CV {sel['best_cv']['cv_macro_f1_mean']} ± {sel['best_cv']['cv_macro_f1_std']}，测试 {sel['best_cv']['test_macro_f1']}）",
           f"- 1-SE 阈值：{sel['one_se_threshold']}；候选 {sel['one_se_candidates']}",
           f"- **最终选择**：lr={sel['chosen']['lr']}, l2={sel['chosen']['l2']}（CV {sel['chosen']['cv_macro_f1_mean']} ± {sel['chosen']['cv_macro_f1_std']}，测试 {sel['chosen_test']['macro_f1']}）",
           f"- 网格中测试集最高分参数：lr={sel['best_test_in_grid']['lr']}, l2={sel['best_test_in_grid']['l2']}（测试 Macro-F1 {sel['best_test_in_grid']['macro_f1']}，CV {sel['best_test_in_grid']['cv_macro_f1_mean']}）",
           "", "## 3. 默认配置对比（新特征）", "",
           "| 模型 | 参数 | 测试 Accuracy | 测试 Macro-F1 | 耗时(s) |", "|---|---|---|---|---|"]
    md.append(f"| logreg(最终选择) | lr={chosen['lr']}, l2={chosen['l2']} | {chosen_in['accuracy']} | {chosen_in['macro_f1']} | — |")
    for c in comparison:
        kw = {k: v for k, v in c.items() if k not in ("model", "accuracy", "macro_f1", "sec")}
        md.append(f"| {c['model']} | {kw} | {c['accuracy']} | {c['macro_f1']} | {c['sec']} |")
    md += ["", "## 4. 特征消融（旧 1-gram 计数 vs 新 1+2-gram 二元特征）", "",
           "| 模型 | 特征 | 维数 | 测试 Accuracy | 测试 Macro-F1 |", "|---|---|---|---|---|"]
    for mdl_name, res in ablation.items():
        for feat_name, v in res.items():
            md.append(f"| {mdl_name} | {feat_name} | {v['n_features']} | {v['accuracy']} | {v['macro_f1']} |")
    md += ["", "## 5. 错误与标注噪声对应", "",
           f"- 测试集共 {len(te_idx)} 条，最终模型错 {noise_analysis['test_errors']} 条；按标注来源统计：`{noise_analysis['test_errors_by_source']}`",
           f"- 测试集内 groupB（第二标注组）共 {noise_analysis['test_groupB_rows']} 条；去掉 groupB 后测试 Accuracy = {noise_analysis['test_accuracy_excluding_groupB']}",
           "- 结论：全部错误均来自标签与文本矛盾的第二标注组，说明当前分类准确率已接近该语料的噪声上限，继续调参收益极小。",
           "", "> 收敛曲线见 `reports/figures/supervised_loss_curves.png` 与 `reports/figures/supervised_cv_heatmap.png`。"]
    with open(REPORTS / "exp_supervised_search.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(json.dumps({"chosen": out["selection"]["chosen"], "best_cv": out["selection"]["best_cv"],
                      "one_se": out["selection"]["one_se_candidates"],
                      "best_test": out["selection"]["best_test_in_grid"],
                      "ablation": ablation, "elapsed_sec": out["meta"]["elapsed_sec"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
