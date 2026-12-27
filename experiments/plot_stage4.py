"""推荐实验图表：整体 P@10/R@10、冷启动 P@10、SocialMF 邻居距离诊断。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140

NAMES = {
    "popularity": "Popularity",
    "itemknn": "ItemKNN",
    "mf": "MF",
    "socialmf_legacy": "SocialMF(旧)",
    "socialmf_fixed": "SocialMF(修正)",
    "socialmf_tuned": "SocialMF(融合改进)",
}


def main():
    d = json.loads((REPORTS / "exp_recommend.json").read_text(encoding="utf-8"))
    res = d["test_results"]
    order = ["popularity", "itemknn", "mf", "socialmf_legacy", "socialmf_fixed", "socialmf_tuned"]
    labels = [NAMES[k] for k in order]
    p = [res[k]["p@10"] for k in order]
    r = [res[k]["r@10"] for k in order]
    cold = [res[k]["cold_p@10"] for k in order]
    ca = d["cold_analysis"]
    colors = ["#7f7f7f", "#1f77b4", "#9467bd", "#ff7f0e", "#8c564b", "#2ca02c"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    x = np.arange(len(order))
    w = 0.38
    ax = axes[0]
    ax.bar(x - w / 2, p, width=w, color="#1f77b4", label="P@10")
    ax.bar(x + w / 2, r, width=w, color="#aec7e8", label="R@10")
    for i, (a, b) in enumerate(zip(p, r)):
        ax.text(i - w / 2, a + 0.01, f"{a:.3f}", ha="center", fontsize=6.8)
        ax.text(i + w / 2, b + 0.01, f"{b:.3f}", ha="center", fontsize=6.8)
    ax.set_xticks(x, labels, rotation=28, ha="right", fontsize=7.5)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("指标值")
    ax.set_title("整体推荐指标（测试留出 seed=42）")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    bars = ax.bar(x, cold, color=colors)
    ax.axhline(ca["random_ranking_expected_cold_p10"], color="#d62728", linestyle="--", linewidth=1.3,
               label=f"随机排序期望≈{ca['random_ranking_expected_cold_p10']}")
    for i, v in enumerate(cold):
        ax.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, labels, rotation=28, ha="right", fontsize=7.5)
    ax.set_ylim(0, 0.062)
    ax.set_ylabel("冷启动用户 P@10")
    ax.set_title(f"冷启动 P@10（{ca['cold_users']} 名用户）")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    cats = ["全体用户", "冷启动用户"]
    legacy = [ca["legacy_neighbor_dist_ratio_all"], ca["legacy_neighbor_dist_ratio_cold"]]
    fixed = [ca["fixed_neighbor_dist_ratio_all"], ca["fixed_neighbor_dist_ratio_cold"]]
    xx = np.arange(2)
    ax.bar(xx - 0.18, legacy, width=0.36, color="#ff7f0e", label="旧实现(符号反)")
    ax.bar(xx + 0.18, fixed, width=0.36, color="#2ca02c", label="修正实现")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, label="初始距离=1")
    for i, (a, b) in enumerate(zip(legacy, fixed)):
        ax.text(i - 0.18, a + 0.08, f"{a:.2f}×", ha="center", fontsize=8)
        ax.text(i + 0.18, b + 0.08, f"{b:.2f}×", ha="center", fontsize=8)
    ax.set_xticks(xx, cats)
    ax.set_ylabel("训练后/初始 邻居平均距离比")
    ax.set_title("社交正则效果：把用户推远还是拉近")
    ax.set_ylim(0, 5.1)
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG / "recommend_comparison.png")
    plt.close(fig)
    print("saved", FIG / "recommend_comparison.png")


if __name__ == "__main__":
    main()
