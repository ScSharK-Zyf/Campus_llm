"""生成阶段3（超参数实验）图表，读取实验 JSON 输出 PNG 到 reports/figures/。

运行:
    .venv/Scripts/python.exe experiments/plot_stage3.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def plot_supervised():
    sup = json.loads((REPORTS / "exp_supervised_search.json").read_text(encoding="utf-8"))
    curves = json.loads((REPORTS / "curves" / "supervised_loss_curves.json").read_text(encoding="utf-8"))
    chosen = sup["selection"]["chosen"]
    best_cv = sup["selection"]["best_cv"]
    self_rows = sup["rows"]
    lowest_loss = min(self_rows, key=lambda r: r["final_loss"])

    # 1) 收敛曲线
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    picks = [
        (f"最终选择 lr={chosen['lr']}, l2={chosen['l2']}", curves["chosen"]["history"], "#1f77b4", "-", 2.2),
        (f"CV最优 lr={best_cv['lr']}, l2={best_cv['l2']}", curves["best_cv"]["history"], "#d62728", "--", 1.8),
        (f"训练损失最低 lr={lowest_loss['lr']}, l2={lowest_loss['l2']}", curves["grid"][f"lr={lowest_loss['lr']},l2={lowest_loss['l2']}"]["history"], "#2ca02c", ":", 1.8),
        ("弱正则 lr=0.1, l2=0.0001", curves["grid"]["lr=0.1,l2=0.0001"]["history"], "#9467bd", "-.", 1.4),
    ]
    for label, hist, color, ls, lw in picks:
        ax.plot(range(len(hist)), hist, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.set_xlabel("训练轮数 epoch")
    ax.set_ylabel("训练目标函数（平均交叉熵 + 0.5·l2·||w||²）")
    ax.set_title("逻辑回归不同超参数的训练损失收敛曲线（训练集 675 条）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "supervised_loss_curves.png")
    plt.close(fig)

    # 2) CV 热力图
    lrs = sorted({r["lr"] for r in self_rows})
    l2s = sorted({r["l2"] for r in self_rows})
    M = [[next(r["cv_macro_f1_mean"] for r in self_rows if r["lr"] == lr and r["l2"] == l2) for l2 in l2s] for lr in lrs]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    im = ax.imshow(M, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(l2s)), [str(x) for x in l2s])
    ax.set_yticks(range(len(lrs)), [str(x) for x in lrs])
    ax.set_xlabel("L2 正则系数 l2")
    ax.set_ylabel("学习率 lr")
    ax.set_title("逻辑回归 5 折交叉验证 Macro-F1（lr × l2）")
    for i in range(len(lrs)):
        for j in range(len(l2s)):
            txt = f"{M[i][j]:.4f}"
            if lrs[i] == chosen["lr"] and l2s[j] == chosen["l2"]:
                txt += "\n★选中"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="black" if M[i][j] < 0.91 else "white")
    fig.colorbar(im, ax=ax, label="CV Macro-F1 均值")
    fig.tight_layout()
    fig.savefig(FIG / "supervised_cv_heatmap.png")
    plt.close(fig)


def plot_cluster():
    clus = json.loads((REPORTS / "exp_cluster_search.json").read_text(encoding="utf-8"))
    curves = json.loads((REPORTS / "curves" / "cluster_convergence.json").read_text(encoding="utf-8"))
    rows = clus["search_log"]
    ks = [r["k"] for r in rows]
    sil = [r["silhouette"] for r in rows]
    inertia = [r["best_inertia"] for r in rows]
    CHOSEN_K = 4
    BEST_SIL_K = max(rows, key=lambda r: r["silhouette"])["k"]

    fig, ax1 = plt.subplots(figsize=(7.6, 4.4))
    ax1.plot(ks, sil, "o-", color="#1f77b4", label="轮廓系数（越大越好）")
    ax1.set_xlabel("簇数 k")
    ax1.set_ylabel("轮廓系数", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(ks, inertia, "s--", color="#d62728", label="最优 inertia（越小越好）")
    ax2.set_ylabel("簇内平方和 inertia", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    for k, s, v in zip(ks, sil, inertia):
        ax1.annotate(f"{s:.3f}", (k, s), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color="#1f77b4")
    ax1.axvline(CHOSEN_K, color="#2ca02c", linestyle="--", alpha=0.8)
    ax1.set_ylim(-0.005, max(sil) * 1.25)
    ax1.text(CHOSEN_K + 0.08, max(sil) * 0.88, "最终选择 k=4\n(类别语义最清晰)", color="#2ca02c", fontsize=8.5)
    ax1.axvline(BEST_SIL_K, color="#ff7f0e", linestyle=":", alpha=0.9)
    ax1.text(BEST_SIL_K + 0.08, max(sil) * 1.14, f"轮廓最高 k={BEST_SIL_K}", color="#ff7f0e", fontsize=8.5)
    ax1.set_xticks(ks)
    ax1.set_title("K-Means：轮廓系数与 inertia 随 k 的变化（5 次重启取最优）")
    fig.tight_layout()
    fig.savefig(FIG / "kmeans_silhouette_inertia.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    ax = axes[0]
    for i, item in enumerate(curves[str(CHOSEN_K)]["history_all"]):
        ax.plot(range(1, len(item["history"]) + 1), item["history"], marker="o", markersize=3,
                label=f"seed={item['seed']}", color=COLORS[i % len(COLORS)], linewidth=1.4)
    ax.set_xlabel("迭代轮数")
    ax.set_ylabel("inertia")
    ax.set_title(f"k={CHOSEN_K} 不同初始化种子的收敛曲线")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    for idx, k in enumerate([2, 3, 4]):
        hist = curves[str(k)]["history_best"]
        ax.plot(range(1, len(hist) + 1), hist, marker="o", markersize=3,
                label=f"k={k} 最优种子 {curves[str(k)]['best_seed']}",
                color=COLORS[idx], linewidth=1.6)
    ax.set_xlabel("迭代轮数")
    ax.set_ylabel("inertia")
    ax.set_title("k=2/3/4 最优重启收敛曲线对比")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "kmeans_convergence.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_supervised()
    plot_cluster()
    print("figures saved ->", FIG)
