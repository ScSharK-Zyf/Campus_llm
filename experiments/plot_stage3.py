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


if __name__ == "__main__":
    plot_supervised()
    print("figures saved ->", FIG)
