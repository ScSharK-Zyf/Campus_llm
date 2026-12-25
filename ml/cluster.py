"""K-Means 与轮廓系数, 用于用户分群与分群数选择。

修正记录(I-09):
  基线 choose_k() 对每个 k 调用两次 kmeans()（一次算轮廓系数、一次取 inertia），
  不仅重复计算，而且只做单次随机初始化，结果对初始化敏感。
  现提供:
    - _kmeans_once(): 单次运行并记录每次迭代的 inertia 历史(供收敛曲线)；
    - kmeans(..., n_init=N): 多次重启取 inertia 最小的一次；
    - kmeans_detail(..., seeds=(...)): 返回每个重启种子的完整记录(搜索日志)；
    - choose_k(): 每个 k 只拟合一次，支持 n_init。
"""
import numpy as np


def _kmeans_once(X, k, seed=42, iters=100):
    """单次 K-Means: 随机选点初始化 + 最近质心分配 + 质心更新。

    返回 (labels, centroids, inertia, inertia_history, n_iter)。
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    C = X[rng.choice(n, k, replace=False)].copy()
    labels = np.full(n, -1, dtype=int)
    history = []
    n_iter = 0
    for it in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        C_new = C.copy()
        for j in range(k):
            idx = new == j
            if idx.any():
                C_new[j] = X[idx].mean(axis=0)
        inertia = float(((X - C_new[new]) ** 2).sum())
        history.append(inertia)
        n_iter = it + 1
        converged = np.array_equal(new, labels)
        labels, C = new, C_new
        if converged:
            break
    return labels, C, float(((X - C[labels]) ** 2).sum()), history, n_iter


def kmeans(X, k, seed=42, iters=100, n_init=1):
    """多次随机初始化取 inertia 最小者，返回 (labels, centroids, inertia)。"""
    best = None
    for r in range(n_init):
        labels, C, inertia, _, _ = _kmeans_once(X, k, seed=seed + r, iters=iters)
        if best is None or inertia < best[2]:
            best = (labels, C, inertia)
    return best


def kmeans_detail(X, k, seeds=(42,), iters=100):
    """对同一 k 用多个初始化种子运行，返回可写入搜索日志的明细。"""
    restarts = []
    for s in seeds:
        labels, C, inertia, history, n_iter = _kmeans_once(X, k, seed=s, iters=iters)
        restarts.append({
            "seed": int(s),
            "inertia": round(float(inertia), 4),
            "n_iter": int(n_iter),
            "iterations": [round(float(v), 4) for v in history],
            "labels": labels,
            "centroids": C,
        })
    best_idx = int(np.argmin([r["inertia"] for r in restarts]))
    return {
        "k": int(k),
        "best_seed": restarts[best_idx]["seed"],
        "best": restarts[best_idx],
        "restarts": restarts,
    }


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = len(X)
    if len(set(labels)) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42, iters=100, n_init=1):
    """遍历候选 k, 每个 k 只拟合一次, 返回 [(k, silhouette, inertia), ...]。"""
    out = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed=seed, iters=iters, n_init=n_init)
        out.append((k, silhouette(X, labels), inertia))
    return out
