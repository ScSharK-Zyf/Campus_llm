"""阶段3超参数实验相关单元测试。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import cluster as CL  # noqa: E402
import supervised as SV  # noqa: E402
import train as T  # noqa: E402


class TestLogisticRegression(unittest.TestCase):
    def test_loss_history_and_convergence(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(0.0, 1.0, (30, 2)), rng.normal(3.0, 1.0, (30, 2))])
        y = np.array([0] * 30 + [1] * 30)
        m = SV.LogisticRegression(lr=0.5, epochs=100, l2=0.01).fit(X, y)
        self.assertEqual(len(m.loss_history_), 101)
        self.assertLess(m.loss_history_[-1], m.loss_history_[0])
        self.assertGreater((m.predict(X) == y).mean(), 0.9)

    def test_gradient_scale_consistency(self):
        """偏置梯度与权重梯度统一按均值尺度：对常特征 X 求数值梯度对比。"""
        rng = np.random.default_rng(1)
        X = rng.normal(size=(8, 2))
        y = np.array([0, 1] * 4)
        m = SV.LogisticRegression(lr=0.5, epochs=1, l2=0.0)
        m.w_ = np.zeros((2, 2))
        m.b_ = np.zeros(2)
        P = SV._softmax(X @ m.w_ + m.b_)
        Y = SV._onehot(y, 2)
        # bias 一步更新量应等于 lr * mean(P-Y)
        m.fit(X, y)
        expected_b = -0.5 * (P - Y).mean(axis=0)
        np.testing.assert_allclose(m.b_, expected_b, atol=1e-10)


class TestMetrics(unittest.TestCase):
    def test_macro_f1_covers_union_of_labels(self):
        out = T.metrics(np.array([0, 0]), np.array([0, 1]))
        # 类0: F1=2/3；类1: F1=0；宏平均=1/3（若只看 y 的类别会得到 2/3）
        self.assertAlmostEqual(out["macro_f1"], 0.3333, places=3)
        self.assertAlmostEqual(out["accuracy"], 0.5, places=4)


class TestKMeans(unittest.TestCase):
    def test_kmeans_detail_consistency(self):
        rng = np.random.default_rng(2)
        X = np.vstack([rng.normal(0, 0.3, (10, 2)), rng.normal(2, 0.3, (10, 2))])
        a = CL.kmeans_detail(X, 2, seeds=(42, 43), iters=50)
        b = CL.kmeans_detail(X, 2, seeds=(42, 43), iters=50)
        self.assertEqual(a["best"]["inertia"], b["best"]["inertia"])
        for r in a["restarts"]:
            self.assertEqual(r["n_iter"], len(r["iterations"]))
            self.assertEqual(r["inertia"], r["iterations"][-1])
        self.assertLessEqual(a["best"]["inertia"], min(r["inertia"] for r in a["restarts"]))
        self.assertGreater(CL.silhouette(X, a["best"]["labels"]), 0.5)

    def test_choose_k_returns_one_entry_per_k(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(20, 3))
        res = CL.choose_k(X, ks=(2, 3), seed=42, n_init=2)
        self.assertEqual([k for k, _, _ in res], [2, 3])
        for k, s, inertia in res:
            self.assertEqual(k, int(k))
            self.assertTrue(-1.0 <= s <= 1.0)
            self.assertGreater(inertia, 0)


if __name__ == "__main__":
    unittest.main()
