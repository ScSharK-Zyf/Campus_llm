"""阶段4推荐算法测试：SocialMF 社交正则方向、度归一化与冷启动融合。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import recommend as RC  # noqa: E402


class TestSocialMF(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n, self.m = 12, 8
        R = np.zeros((self.n, self.m), dtype=np.float32)
        # 前 8 个用户有 4 条交互；后 4 个为冷启动（0 交互）
        R[:8, :] = 0.0
        for i in range(8):
            R[i, rng.choice(self.m, 4, replace=False)] = 1.0
        self.R_train = R
        # 完全图（每个用户与所有其他用户相连），便于观察正则方向
        W = np.ones((self.n, self.n), dtype=np.float32)
        np.fill_diagonal(W, 0.0)
        self.W = W

    def _fit(self, **kw):
        params = dict(k=4, epochs=30, lr=0.02, lam=0.01, alpha=0.6, seed=7)
        params.update(kw)
        return RC.SocialMF(**params).fit(self.R_train, self.W)

    def test_social_regularization_direction_without_data(self):
        """无交互数据时只剩社交正则：旧实现应放大邻居距离，修正实现应缩小。"""
        R_zero = np.zeros_like(self.R_train)
        legacy = RC.SocialMF(k=4, epochs=10, lr=0.05, lam=0.0, alpha=0.6, seed=7,
                             social_mode="legacy").fit(R_zero, self.W)
        fixed = RC.SocialMF(k=4, epochs=10, lr=0.05, lam=0.0, alpha=0.6, seed=7,
                            social_mode="correct").fit(R_zero, self.W)
        self.assertGreater(legacy.diag_["neighbor_dist_ratio_all"], 1.5)
        self.assertLess(fixed.diag_["neighbor_dist_ratio_all"], 1.0)

    def test_legacy_far_worse_than_correct_with_data(self):
        legacy = self._fit(social_mode="legacy")
        fixed = self._fit(social_mode="correct")
        self.assertGreater(legacy.diag_["neighbor_dist_ratio_all"], 1.0)
        self.assertGreater(legacy.diag_["neighbor_dist_ratio_all"],
                           2.0 * fixed.diag_["neighbor_dist_ratio_all"])

    def test_cold_users_detected_and_blended(self):
        m = self._fit(social_mode="correct", cold_blend=1.0)
        self.assertEqual(m.diag_["cold_users"], 4)
        # cold_blend=1 时冷启动用户的有效向量应等于邻居平均向量
        for i in range(8, 12):
            np.testing.assert_allclose(m.P_eff_[i], m.neighbor_avg_[i], atol=1e-6)
        # 非冷启动用户向量保持为 P_
        for i in range(8):
            np.testing.assert_allclose(m.P_eff_[i], m.P_[i], atol=1e-9)
        S = m.score(self.R_train)
        self.assertEqual(S.shape, (self.n, self.m))
        self.assertTrue(np.isfinite(S).all())
        self.assertEqual(m.diag_["neighbor_dist_ratio_cold"] > 0, True)
        self.assertEqual(m.diag_["cold_blend"], 1.0)

    def test_cold_blend_zero_leaves_effective_vectors_unchanged(self):
        m = self._fit(social_mode="correct", cold_blend=0.0)
        np.testing.assert_allclose(m.P_eff_, m.P_)


if __name__ == "__main__":
    unittest.main()
