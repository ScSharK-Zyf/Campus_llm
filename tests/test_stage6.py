"""阶段6测试：推荐服务缓存/过滤/批量/可核验理由、持久化存储、Web接口闭环。"""
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "ml"))

from fastapi.testclient import TestClient  # noqa: E402

import app.main as M  # noqa: E402
import data as D  # noqa: E402
import llm_client  # noqa: E402
from service import RecommendationService  # noqa: E402
from store import Store  # noqa: E402


def tiny_data():
    users = [{"user_id": "u0001", "age": 20, "dept": "计算机学院", "device": "ios", "group_id": 0, "signup_day": 1},
             {"user_id": "u0002", "age": 21, "dept": "艺术学院", "device": "web", "group_id": 1, "signup_day": 2},
             {"user_id": "u0003", "age": 22, "dept": "经管学院", "device": "android", "group_id": 2, "signup_day": 3}]
    items = [{"item_id": "i0001", "title": "内容1", "category": "课程资料", "owner_id": "u0001", "created_ts": 1},
             {"item_id": "i0002", "title": "内容2", "category": "课程资料", "owner_id": "u0001", "created_ts": 1},
             {"item_id": "i0003", "title": "内容3", "category": "二手交易", "owner_id": "u0002", "created_ts": 1},
             {"item_id": "i0004", "title": "内容4", "category": "二手交易", "owner_id": "u0002", "created_ts": 1},
             {"item_id": "i0005", "title": "内容5", "category": "讲座信息", "owner_id": "u0003", "created_ts": 1}]
    inter = [{"user_id": "u0001", "item_id": "i0001"}, {"user_id": "u0001", "item_id": "i0002"},
             {"user_id": "u0002", "item_id": "i0003"}, {"user_id": "u0002", "item_id": "i0004"}]
    return {"users": users, "items": items, "inter": inter, "social": [], "texts": [], "context": []}


def tiny_service():
    d = tiny_data()
    R = D.build_matrix(d["inter"], 3, len(d["items"]))
    return RecommendationService(d, R, published_items=[], cache_size=2, ttl_seconds=60.0), d, R


class TestService(unittest.TestCase):
    def test_excludes_interacted_and_has_verifiable_reason(self):
        svc, d, R = tiny_service()
        data = svc.recommend("u0001", k=10)
        ids = [x["item_id"] for x in data["items"]]
        self.assertEqual(len(ids), 3)
        self.assertFalse({"i0001", "i0002"} & set(ids))  # 已交互的不再推荐（I-01 修复）
        for it in data["items"]:
            self.assertTrue(it["reason"])
            self.assertTrue(it["reason_detail"]["basis"])
            self.assertFalse(it["is_new"])

    def test_cache_hit_miss_and_lru(self):
        svc, _, _ = tiny_service()
        first = svc.recommend("u0001", 10)
        second = svc.recommend("u0001", 10)
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        st = svc.cache_stats()
        self.assertEqual(st["cache_misses"], 1)
        self.assertEqual(st["cache_hits"], 1)
        # cache_size=2: 访问三个键后容量不超过 2
        svc.recommend("u0001", 20)
        svc.recommend("u0002", 10)
        self.assertLessEqual(svc.cache_stats()["cache_size"], 2)
        svc.clear_cache()
        self.assertEqual(svc.cache_stats()["cache_size"], 0)

    def test_batch_and_invalid_user(self):
        svc, _, _ = tiny_service()
        res = svc.recommend_batch(["u0001", "u0002", "u9999"], k=5)
        self.assertIn("u0001", res["results"])
        self.assertEqual(len(res["results"]["u0001"]["items"]), 3)
        self.assertEqual(res["results"]["u9999"], {"error": "user not found"})
        self.assertIn("elapsed_ms", res)

    def test_published_item_enters_pool_with_reason(self):
        svc, _, _ = tiny_service()
        _ = svc.recommend("u0001", 10)
        svc.add_published_item({"item_id": "p0001", "title": "新发布内容", "category": "课程资料",
                                "owner_id": "u0001", "created_ts": 99})
        self.assertEqual(svc.cache_stats()["cache_size"], 0)  # 新发布后缓存失效
        data = svc.recommend("u0001", 10)
        new_items = [x for x in data["items"] if x["item_id"] == "p0001"]
        self.assertEqual(len(new_items), 1)
        self.assertTrue(new_items[0]["is_new"])
        self.assertIn("新发布", new_items[0]["reason"])
        self.assertTrue(any(b["type"] == "fresh_published" for b in new_items[0]["reason_detail"]["basis"]))

    def test_zero_history_user_gets_popularity_reason(self):
        svc, _, _ = tiny_service()
        data = svc.recommend("u0003", 5)
        self.assertTrue(data["items"])
        for it in data["items"]:
            self.assertEqual(it["reason_detail"]["type"], "popularity_fallback")
            self.assertIn("新用户", it["reason"])


class TestStore(unittest.TestCase):
    def test_audit_and_published_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            st = Store(td)
            st.append_audit({"text": "a", "label": "normal"})
            st.append_audit({"text": "b", "label": "ad"})
            items = st.list_audit(limit=20)
            self.assertEqual([x["text"] for x in items], ["b", "a"])  # 最新在前
            self.assertEqual(len(st.list_audit(limit=1)), 1)
            p1 = st.add_published("标题", "课程资料", "u0001")
            p2 = st.add_published("标题2", "课程资料", None)
            self.assertEqual(p1["item_id"], "p0001")
            self.assertEqual(p2["item_id"], "p0002")
            # 重新加载同目录可读回
            st2 = Store(td)
            self.assertEqual([x["text"] for x in st2.list_audit(10)], ["b", "a"])
            self.assertEqual([x["item_id"] for x in st2.list_published()], ["p0001", "p0002"])


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = M.create_app(runtime_dir=self.tmp.name, llm=llm_client.LLMClient(backend="mock"))
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()

    def _top_category(self, uid):
        idx = int(uid[1:]) - 1
        cats = [it["category"] for it in M.DATA["items"]]
        cnt = Counter(cats[j] for j in range(M.N_I) if M.R[idx, j] > 0)
        return cnt.most_common(1)[0][0]

    def test_login_and_errors(self):
        r = self.client.post("/api/login", json={"user_id": "u0150"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["user_id"], "u0150")
        self.assertEqual(self.client.post("/api/login", json={"user_id": "u9999"}).status_code, 404)
        self.assertEqual(self.client.get("/api/recommend?user_id=u9999&k=10").status_code, 404)
        self.assertEqual(self.client.get("/api/recommend?user_id=u0150&k=0").status_code, 400)
        self.assertEqual(self.client.get("/api/recommend?user_id=u0150&k=51").status_code, 400)

    def test_recommend_shape_and_cache(self):
        r1 = self.client.get("/api/recommend?user_id=u0150&k=10")
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertEqual(len(d1["items"]), 10)
        self.assertFalse(d1["cached"])
        for key in ("elapsed_ms", "timing"):
            self.assertIn(key, d1)
        for key in ("cache_lookup_ms", "score_ms", "candidate_ms", "reason_ms", "serialize_ms", "total_ms"):
            self.assertIn(key, d1["timing"])
        first_ids = [x["item_id"] for x in d1["items"]]
        # 不再推荐用户已交互内容
        idx = int("u0150"[1:]) - 1
        interacted = {M.DATA["items"][j]["item_id"] for j in range(M.N_I) if M.R[idx, j] > 0}
        self.assertFalse(interacted & set(first_ids))
        item = d1["items"][0]
        for key in ("item_id", "title", "category", "score", "reason", "reason_detail", "is_new"):
            self.assertIn(key, item)
        self.assertTrue(item["reason"])
        self.assertTrue(item["reason_detail"]["basis"])
        d2 = self.client.get("/api/recommend?user_id=u0150&k=10").json()
        self.assertTrue(d2["cached"])

    def test_saturated_user_gets_empty_without_published(self):
        # u0001 已与全部 60 条交互，过滤后无静态候选
        d = self.client.get("/api/recommend?user_id=u0001&k=10").json()
        self.assertEqual(d["items"], [])

    def test_publish_harmful_blocked_and_audited(self):
        r = self.client.post("/api/publish", json={
            "text": "资料免费领，加微信", "category": "课程资料", "user_id": "u0150"})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertFalse(d["published"])
        self.assertIsNone(d["item"])
        self.assertEqual(d["audit"]["label"], "ad")
        self.assertIn(d["audit"]["evidence"], "资料免费领，加微信")
        self.assertTrue(d["audit"]["evidence"])
        logs = self.client.get("/api/audit?limit=5").json()
        self.assertEqual(logs[0]["text"], "资料免费领，加微信")
        self.assertFalse(logs[0]["published"])
        self.assertEqual(self.client.get("/api/stats").json()["published_items"], 0)

    def test_publish_normal_enters_recommend_pool_and_persists(self):
        cat = self._top_category("u0150")
        r = self.client.post("/api/publish", json={
            "text": "图书馆三楼自习，今晚七点有人一起吗", "category": cat, "user_id": "u0150"})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertTrue(d["published"])
        new_item = d["item"]
        self.assertEqual(new_item["item_id"], "p0001")
        items = self.client.get("/api/recommend?user_id=u0150&k=20").json()["items"]
        found = [x for x in items if x["item_id"] == "p0001"]
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0]["is_new"])
        # 审核记录持久化 + 重启后仍可推荐
        logs = self.client.get("/api/audit?limit=5").json()
        self.assertEqual(logs[0]["item_id"], "p0001")
        self.assertTrue(logs[0]["published"])
        app2 = M.create_app(runtime_dir=self.tmp.name, llm=llm_client.LLMClient(backend="mock"))
        with TestClient(app2) as c2:
            self.assertEqual(c2.get("/api/stats").json()["published_items"], 1)
            items2 = c2.get("/api/recommend?user_id=u0150&k=20").json()["items"]
            self.assertIn("p0001", [x["item_id"] for x in items2])
            logs2 = c2.get("/api/audit?limit=5").json()
            self.assertEqual(logs2[0]["text"], "图书馆三楼自习，今晚七点有人一起吗")

    def test_publish_too_short_and_batch(self):
        self.assertEqual(self.client.post("/api/publish", json={"text": "短", "category": "课程资料"}).status_code, 400)
        r = self.client.post("/api/recommend/batch", json={"user_ids": ["u0150", "u0200", "nope"], "k": 5})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(len(d["results"]["u0150"]["items"]), 5)
        self.assertEqual(d["results"]["nope"], {"error": "user not found"})
        self.assertEqual(self.client.post("/api/recommend/batch", json={"user_ids": [], "k": 5}).status_code, 400)
        self.assertEqual(self.client.post("/api/recommend/batch", json={"user_ids": ["u0150"], "k": 99}).status_code, 400)

    def test_index_has_four_pages(self):
        html = self.client.get("/").text
        for txt in ("① 登录", "② 发布审核", "③ 推荐流", "④ 审核记录"):
            self.assertIn(txt, html)


if __name__ == "__main__":
    unittest.main()
