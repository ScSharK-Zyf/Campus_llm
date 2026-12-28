"""推荐服务层（阶段6新增）：预计算得分、过滤已读、LRU/TTL 缓存、批量推荐与可核验理由。

设计要点（对应不一致项 I-01/I-10/I-11）:
  1. 修正候选过滤（I-01）：只保留用户未交互过的静态内容；
  2. 性能（I-11）:
       - 启动时一次性拟合 ItemKNN 并预计算全量得分矩阵 base_scores_ 与每用户排序 base_rank_；
       - 在线请求不再重算 R@S，也不重复排序全部候选；
       - (user,k) 结果缓存为已序列化的 items_json（OrderedDict LRU + TTL），命中时直接拼装响应；
       - 提供 recommend_batch() 批量接口共享同一预计算与缓存；
  3. 发布闭环（I-10）：已发布并通过审核的新内容由 add_published_item() 加入候选池；
     新内容得分 = 6.0 + 4.0 * 用户对该类别的历史偏好占比（新鲜度加权），理由中说明来源；
  4. 可解释性：每条推荐返回 reason（可核验的中文理由）与 reason_detail.basis（事实依据列表），
     依据只引用用户真实历史交互与相似度，不编造。
  5. 冷启动用户（无任何历史交互）：按全局热度排序，并给出“新用户按热门推荐”的依据。
"""
import json
import threading
import time
from collections import OrderedDict

import numpy as np

import recommend as RC

FRESH_BASE = 6.0
FRESH_WEIGHT = 4.0


class RecommendationService:
    def __init__(self, data, R, published_items=None, cache_size=512, ttl_seconds=300.0, topk=30):
        self.data = data
        self.users = data["users"]
        self.static_items = list(data["items"])
        self.items_by_id = {it["item_id"]: it for it in self.static_items}
        self.user_index = {u["user_id"]: i for i, u in enumerate(self.users)}
        self.R = np.asarray(R, dtype=np.float32)
        self.n_users, self.n_static_items = self.R.shape

        # ---- 启动时一次性预计算（优化核心） ----
        self.rec = RC.ItemKNN(topk=topk).fit(self.R)
        self.S_ = self.rec.S_
        self.base_scores_ = np.asarray(self.rec.score(self.R), dtype=np.float64)  # R @ S
        masked = np.where(self.R > 0, -np.inf, self.base_scores_)
        self.base_rank_ = np.argsort(-masked, axis=1)
        self.valid_counts_ = (self.R == 0).sum(axis=1).astype(int)
        self.popularity_ = self.R.sum(axis=0)
        self.pop_rank_ = np.argsort(-self.popularity_)

        # 类别偏好统计（用户 × 静态类别）
        self.cats = [it["category"] for it in self.static_items]
        self.cat_names = sorted(set(self.cats))
        self.cat_to_idx = {c: i for i, c in enumerate(self.cat_names)}
        self.cat_counts_ = np.zeros((self.n_users, len(self.cat_names)), dtype=np.float64)
        for j, cat in enumerate(self.cats):
            self.cat_counts_[:, self.cat_to_idx[cat]] += self.R[:, j]
        self.total_hist_ = self.R.sum(axis=1)
        self.cat_share_ = self.cat_counts_ / (self.total_hist_[:, None] + 1e-9)
        self.hist_ = [np.where(self.R[i] > 0)[0] for i in range(self.n_users)]

        # ---- 已发布内容与缓存 ----
        self.dynamic_items = []
        for it in (published_items or []):
            rec = dict(it) if isinstance(it, dict) else None
            if rec and "item_id" in rec:
                self.items_by_id[rec["item_id"]] = rec
                self.dynamic_items.append(rec)
        self._lock = threading.RLock()
        self._cache = OrderedDict()
        self.cache_size = int(cache_size)
        self.ttl = float(ttl_seconds)
        self.hits = 0
        self.misses = 0

    # ---------- 缓存与发布 ----------
    def clear_cache(self):
        with self._lock:
            self._cache.clear()
            self.hits = 0
            self.misses = 0

    def cache_stats(self):
        with self._lock:
            return {"cache_size": len(self._cache), "cache_hits": self.hits, "cache_misses": self.misses}

    def add_published_item(self, item):
        """审核通过的新内容进入推荐候选池，并清空缓存使所有用户可见。"""
        rec = dict(item)
        with self._lock:
            self.dynamic_items = [x for x in self.dynamic_items if x["item_id"] != rec["item_id"]]
            self.dynamic_items.append(rec)
            self.items_by_id[rec["item_id"]] = rec
            self._cache.clear()
        return rec

    # ---------- 理由生成 ----------
    def _category_share(self, ui, category):
        idx = self.cat_to_idx.get(category)
        return float(self.cat_share_[ui, idx]) if idx is not None else 0.0

    def _category_count(self, ui, category):
        idx = self.cat_to_idx.get(category)
        return int(self.cat_counts_[ui, idx]) if idx is not None else 0

    def _static_reason(self, ui, j, zero_history=False):
        it = self.static_items[j]
        cat = it["category"]
        if zero_history:
            pop = int(self.popularity_[j])
            basis = [{"type": "popularity", "text": f"新用户冷启动：全站 {pop} 次交互的热门内容",
                      "item_id": it["item_id"], "interactions": pop}]
            return f"你是新用户暂无历史行为，该内容属全站热门（{pop} 次交互）", {
                "type": "popularity_fallback", "basis": basis}
        count = self._category_count(ui, cat)
        share = self._category_share(ui, cat)
        basis = []
        if count > 0:
            basis.append({"type": "category_history",
                          "text": f"你浏览过 {count} 条「{cat}」内容（占历史交互 {share:.0%}）",
                          "item_count": count, "share": round(share, 4)})
        hist = self.hist_[ui]
        top_title, sim, top_id = None, 0.0, None
        if len(hist) > 0:
            sims = self.S_[hist, j]
            k = int(np.argmax(sims))
            sim = float(sims[k])
            top_j = int(hist[k])
            top_title = self.static_items[top_j]["title"]
            top_id = self.static_items[top_j]["item_id"]
            if sim > 0:
                basis.append({"type": "similar_history_item",
                              "text": f"与你浏览过的《{top_title}》最相似（相似度 {sim:.4f}）",
                              "item_id": top_id, "title": top_title, "similarity": round(sim, 4)})
        if count > 0 and top_title and sim > 0:
            reason = f"你浏览过 {count} 条「{cat}」内容，且该内容与你看过的《{top_title}》相似（相似度 {sim:.2f}）"
        elif top_title and sim > 0:
            reason = f"该内容与你看过的《{top_title}》相似（相似度 {sim:.2f}）"
        elif count > 0:
            reason = f"你浏览过 {count} 条「{cat}」内容，为你推荐同类内容"
        else:
            reason = f"为你推荐「{cat}」类内容"
            basis.append({"type": "fallback_category", "text": f"暂无足够同类历史，按「{cat}」类别推荐"})
        return reason, {"type": "itemknn", "basis": basis}

    def _published_reason(self, ui, item):
        cat = item["category"]
        count = self._category_count(ui, cat)
        share = self._category_share(ui, cat)
        basis = [{"type": "fresh_published",
                  "text": "该内容为刚刚发布并通过审核的新内容", "item_id": item["item_id"]}]
        if count > 0:
            basis.insert(0, {"type": "category_history",
                             "text": f"你浏览过 {count} 条「{cat}」内容（占历史交互 {share:.0%}）",
                             "item_count": count, "share": round(share, 4)})
            reason = f"新发布内容，属于你常看的「{cat}」（你浏览过 {count} 条，占 {share:.0%}）"
        else:
            reason = f"新发布内容，属于「{cat}」类别，作为新内容探索推荐"
            basis.append({"type": "exploration", "text": "你暂无该类别浏览记录，作为探索内容展示"})
        return reason, {"type": "fresh_published", "basis": basis}

    # ---------- 核心计算 ----------
    def _compute_items(self, ui, k):
        """计算某用户 Top-K 列表，返回 (items, timing_dict)。"""
        zero_history = int(self.total_hist_[ui]) == 0
        t0 = time.perf_counter()
        if zero_history:
            static_idxs = [int(j) for j in self.pop_rank_ if self.R[ui, j] == 0][:k]
        else:
            static_idxs = [int(j) for j in self.base_rank_[ui][:min(k, int(self.valid_counts_[ui]))]]

        candidates = []
        for j in static_idxs:
            score = float(self.popularity_[j]) if zero_history else float(self.base_scores_[ui, j])
            candidates.append((score, 0, j, "static"))
        for p_idx, item in enumerate(self.dynamic_items):
            score = round(FRESH_BASE + FRESH_WEIGHT * self._category_share(ui, item["category"]), 4)
            candidates.append((score, 1, p_idx, "published"))
        candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
        selected = candidates[:k]
        t_rank = time.perf_counter()

        out = []
        for score, kind, ref, source in selected:
            if source == "static":
                it = self.static_items[ref]
                reason, detail = self._static_reason(ui, ref, zero_history)
                is_new = False
            else:
                it = self.dynamic_items[ref]
                reason, detail = self._published_reason(ui, it)
                is_new = True
            out.append({
                "item_id": it["item_id"],
                "title": it["title"],
                "category": it["category"],
                "score": round(float(score), 4),
                "reason": reason,
                "reason_detail": detail,
                "is_new": is_new,
            })
        t_reason = time.perf_counter()
        return out, {
            "score_ms": 0.0,  # 得分矩阵在启动时已预计算，请求路径不重算
            "candidate_ms": round((t_rank - t0) * 1000, 4),
            "reason_ms": round((t_reason - t_rank) * 1000, 4),
            "serialize_ms": 0.0,
        }

    def _obtain(self, user_id, k):
        """返回 (items_json, cached, timing, elapsed_ms)；失败抛 KeyError。"""
        ui = self.user_index[user_id]
        key = (user_id, int(k))
        t_start = time.perf_counter()
        t_lookup = time.perf_counter()
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None and entry[1] > t_lookup:
                self._cache.move_to_end(key)
                self.hits += 1
                items_json, _exp = entry
                cached = True
            else:
                cached = False
                if entry is not None:
                    del self._cache[key]
        lookup_ms = round((time.perf_counter() - t_lookup) * 1000, 4)
        if cached:
            elapsed = round((time.perf_counter() - t_start) * 1000, 4)
            timing = {"cache_lookup_ms": lookup_ms, "score_ms": 0.0, "candidate_ms": 0.0,
                      "reason_ms": 0.0, "serialize_ms": 0.0, "total_ms": elapsed}
            return items_json, True, timing, elapsed

        with self._lock:
            self.misses += 1
        items, timings = self._compute_items(ui, k)
        t_ser = time.perf_counter()
        items_json = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
        ser_ms = round((time.perf_counter() - t_ser) * 1000, 4)
        with self._lock:
            self._cache[key] = (items_json, time.perf_counter() + self.ttl)
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        elapsed = round((time.perf_counter() - t_start) * 1000, 4)
        timing = {"cache_lookup_ms": lookup_ms, **timings, "serialize_ms": ser_ms, "total_ms": elapsed}
        return items_json, False, timing, elapsed

    # ---------- 对外接口 ----------
    def recommend_json(self, user_id, k=10):
        """组装完整 JSON 字符串（业务接口直接返回，避免重复序列化 items）。"""
        items_json, cached, timing, elapsed = self._obtain(user_id, k)
        return ('{"items":' + items_json
                + ',"cached":' + ("true" if cached else "false")
                + ',"elapsed_ms":' + f"{elapsed:.4f}"
                + ',"timing":' + json.dumps(timing, ensure_ascii=False, separators=(",", ":")) + "}")

    def recommend(self, user_id, k=10):
        return json.loads(self.recommend_json(user_id, k))

    def recommend_batch_json(self, user_ids, k=10):
        """批量推荐：直接拼装 JSON 字符串，避免逐用户 json.loads/dumps 的重复开销。"""
        t0 = time.perf_counter()
        parts = []
        for uid in user_ids:
            if not isinstance(uid, str) or uid not in self.user_index:
                parts.append(json.dumps(str(uid), ensure_ascii=False) + ':{"error":"user not found"}')
                continue
            items_json, cached, _timing, _elapsed = self._obtain(uid, k)
            parts.append(json.dumps(uid, ensure_ascii=False)
                         + ':{"items":' + items_json
                         + ',"cached":' + ("true" if cached else "false") + "}")
        elapsed = (time.perf_counter() - t0) * 1000
        return ('{"results":{' + ",".join(parts) + '},"elapsed_ms":' + f"{elapsed:.4f}" + "}")

    def recommend_batch(self, user_ids, k=10):
        return json.loads(self.recommend_batch_json(user_ids, k))
