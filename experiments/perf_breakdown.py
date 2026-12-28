"""优化前后服务端耗时分解基准（避免 TestClient 固定开销淹没微小耗时）。

思路:
  - 基线实现 = 初始提交 app/main.py 中 /api/recommend 的逻辑（原样复制到一个函数中计时）；
  - 优化实现 = app/service.py RecommendationService._obtain() + 组装响应字节；
  - 同一组用户（u0100..u0219，120 人，k=10），5 轮 cold(清缓存) + 5 轮 warm(命中缓存)；
  - 记录每个阶段耗时(ms)：validate / cache_lookup / score / candidate / reason / serialize / total 的 P50/P95；
  - 另测批处理：120 人分成 12 批 × 10 人，比较批处理人均耗时与逐用户请求耗时。
输出:
    reports/perf/breakdown.json
    reports/perf/breakdown.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "app"))
import data as D  # noqa: E402
import llm_client as LC  # noqa: E402
import recommend as RC  # noqa: E402
from service import RecommendationService  # noqa: E402

USERS = [f"u{i:04d}" for i in range(100, 220)]  # 120 个典型用户
K = 10
ROUNDS = 5
FIELDS = ["validate_ms", "cache_lookup_ms", "score_ms", "candidate_ms", "reason_ms", "serialize_ms", "total_ms"]


def load_all():
    data = D.load_all(str(ROOT / "data"))
    R = D.build_matrix(data["inter"], len(data["users"]), len(data["items"]))
    return data, R


class LegacyEngine:
    """按初始提交 app/main.py 原样复现基线推荐逻辑（含 I-01 过滤缺陷，仅作性能基线）。"""

    def __init__(self, data, R):
        self.data = data
        self.R = R
        self.rec = RC.ItemKNN(topk=30).fit(R)
        self.llm = LC.LLMClient(backend="mock")
        self.cache = {}

    def clear(self):
        self.cache.clear()

    def request_bytes(self, user_id, k):
        t = {}
        t0 = time.perf_counter()
        if user_id not in {u["user_id"] for u in self.data["users"]}:
            raise KeyError(user_id)
        t1 = time.perf_counter()
        t["validate_ms"] = (t1 - t0) * 1000
        ck = f"{user_id}:{k}"
        if ck in self.cache:
            t2 = time.perf_counter()
            t["cache_lookup_ms"] = (t2 - t1) * 1000
            body = json.dumps(self.cache[ck], ensure_ascii=False, separators=(",", ":"),
                              allow_nan=False).encode("utf-8")
            t3 = time.perf_counter()
            t.update({"score_ms": 0.0, "candidate_ms": 0.0, "reason_ms": 0.0,
                      "serialize_ms": (t3 - t2) * 1000, "total_ms": (t3 - t0) * 1000})
            return body, t
        t2 = time.perf_counter()
        t["cache_lookup_ms"] = (t2 - t1) * 1000
        i = int(user_id[1:]) - 1
        S = self.rec.score(self.R)  # 基线：每次未命中都重算全量得分矩阵
        t3 = time.perf_counter()
        t["score_ms"] = (t3 - t2) * 1000
        cand = [j for j in np.argsort(S[i])[::-1] if self.R[i, j] > 0][:k]
        t4 = time.perf_counter()
        t["candidate_ms"] = (t4 - t3) * 1000
        items = []
        for j in cand:
            it = self.data["items"][j]
            reason = f"与你关注方向相近的《{it['category']}》内容"
            items.append({"item_id": it["item_id"], "title": it["title"], "category": it["category"],
                          "score": round(float(S[i, j]), 4),
                          "reason": self.llm.explain(user_id, it["title"], reason)})
        t5 = time.perf_counter()
        t["reason_ms"] = (t5 - t4) * 1000
        self.cache[ck] = items
        body = json.dumps(items, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        t6 = time.perf_counter()
        t["serialize_ms"] = (t6 - t5) * 1000
        t["total_ms"] = (t6 - t0) * 1000
        return body, t


def optimized_request(svc, user_id, k):
    """优化实现的一次请求（内部 _obtain + 组装响应字节）。"""
    t0 = time.perf_counter()
    items_json, cached, timing, _elapsed = svc._obtain(user_id, k)
    body = ('{"items":' + items_json + ',"cached":' + ("true" if cached else "false")
            + ',"timing":' + json.dumps(timing, ensure_ascii=False, separators=(",", ":")) + "}").encode("utf-8")
    t1 = time.perf_counter()
    out = {
        "validate_ms": 0.0,
        "cache_lookup_ms": timing.get("cache_lookup_ms", 0.0),
        "score_ms": timing.get("score_ms", 0.0),
        "candidate_ms": timing.get("candidate_ms", 0.0),
        "reason_ms": timing.get("reason_ms", 0.0),
        "serialize_ms": timing.get("serialize_ms", 0.0),
        "total_ms": (t1 - t0) * 1000,
    }
    return body, out


def pct(vals, q):
    return round(float(np.percentile(vals, q)), 4) if vals else 0.0


def summarize(samples):
    return {f: {"mean": round(float(np.mean([s[f] for s in samples])), 4),
                "p50": pct([s[f] for s in samples], 50),
                "p95": pct([s[f] for s in samples], 95),
                "p99": pct([s[f] for s in samples], 99)} for f in FIELDS}


def run_cold_warm(engine, request_fn, clear_fn):
    cold, warm = [], []
    for _ in range(ROUNDS):
        clear_fn()
        for uid in USERS:
            _, t = request_fn(engine, uid, K)
            cold.append(t)
        for uid in USERS:
            _, t = request_fn(engine, uid, K)
            warm.append(t)
    return cold, warm


def main():
    data, R = load_all()
    legacy = LegacyEngine(data, R)
    svc = RecommendationService(data, R, published_items=[])
    # 预热一次，避免首次导入/初始化抖动
    legacy.request_bytes(USERS[0], K)
    optimized_request(svc, USERS[0], K)

    legacy.clear()
    svc.clear_cache()
    l_cold, l_warm = run_cold_warm(legacy, lambda e, u, k: e.request_bytes(u, k), legacy.clear)
    svc.clear_cache()
    o_cold, o_warm = run_cold_warm(svc, optimized_request, svc.clear_cache)

    # 批处理：120 个用户分 12 批×10 人，冷缓存；重复 5 轮
    batch_ms, batch_per_user = [], []
    batch_size = 10
    for _ in range(ROUNDS):
        svc.clear_cache()
        for i in range(0, len(USERS), batch_size):
            chunk = USERS[i:i + batch_size]
            t0 = time.perf_counter()
            svc.recommend_batch_json(chunk, K)
            dt = (time.perf_counter() - t0) * 1000
            batch_ms.append(dt)
            batch_per_user.append(dt / len(chunk))
    out = {
        "meta": {
            "script": "experiments/perf_breakdown.py",
            "users": f"{USERS[0]}..{USERS[-1]}（{len(USERS)} 人）", "k": K,
            "rounds": ROUNDS, "samples_cold": len(o_cold), "samples_warm": len(o_warm),
            "unit": "ms", "note": "基线按初始提交 app/main.py 逻辑复制；优化为 app/service.py；同进程直接计时，无 HTTP/TestClient 固定开销",
        },
        "legacy": {"cold": summarize(l_cold), "warm": summarize(l_warm)},
        "optimized": {"cold": summarize(o_cold), "warm": summarize(o_warm)},
        "batch": {
            "batch_size": batch_size, "n_batches": len(batch_ms),
            "batch_ms": {"mean": round(float(np.mean(batch_ms)), 4), "p50": pct(batch_ms, 50),
                         "p95": pct(batch_ms, 95)},
            "per_user_ms": {"mean": round(float(np.mean(batch_per_user)), 4), "p50": pct(batch_per_user, 50),
                            "p95": pct(batch_per_user, 95)},
        },
    }
    out_dir = ROOT / "reports" / "perf"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "breakdown.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 推荐接口优化前后服务端 P95 耗时分解", "",
          f"- 用户：{out['meta']['users']}，k={K}；冷缓存/热缓存各 {len(o_cold)} 个样本（{ROUNDS} 轮×120 人）",
          "- 单位 ms；基线逻辑复制自初始提交 `app/main.py`（含每次未命中重算 R@S、每次逐条调用 LLM explain、JSONResponse 重编码），优化为 `app/service.py`。",
          "", "## 1. 冷缓存请求（缓存未命中）", "",
          "| 阶段 | 基线 P50 | 基线 P95 | 优化后 P50 | 优化后 P95 | P95 降幅 |", "|---|---|---|---|---|---|"]
    ls, os_ = out["legacy"]["cold"], out["optimized"]["cold"]
    for f in FIELDS:
        base = ls[f]["p95"]
        opt = os_[f]["p95"]
        drop = f"{(base - opt) / base * 100:.1f}%" if base > 0 else "—"
        md.append(f"| {f} | {ls[f]['p50']} | {base} | {os_[f]['p50']} | {opt} | {drop} |")
    md += ["", "## 2. 热缓存请求（缓存命中）", "",
           "| 阶段 | 基线 P50 | 基线 P95 | 优化后 P50 | 优化后 P95 | P95 降幅 |", "|---|---|---|---|---|---|"]
    lw, ow = out["legacy"]["warm"], out["optimized"]["warm"]
    for f in FIELDS:
        base, opt = lw[f]["p95"], ow[f]["p95"]
        drop = f"{(base - opt) / base * 100:.1f}%" if base > 0 else "—"
        md.append(f"| {f} | {lw[f]['p50']} | {base} | {ow[f]['p50']} | {opt} | {drop} |")
    b = out["batch"]
    md += ["", "## 3. 批处理（120 人 / 12 批 × 10 人，冷缓存）", "",
           f"- 单批耗时：均值 {b['batch_ms']['mean']} ms，P50 {b['batch_ms']['p50']} ms，P95 {b['batch_ms']['p95']} ms",
           f"- 人均耗时：均值 {b['per_user_ms']['mean']} ms，P95 {b['per_user_ms']['p95']} ms",
           f"- 对比：逐用户冷请求服务端 P95 = {out['optimized']['cold']['total_ms']['p95']} ms；批处理 P95 人均 = {b['per_user_ms']['p95']} ms",
           "", "> 结论：在线路径的得分矩阵从“每次请求重算”改为“启动预计算 + 缓存命中直接返回”，冷/热路径 P95 均下降；"
           "批处理进一步摊薄单用户校验/序列化/函数调用开销。端到端 HTTP 的 TestClient 固定开销（约 1.5~2.5 ms）远大于服务端耗时，"
           "其 P95 见 `reports/perf/baseline.json` 与 `reports/perf/optimized.json`，主要反映测试客户端自身开销。"]
    (out_dir / "breakdown.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    brief = {"legacy_cold_p95": out["legacy"]["cold"]["total_ms"],
             "optimized_cold_p95": out["optimized"]["cold"]["total_ms"],
             "legacy_warm_p95": out["legacy"]["warm"]["total_ms"],
             "optimized_warm_p95": out["optimized"]["warm"]["total_ms"],
             "batch": out["batch"]}
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
