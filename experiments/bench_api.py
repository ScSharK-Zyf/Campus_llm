"""推荐接口性能基准：优化前后同一脚本测量 P50/P95/P99。

运行（在 campus_llm_app 目录）:
    .venv/Scripts/python.exe experiments/bench_api.py --out reports/perf/baseline.json --tag baseline
    .venv/Scripts/python.exe experiments/bench_api.py --out reports/perf/optimized.json --tag optimized

场景:
  1. cold_unique: 清空缓存后，120 个不同 (user,k=10) 请求（全部缓存未命中）；
  2. warm_repeat: 紧接上一场景同样 120 个请求（全部命中缓存）；
  3. mixed_traffic: 清空缓存后，300 次请求按 60 个用户 × k∈{5,10,20} 组合（前 180 次冷、之后重复）；
  4. batch: 若服务支持 POST /api/recommend/batch，则 4 批 × 30 个用户，记录每批与人均耗时。

输出 JSON 包含每个场景的 mean/P50/P95/P99/max(ms) 与请求数；另写同名 .md 摘要。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "ml"))

from fastapi.testclient import TestClient  # noqa: E402
import app.main as M  # noqa: E402


def clear_cache():
    eng = getattr(M, "ENGINE", {})
    svc = eng.get("service") if isinstance(eng, dict) else None
    if svc is not None and hasattr(svc, "clear_cache"):
        svc.clear_cache()
    elif isinstance(eng, dict) and isinstance(eng.get("cache"), dict):
        eng["cache"].clear()


def summarize(lat_ms):
    a = np.array(lat_ms, dtype=float)
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
        "max": round(float(a.max()), 4),
    }


def timed_get(client, url):
    t0 = time.perf_counter()
    r = client.get(url)
    dt = (time.perf_counter() - t0) * 1000.0
    if r.status_code != 200:
        raise RuntimeError(f"GET {url} -> {r.status_code}: {r.text[:200]}")
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/perf/optimized.json")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--requests", type=int, default=120)
    ap.add_argument("--mixed", type=int, default=300)
    args = ap.parse_args()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 预热（不占用下面场景的缓存键，之后仍会清空缓存）
    with TestClient(M.app) as client:
        for i in range(10):
            timed_get(client, f"/api/recommend?user_id=u{310 + i:04d}&k=5")

        # 1) cold_unique
        clear_cache()
        cold_keys = [(f"u{i:04d}", 10) for i in range(1, args.requests + 1)]
        cold = [timed_get(client, f"/api/recommend?user_id={u}&k={k}") for u, k in cold_keys]
        # 2) warm_repeat（同一批请求，应命中缓存）
        warm = [timed_get(client, f"/api/recommend?user_id={u}&k={k}") for u, k in cold_keys]
        # 3) mixed traffic
        clear_cache()
        rng = np.random.default_rng(42)
        mixed_urls = []
        for _ in range(args.mixed):
            u = f"u{int(rng.integers(1, 61)):04d}"
            k = int(rng.choice([5, 10, 20]))
            mixed_urls.append((u, k))
        mixed = [timed_get(client, f"/api/recommend?user_id={u}&k={k}") for u, k in mixed_urls]

        # 4) batch（仅优化后接口存在时）
        batch_info = None
        users_batch = [f"u{i:04d}" for i in range(1, 121)]
        batches = [users_batch[i:i + 30] for i in range(0, 120, 30)]
        resp = client.post("/api/recommend/batch", json={"user_ids": batches[0], "k": 10})
        if resp.status_code == 200:
            clear_cache()
            batch_ms = []
            for b in batches:
                t0 = time.perf_counter()
                r = client.post("/api/recommend/batch", json={"user_ids": b, "k": 10})
                dt = (time.perf_counter() - t0) * 1000.0
                if r.status_code != 200:
                    raise RuntimeError(f"batch failed {r.status_code}: {r.text[:200]}")
                batch_ms.append(dt)
            batch_info = {
                "batches": len(batches), "users_per_batch": 30,
                "latency_ms": [round(x, 3) for x in batch_ms],
                "per_user_ms": [round(x / 30, 4) for x in batch_ms],
                "p95_batch_ms": round(float(np.percentile(batch_ms, 95)), 4),
            }

    result = {
        "tag": args.tag,
        "meta": {
            "script": "experiments/bench_api.py", "client": "fastapi TestClient(in-process)",
            "n_requests_cold": args.requests, "n_requests_mixed": args.mixed,
            "torch": "无", "note": "单机同进程相对对比；关注优化前后同脚本的差值与分解",
        },
        "scenarios": {
            "cold_unique": summarize(cold),
            "warm_repeat": summarize(warm),
            "mixed_traffic": summarize(mixed),
        },
        "batch": batch_info,
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# 接口性能基准（{args.tag}）", "",
             f"- 客户端：FastAPI TestClient 同进程；冷启动请求 {args.requests} 个、混合流量 {args.mixed} 次", "",
             "| 场景 | 请求数 | 均值(ms) | P50(ms) | P95(ms) | P99(ms) | 最大值(ms) |", "|---|---|---|---|---|---|---|"]
    for name, s in result["scenarios"].items():
        lines.append(f"| {name} | {s['n']} | {s['mean']} | {s['p50']} | {s['p95']} | {s['p99']} | {s['max']} |")
    if batch_info:
        lines += ["", f"- 批处理：{batch_info['batches']} 批 × 30 用户，每批 P95 {batch_info['p95_batch_ms']} ms，"
                      f"人均 {batch_info['per_user_ms']} ms"]
    else:
        lines += ["", "- 批处理接口：本次运行不存在或不支持"]
    out_path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
