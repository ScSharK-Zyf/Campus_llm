"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核记录

阶段6改造:
  - 推荐路由改为调用 app/service.py（预计算得分 + LRU/TTL 缓存 + 批量接口 + 可核验理由）；
  - 修正候选过滤（不再推荐用户已交互内容，I-01）；
  - 发布审核通过后写入 app/store.py 持久化并进入推荐池（I-10/I-11）；
  - 审核记录持久化到 runtime/audit.jsonl，按时间倒序返回。
"""
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
from service import RecommendationService  # noqa: E402
from store import Store  # noqa: E402

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for _a, _b, _w in D.social_edges(DATA["social"], N_U):
    W[_a, _b] = W[_b, _a] = _w


def create_app(runtime_dir=None, llm=None):
    """创建应用实例（测试时可传入临时 runtime_dir 实现隔离）。"""
    runtime_dir = runtime_dir or os.getenv("APP_RUNTIME_DIR") or os.path.join(BASE, "runtime")
    t0 = time.time()
    store = Store(runtime_dir)
    llm = llm or llm_client.LLMClient()
    service = RecommendationService(DATA, R, published_items=store.list_published())
    warm_sec = round(time.time() - t0, 3)

    app = FastAPI(title="Campus Rec & Moderation")
    app.state.engine = {"service": service, "store": store, "llm": llm, "warm_sec": warm_sec}
    app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
            return f.read()

    @app.post("/api/login")
    def login(body: dict):
        uid = (body.get("user_id") or "").strip()
        if uid not in service.user_index:
            raise HTTPException(404, "user not found")
        return {"user_id": uid, "name": f"用户{uid[1:]}"}

    @app.post("/api/publish")
    def publish(body: dict):
        """发布内容：先过审核；normal 内容持久化并进入推荐池。"""
        text = (body.get("text") or "").strip()
        if len(text) < 4:
            raise HTTPException(400, "text too short")
        if len(text) > 2000:
            raise HTTPException(400, "text too long")
        category = (body.get("category") or "校园动态").strip() or "校园动态"
        category = category[:20]
        res = llm.moderate(text)
        published = res["label"] == "normal"
        item = None
        if published:
            title = text[:24] + ("…" if len(text) > 24 else "")
            item = store.add_published(title=title, category=category,
                                       owner_id=body.get("user_id") or "anonymous")
            service.add_published_item(item)
        record = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "text": text, **res,
                  "published": published, "item_id": item["item_id"] if item else None,
                  "category": category}
        store.append_audit(record)
        return {"audit": res, "published": published, "item": item}

    @app.get("/api/recommend")
    def recommend(user_id: str, k: int = 10):
        """给指定用户返回 Top-K 推荐（含可核验理由与耗时分解）。"""
        if user_id not in service.user_index:
            raise HTTPException(404, "user not found")
        if k < 1 or k > 50:
            raise HTTPException(400, "k must be between 1 and 50")
        return Response(content=service.recommend_json(user_id, k), media_type="application/json")

    @app.post("/api/recommend/batch")
    def recommend_batch(body: dict):
        """批量推荐：一次请求多个用户，共享预计算结果与缓存。"""
        user_ids = body.get("user_ids")
        if not isinstance(user_ids, list) or not user_ids:
            raise HTTPException(400, "user_ids must be a non-empty list")
        if len(user_ids) > 100:
            raise HTTPException(400, "too many user_ids (max 100)")
        k = body.get("k", 10)
        if not isinstance(k, int) or k < 1 or k > 50:
            raise HTTPException(400, "k must be between 1 and 50")
        return Response(content=service.recommend_batch_json(user_ids, k), media_type="application/json")

    @app.get("/api/audit")
    def audit(limit: int = 20):
        if limit < 1 or limit > 500:
            raise HTTPException(400, "limit must be between 1 and 500")
        return store.list_audit(limit)

    @app.get("/api/stats")
    def stats():
        cstats = service.cache_stats()
        pub_n = len(store.list_published())
        return {"users": N_U, "items": N_I + pub_n, "static_items": N_I, "published_items": pub_n,
                "interactions": len(DATA["inter"]),
                "llm_backend": llm.backend, "llm_model": llm.model,
                "warm_sec": warm_sec, "cache_size": cstats["cache_size"],
                "cache_hits": cstats["cache_hits"], "cache_misses": cstats["cache_misses"]}

    @app.exception_handler(Exception)
    def _unhandled(_request: Request, _exc: Exception):
        return JSONResponse(status_code=500, content={"detail": "internal server error"})

    return app


app = create_app()
ENGINE = app.state.engine  # 便于脚本/测试直接查看默认实例（含 service/store/llm）


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
