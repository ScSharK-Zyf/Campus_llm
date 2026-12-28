"""审核记录与已发布内容的持久化存储（阶段6新增）。

存储位置默认 `runtime/`（由 APP_RUNTIME_DIR 环境变量或 create_app(runtime_dir=...) 指定）：
  - runtime/audit.jsonl     每次发布审核一行 JSON（追加写）
  - runtime/published.json  审核通过并发布成功的内容列表（覆盖写，原子替换）
仅使用标准库，线程安全；损坏的单行/文件会被安全跳过。
"""
import json
import os
import threading
import time
from pathlib import Path


class Store:
    def __init__(self, runtime_dir):
        self.dir = Path(runtime_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.dir / "audit.jsonl"
        self.published_path = self.dir / "published.json"
        self._lock = threading.RLock()
        self._audit = self._load_audit()
        self._published = self._load_published()

    def _load_audit(self):
        if not self.audit_path.exists():
            return []
        rows = []
        try:
            with open(self.audit_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            rows.append(obj)
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return []
        return rows

    def _load_published(self):
        if not self.published_path.exists():
            return []
        try:
            data = json.loads(self.published_path.read_text(encoding="utf-8"))
            return [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def append_audit(self, record):
        with self._lock:
            rec = dict(record)
            rec.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
            with open(self.audit_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            self._audit.append(rec)
            return rec

    def list_audit(self, limit=20):
        """按时间倒序返回最近 limit 条审核记录。"""
        with self._lock:
            try:
                limit = int(limit)
            except (TypeError, ValueError):
                limit = 20
            if limit <= 0:
                return []
            return [dict(x) for x in self._audit[-limit:][::-1]]

    def add_published(self, title, category, owner_id=None):
        """为审核通过的 normal 内容分配编号并持久化，返回新增内容记录。"""
        with self._lock:
            used = set()
            for it in self._published:
                iid = str(it.get("item_id", ""))
                if iid.startswith("p") and iid[1:].isdigit():
                    used.add(int(iid[1:]))
            n = 1
            while n in used:
                n += 1
            item = {
                "item_id": f"p{n:04d}",
                "title": title,
                "category": category,
                "owner_id": owner_id or "anonymous",
                "created_ts": int(time.time()),
            }
            self._published.append(item)
            tmp = self.published_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._published, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.published_path)
            return dict(item)

    def list_published(self):
        with self._lock:
            return [dict(x) for x in self._published]
