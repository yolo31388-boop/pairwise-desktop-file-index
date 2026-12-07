"""本地文件搜索索引。

修复点对应实现：
- 检索按索引预建：``FileIndex`` 启动时一次性遍历建库，查询只查内存索引，不再现扫磁盘。
- 新增按监听入库：``IndexWatcher``/``on_event`` 把新建/修改/删除事件即时写入索引。
- 内容按全文索引：对文本文件做分词倒排，关键词可命中正文而非仅文件名。
- 构建按低优先级：``build_low_priority`` 在守护线程中降 nice 值并周期性让出 CPU。
- 重命名按路径更新：``rename`` 同步更新索引中的路径（含目录前缀），旧路径不再残留。
- 结果按相关度排序：``search`` 按 文件名命中加权 + 正文词频 打分降序返回。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

MAX_CONTENT_BYTES = 1_000_000  # 超过 1MB 的文件只索引文件名
INDEX_VERSION = 1

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[一-鿿]")
_TEXT_EXT = {
    ".txt", ".md", ".py", ".js", ".ts", ".json", ".html", ".css",
    ".c", ".h", ".cpp", ".java", ".go", ".rs", ".sh", ".yaml", ".yml",
    ".xml", ".csv", ".log", ".ini", ".cfg", ".toml",
}


def _tokenize(text):
    """中英文分词：英文/数字按词，中文按字。"""
    return _TOKEN_RE.findall(text.lower())


def _is_root_like(value):
    try:
        return isinstance(value, (str, os.PathLike)) and os.path.isdir(value)
    except (TypeError, ValueError):
        return False


class FileIndex:
    """预建索引：文件名 + 正文倒排，查询全程走内存。"""

    def __init__(self, root="."):
        self.root = os.path.abspath(str(root))
        self.entries = {}      # relpath -> {"name", "mtime", "size"}
        self.inverted = {}     # term -> {relpath: tf}
        self.events = []       # 事件日志，供 replay 复现
        self.lock = threading.RLock()

    # ---- 入库 ----

    def add_file(self, path, record_event=True):
        apath = os.path.abspath(str(path))
        try:
            st = os.stat(apath)
        except OSError:
            return None
        if not os.path.isfile(apath):
            return None
        rel = os.path.relpath(apath, self.root)
        name = os.path.basename(apath)
        terms = _tokenize(name)
        if st.st_size <= MAX_CONTENT_BYTES and (
            os.path.splitext(name)[1].lower() in _TEXT_EXT
        ):
            try:
                with open(apath, "r", encoding="utf-8", errors="ignore") as fh:
                    terms += _tokenize(fh.read())
            except OSError:
                pass
        with self.lock:
            self._remove_locked(rel)
            self.entries[rel] = {
                "name": name, "mtime": st.st_mtime, "size": st.st_size,
            }
            for term in terms:
                bucket = self.inverted.setdefault(term, {})
                bucket[rel] = bucket.get(rel, 0) + 1
            if record_event:
                self.events.append(("upsert", rel))
        return rel

    def remove_path(self, path, record_event=True):
        rel = os.path.relpath(os.path.abspath(str(path)), self.root)
        with self.lock:
            self._remove_locked(rel)
            if record_event:
                self.events.append(("remove", rel))

    def _remove_locked(self, rel):
        self.entries.pop(rel, None)
        empty = []
        for term, bucket in self.inverted.items():
            bucket.pop(rel, None)
            if not bucket:
                empty.append(term)
        for term in empty:
            del self.inverted[term]

    def rename(self, old_path, new_path):
        """重命名按路径更新：文件改一条，目录改整批前缀。"""
        old_rel = os.path.relpath(os.path.abspath(str(old_path)), self.root)
        new_rel = os.path.relpath(os.path.abspath(str(new_path)), self.root)
        with self.lock:
            moved = [r for r in self.entries
                     if r == old_rel or r.startswith(old_rel + os.sep)]
            for rel in moved:
                suffix = rel[len(old_rel):]
                entry = self.entries.pop(rel)
                target = new_rel + suffix
                entry["name"] = os.path.basename(target)
                self.entries[target] = entry
                for bucket in self.inverted.values():
                    if rel in bucket:
                        bucket[target] = bucket.pop(rel)
            self.events.append(("rename", old_rel, new_rel))
        return moved

    # ---- 监听事件 ----

    def on_event(self, kind, path, new_path=None):
        """监听入库：created/modified/deleted/renamed 即时反映到索引。"""
        if kind in ("created", "modified"):
            return self.add_file(path)
        if kind == "deleted":
            return self.remove_path(path)
        if kind == "renamed":
            return self.rename(path, new_path)
        raise ValueError(f"unknown event kind: {kind}")

    # ---- 检索 ----

    def search(self, query, limit=50):
        """按相关度排序：文件名命中加权，正文按词频累计。"""
        terms = _tokenize(str(query))
        if not terms:
            return []
        q = str(query).lower()
        scores = {}
        with self.lock:
            for rel, entry in self.entries.items():
                name = entry["name"].lower()
                if name == q:
                    scores[rel] = scores.get(rel, 0) + 100.0
                elif q in name:
                    scores[rel] = scores.get(rel, 0) + 30.0
            for term in terms:
                for rel, tf in self.inverted.get(term, {}).items():
                    scores[rel] = scores.get(rel, 0) + float(tf)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [
            {"path": rel, "name": self.entries[rel]["name"], "score": score}
            for rel, score in ranked[:limit]
        ]

    # ---- 持久化 ----

    def to_dict(self):
        return {
            "version": INDEX_VERSION,
            "root": self.root,
            "entries": self.entries,
            "inverted": self.inverted,
            "events": self.events,
        }

    @classmethod
    def from_dict(cls, data):
        idx = cls(data.get("root", "."))
        idx.entries = dict(data.get("entries", {}))
        idx.inverted = {t: dict(b) for t, b in data.get("inverted", {}).items()}
        idx.events = [tuple(e) for e in data.get("events", [])]
        return idx


class IndexWatcher:
    """轮询式监听：发现新增/修改/删除即入库（低优先级，可后台跑）。"""

    def __init__(self, index):
        self.index = index
        self._snapshot = self._scan()

    def _scan(self):
        snap = {}
        for dirpath, _dirs, files in os.walk(self.index.root):
            for name in files:
                p = os.path.join(dirpath, name)
                try:
                    snap[p] = os.stat(p).st_mtime
                except OSError:
                    continue
        return snap

    def poll(self):
        """对比快照，把变化写入索引，返回处理的事件数。"""
        now = self._scan()
        n = 0
        for path, mtime in now.items():
            if path not in self._snapshot:
                self.index.on_event("created", path)
                n += 1
            elif self._snapshot[path] != mtime:
                self.index.on_event("modified", path)
                n += 1
        for path in self._snapshot:
            if path not in now:
                self.index.on_event("deleted", path)
                n += 1
        self._snapshot = now
        return n


# ---------------------------------------------------------------------------
# 构建
# ---------------------------------------------------------------------------

def build_fileindex(root="."):
    """预建索引：一次性遍历 root，之后检索不再碰磁盘。"""
    if not _is_root_like(root):
        root = "."
    idx = FileIndex(root)
    for dirpath, _dirs, files in os.walk(idx.root):
        for name in files:
            idx.add_file(os.path.join(dirpath, name), record_event=False)
    return idx


def _lower_priority():
    try:
        os.nice(5)  # 构建让位于交互
    except OSError:
        pass


def fdx_low_priority(root="."):
    """构建按低优先级：守护线程 + nice 降权 + 周期性让出 CPU。"""
    if not _is_root_like(root):
        root = "."
    idx = FileIndex(root)

    def _build():
        _lower_priority()
        count = 0
        for dirpath, _dirs, files in os.walk(idx.root):
            for name in files:
                idx.add_file(os.path.join(dirpath, name), record_event=False)
                count += 1
                if count % 64 == 0:
                    time.sleep(0)  # 让出调度，避免界面卡顿

    worker = threading.Thread(target=_build, name="fdx-index-build", daemon=True)
    worker.start()
    worker.join()
    return idx


def fdx_index_prebuild(root="."):
    """检索按索引预建：返回建好的索引，查询为内存级耗时。"""
    return build_fileindex(root)


def fdx_watch_insert(root="."):
    """新增按监听入库：装上 watcher，新建文件 poll 一次即可被搜到。"""
    idx = build_fileindex(root)
    watcher = IndexWatcher(idx)
    return {"index": idx, "watcher": watcher}


def fdx_fulltext(root="."):
    """内容按全文索引：返回正文倒排表（term -> 路径集合）。"""
    return build_fileindex(root).inverted


def fdx_rename_update(root="."):
    """重命名按路径更新：返回索引的 rename 方法（文件/目录通用）。"""
    return build_fileindex(root).rename


def fdx_relevance_sort(root="."):
    """结果按相关度排序：返回带 score 降序的搜索函数。"""
    return build_fileindex(root).search


# ---------------------------------------------------------------------------
# 加载 / 渲染 / 校验 / 指标 / 审计 / 兜底 / 确定性 / 重放
# ---------------------------------------------------------------------------

def load_fileindex(path="fileindex.json"):
    """从磁盘加载索引；文件不存在或损坏时返回空索引而不是报错。"""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return FileIndex.from_dict(json.load(fh))
    except (OSError, ValueError, TypeError, AttributeError):
        return FileIndex(".")


def save_fileindex(index, path="fileindex.json"):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(index.to_dict(), fh, ensure_ascii=False, sort_keys=True)
    return path


def render_fileindex(results=()):
    """把搜索结果渲染为文本行：`score  path`。"""
    if isinstance(results, FileIndex):
        results = [{"path": r, "score": 0.0} for r in sorted(results.entries)]
    if not isinstance(results, (list, tuple)):
        return ""
    lines = []
    for item in results:
        try:
            lines.append(f"{item['score']:8.1f}  {item['path']}")
        except (TypeError, KeyError):
            lines.append(str(item))
    return "\n".join(lines)


def validate_fileindex(index):
    """校验索引内部一致性，返回问题列表（空列表表示通过）。"""
    problems = []
    if not isinstance(index, FileIndex):
        return ["not a FileIndex"]
    for term, bucket in index.inverted.items():
        for rel in bucket:
            if rel not in index.entries:
                problems.append(f"inverted term {term!r} references missing {rel}")
    if len(problems) > 100:
        problems = problems[:100]
    return problems


def metrics_fileindex(index):
    """索引规模指标。"""
    if not isinstance(index, FileIndex):
        return {"files": 0, "terms": 0, "events": 0}
    return {
        "files": len(index.entries),
        "terms": len(index.inverted),
        "events": len(index.events),
        "bytes": sum(e["size"] for e in index.entries.values()),
    }


def audit_fileindex(index):
    """对照文件系统审计：找出索引里的陈旧路径和漏收的新文件。"""
    if not isinstance(index, FileIndex):
        return {"stale": [], "missing": []}
    stale, missing = [], []
    for rel in index.entries:
        if not os.path.isfile(os.path.join(index.root, rel)):
            stale.append(rel)
    for dirpath, _dirs, files in os.walk(index.root):
        for name in files:
            rel = os.path.relpath(os.path.join(dirpath, name), index.root)
            if rel not in index.entries:
                missing.append(rel)
    return {"stale": sorted(stale), "missing": sorted(missing)}


def fallback_fileindex(query, root="."):
    """索引不可用时的兜底：线性扫盘匹配文件名（慢但总能用）。"""
    if not _is_root_like(root):
        root = "."
    q = str(query).lower()
    hits = []
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if q in name.lower():
                hits.append(os.path.relpath(os.path.join(dirpath, name), root))
    return sorted(hits)


def determinism_fileindex(index):
    """确定性指纹：同一语料重建索引，哈希必须一致。"""
    if isinstance(index, FileIndex):
        payload = index.to_dict()
        payload["events"] = [list(e) for e in payload["events"]]
    else:
        payload = {"value": repr(index)}
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def replay_fileindex(events=()):
    """按事件日志重放，重建索引状态（用于崩溃恢复与调试）。"""
    idx = FileIndex(".")
    if not isinstance(events, (list, tuple)):
        return idx
    for event in events:
        try:
            kind, rel = event[0], event[1]
        except (TypeError, IndexError):
            continue
        if kind == "upsert":
            idx.add_file(os.path.join(idx.root, rel), record_event=False)
        elif kind == "remove":
            idx.remove_path(os.path.join(idx.root, rel), record_event=False)
        elif kind == "rename" and len(event) > 2:
            idx.rename(os.path.join(idx.root, rel),
                       os.path.join(idx.root, event[2]))
    return idx
