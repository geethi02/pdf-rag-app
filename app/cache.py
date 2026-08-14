"""A tiny thread-safe LRU + TTL cache for answers.

Repeated questions are common in demos and evaluation runs; caching turns a
~2 second LLM round-trip into a sub-millisecond lookup and saves API quota.
Keys are normalised so "What is RAG?" and "  what is rag " share an entry.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from typing import Any

from app.config import get_settings

_lock = threading.Lock()
_store: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
_stats = {"hits": 0, "misses": 0}


def make_key(question: str, top_k: int) -> str:
    normalised = re.sub(r"\s+", " ", question.strip().lower())
    return f"{top_k}::{normalised}"


def get(key: str) -> Any | None:
    s = get_settings()
    if not s.cache_enabled:
        return None
    with _lock:
        entry = _store.get(key)
        if entry is None:
            _stats["misses"] += 1
            return None
        expires_at, value = entry
        if expires_at < time.time():
            _store.pop(key, None)
            _stats["misses"] += 1
            return None
        _store.move_to_end(key)
        _stats["hits"] += 1
        return value


def set(key: str, value: Any) -> None:  # noqa: A001 - mirrors dict API on purpose
    s = get_settings()
    if not s.cache_enabled:
        return
    with _lock:
        _store[key] = (time.time() + s.cache_ttl_seconds, value)
        _store.move_to_end(key)
        while len(_store) > s.cache_max_size:
            _store.popitem(last=False)  # evict least recently used


def clear() -> int:
    with _lock:
        n = len(_store)
        _store.clear()
        return n


def stats() -> dict:
    with _lock:
        total = _stats["hits"] + _stats["misses"]
        return {
            "entries": len(_store),
            "hits": _stats["hits"],
            "misses": _stats["misses"],
            "hit_rate": round(_stats["hits"] / total, 3) if total else 0.0,
        }
