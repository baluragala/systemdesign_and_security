"""Caching layers: tool-result cache, exact LLM-response cache and a semantic cache.

Each cache keeps its own hit/miss counters so the performance notebook can show
what it bought. None of them is safe for everything: the tool cache only takes
tools whose ToolSpec has cache_ttl_s > 0 (reads), and the semantic cache has a
similarity threshold you have to tune against false hits.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time


class _Stats:
    def __init__(self):
        self.hits = self.misses = 0

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "hit_rate": round(self.hit_rate, 2)}


class ToolCache(_Stats):
    """TTL cache for read-only tool results, keyed by (tool, canonical args)."""

    def __init__(self, ttl_override_s: float | None = None):
        super().__init__()
        self.ttl_override_s = ttl_override_s
        self._d: dict[str, tuple[float, object]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key(tool: str, args: dict) -> str:
        return tool + ":" + json.dumps(args, sort_keys=True)

    def get(self, tool: str, args: dict, ttl_s: float):
        ttl = self.ttl_override_s if self.ttl_override_s is not None else ttl_s
        with self._lock:
            hit = self._d.get(self.key(tool, args))
            if hit and time.monotonic() - hit[0] <= ttl:
                self.hits += 1
                return True, hit[1]
            self.misses += 1
            return False, None

    def put(self, tool: str, args: dict, value):
        with self._lock:
            self._d[self.key(tool, args)] = (time.monotonic(), value)

    def __len__(self):
        return len(self._d)


class LLMCache(_Stats):
    """Exact-match cache on the full request (model + messages + tools). Safe, but rarely hits."""

    def __init__(self):
        super().__init__()
        self._d: dict[str, dict] = {}

    @staticmethod
    def key(model, messages, tools) -> str:
        return hashlib.sha256(json.dumps([model, messages, tools], sort_keys=True, default=str).encode()).hexdigest()

    def get(self, model, messages, tools):
        k = self.key(model, messages, tools)
        if k in self._d:
            self.hits += 1
            return self._d[k]
        self.misses += 1
        return None

    def put(self, model, messages, tools, msg):
        self._d[self.key(model, messages, tools)] = msg


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class SemanticCache(_Stats):
    """Answer a new question with a stored answer when the questions are similar enough.

    `embed` is a function list[str] -> list[vector] (default: the OpenAI embeddings API).
    Only suitable for answers that don't depend on who is asking or on live state.
    """

    def __init__(self, threshold: float = 0.90, embed=None):
        super().__init__()
        self.threshold = threshold
        if embed is None:
            from .llm import embed as _embed
            embed = _embed
        self.embed = embed
        self.entries: list[tuple[str, list[float], str]] = []
        self.log: list[dict] = []

    def lookup(self, question: str):
        v = self.embed([question])[0]
        best, score = None, 0.0
        for q, vec, ans in self.entries:
            s = _cos(v, vec)
            if s > score:
                best, score = (q, ans), s
        hit = best is not None and score >= self.threshold
        self.hits += hit
        self.misses += not hit
        self.log.append({"question": question, "nearest": best[0] if best else None,
                         "similarity": round(score, 3), "hit": hit})
        return (best[1] if hit else None), v

    def store(self, question: str, answer: str, vector=None):
        self.entries.append((question, vector or self.embed([question])[0], answer))
