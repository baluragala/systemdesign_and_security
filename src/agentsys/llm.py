"""The OpenAI client, the key lookup and the spend meter.

Every OpenAI call in the lab goes through this module, so every call is
metered, priced and capped in one place. The meter is thread-safe because
Notebook 04 fires many requests at once.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field

from . import config


class SpendLimitExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    model: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    ttft_ms: float | None = None

    @property
    def cost_usd(self) -> float:
        pin, pcached, pout = config.PRICES.get(self.model, config.DEFAULT_PRICE)
        fresh = self.prompt_tokens - self.cached_tokens
        return (fresh * pin + self.cached_tokens * pcached + self.completion_tokens * pout) / 1_000_000


@dataclass
class SpendMeter:
    limit_usd: float = config.SPEND_LIMIT_USD
    calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    spent_usd: float = 0.0
    by_purpose: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check(self):
        if self.spent_usd >= self.limit_usd:
            raise SpendLimitExceeded(
                f"Notebook spend limit ${self.limit_usd:.2f} reached "
                f"(${self.spent_usd:.4f} over {self.calls} calls). "
                "Raise agentsys.METER.limit_usd if you really mean it.")

    def record(self, usage: Usage, purpose: str):
        with self._lock:
            self.calls += 1
            self.prompt_tokens += usage.prompt_tokens
            self.cached_tokens += usage.cached_tokens
            self.completion_tokens += usage.completion_tokens
            self.spent_usd += usage.cost_usd
            p = self.by_purpose.setdefault(purpose, {"calls": 0, "usd": 0.0})
            p["calls"] += 1
            p["usd"] += usage.cost_usd

    def __repr__(self):
        return (f"SpendMeter(calls={self.calls}, tokens={self.prompt_tokens}+{self.completion_tokens} "
                f"({self.cached_tokens} cached), spent=${self.spent_usd:.4f} of ${self.limit_usd:.2f})")


METER = SpendMeter()
_CLIENT = None


def _find_key() -> str | None:
    """Colab Secrets, then the environment. Never printed, never stored in a cell."""
    try:
        from google.colab import userdata  # type: ignore
        key = userdata.get("OPENAI_API_KEY")
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("OPENAI_API_KEY")


def set_client(client):
    """Install a client explicitly (the test suite uses this to install a fake)."""
    global _CLIENT
    _CLIENT = client


def get_client():
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    key = _find_key()
    if not key:
        try:
            import getpass
            key = getpass.getpass("OPENAI_API_KEY (input hidden): ").strip()
        except Exception:
            key = None
    if not key:
        raise RuntimeError(
            "This lab needs an OpenAI API key.\n"
            "  Colab: 🔑 panel → Add new secret → name OPENAI_API_KEY → enable notebook access.\n"
            "  Local: export OPENAI_API_KEY=... before starting Jupyter.")
    from openai import OpenAI
    _CLIENT = OpenAI(api_key=key, max_retries=2, timeout=60)
    return _CLIENT


def check_connection(model: str = config.MODEL) -> str:
    """One tiny call to make sure the key and the model name both work."""
    msg, usage = chat([{"role": "user", "content": "Reply with the single word: ready"}],
                      model=model, max_tokens=5, purpose="setup")
    return f"{model} says {msg['content']!r}  ({usage.prompt_tokens}+{usage.completion_tokens} tokens)"


def _message_to_dict(m) -> dict:
    out = {"role": "assistant", "content": m.content}
    if getattr(m, "tool_calls", None):
        out["tool_calls"] = [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in m.tool_calls
        ]
    return out


def _usage(resp, model, latency, ttft=None) -> Usage:
    u = getattr(resp, "usage", None)
    details = getattr(u, "prompt_tokens_details", None)
    return Usage(model=model,
                 prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
                 cached_tokens=getattr(details, "cached_tokens", 0) or 0,
                 completion_tokens=getattr(u, "completion_tokens", 0) or 0,
                 latency_ms=latency, ttft_ms=ttft)


def chat(messages, *, tools=None, model: str = config.MODEL, temperature=config.TEMPERATURE,
         seed=config.SEED, response_format=None, max_tokens=None, parallel_tool_calls=False,
         purpose="agent"):
    """One chat-completions call. Returns (assistant_message_dict, Usage)."""
    METER.check()
    kwargs = dict(model=model, messages=messages, temperature=temperature)
    if seed is not None:
        kwargs["seed"] = seed
    if tools:
        kwargs["tools"] = tools
        kwargs["parallel_tool_calls"] = parallel_tool_calls
    if response_format:
        kwargs["response_format"] = response_format
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    t0 = time.perf_counter()
    resp = get_client().chat.completions.create(**kwargs)
    usage = _usage(resp, model, (time.perf_counter() - t0) * 1000)
    METER.record(usage, purpose)
    return _message_to_dict(resp.choices[0].message), usage


def stream_chat(messages, *, model: str = config.MODEL, max_tokens=None, on_token=None, purpose="stream"):
    """A streamed call with no tools. Returns (text, Usage) where Usage.ttft_ms is time to first token."""
    METER.check()
    kwargs = dict(model=model, messages=messages, temperature=config.TEMPERATURE, seed=config.SEED,
                  stream=True, stream_options={"include_usage": True})
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    t0 = time.perf_counter()
    ttft, parts, last = None, [], None
    for chunk in get_client().chat.completions.create(**kwargs):
        last = chunk
        if chunk.choices and chunk.choices[0].delta.content:
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            parts.append(chunk.choices[0].delta.content)
            if on_token:
                on_token(chunk.choices[0].delta.content)
    usage = _usage(last, model, (time.perf_counter() - t0) * 1000, ttft)
    METER.record(usage, purpose)
    return "".join(parts), usage


def chat_json(system: str, user: str, *, model: str = config.MODEL, purpose="json",
              temperature=config.TEMPERATURE) -> tuple[dict, Usage]:
    """A chat call that must return a JSON object."""
    msg, usage = chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                      model=model, temperature=temperature,
                      response_format={"type": "json_object"}, purpose=purpose)
    try:
        return json.loads(msg["content"] or "{}"), usage
    except json.JSONDecodeError:
        return {"_unparseable": msg["content"]}, usage


def embed(texts: list[str], *, model: str = config.EMBED_MODEL, purpose="embed") -> list[list[float]]:
    """Embeddings for a list of strings (used by the semantic cache and tool selection)."""
    METER.check()
    t0 = time.perf_counter()
    resp = get_client().embeddings.create(model=model, input=texts)
    u = getattr(resp, "usage", None)
    METER.record(Usage(model=model, prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
                       latency_ms=(time.perf_counter() - t0) * 1000), purpose)
    return [d.embedding for d in resp.data]
