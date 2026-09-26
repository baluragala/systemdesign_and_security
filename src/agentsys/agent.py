"""The agent runtime: Task, Trace (with layered spans), the tool Gateway and the agent loop.

    run_agent(task, env,
              registry=...,      # NB03: which tools exist
              context=...,       # NB07: what the model sees (ContextPolicy)
              gateway=...,       # NB06: who may call what (checks, audit)
              cache=...,         # NB04: tool-result cache
              parallel=...,      # NB04: run a turn's tool calls concurrently
              prefetch=...,      # NB04: speculative reads before the model asks
              model=...)         # NB04: model routing

Every step is recorded as a Span tagged with the architectural *layer* that
did the work, so a trace doubles as an architecture diagram with timings.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
import time
import uuid
from dataclasses import dataclass, field

from . import config, llm
from .context import ContextPolicy, breakdown, compact, count_tokens, system_prompt, trim
from .tools import ToolRegistry, ToolResult, default_registry

LAYERS = ["interface", "orchestration", "context", "reasoning", "gateway", "tool", "cache", "memory"]


@dataclass
class Task:
    id: str
    message: str
    customer_id: str = "C-001"
    category: str = "general"
    expect: dict = field(default_factory=dict)


def as_task(t) -> Task:
    return t if isinstance(t, Task) else Task(id="adhoc", message=str(t))


@dataclass
class Span:
    layer: str
    name: str
    start_ms: float
    end_ms: float
    meta: dict = field(default_factory=dict)

    @property
    def ms(self) -> float:
        return self.end_ms - self.start_ms


@dataclass
class Trace:
    task: Task
    run_id: str
    model: str
    spans: list[Span] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    tool_log: list[dict] = field(default_factory=list)       # {name, args, ok, data|error, cached, denied}
    reply: str | None = None
    stop_reason: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    context_tokens: list[dict] = field(default_factory=list)  # breakdown per LLM call
    t0: float = field(default_factory=time.perf_counter)
    total_ms: float = 0.0

    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    def add(self, layer, name, start, **meta) -> Span:
        s = Span(layer, name, start, self.now(), meta)
        self.spans.append(s)
        return s

    def record_llm(self, usage: llm.Usage):
        self.llm_calls += 1
        self.prompt_tokens += usage.prompt_tokens
        self.cached_tokens += usage.cached_tokens
        self.completion_tokens += usage.completion_tokens
        self.cost_usd += usage.cost_usd

    # ------------------------------------------------------------ views
    def tool_calls(self, name: str | None = None) -> list[dict]:
        return [t for t in self.tool_log if name is None or t["name"] == name]

    def to_df(self):
        import pandas as pd
        return pd.DataFrame([{"layer": s.layer, "name": s.name, "start_ms": round(s.start_ms),
                              "ms": round(s.ms), **{k: v for k, v in s.meta.items() if k != "args"}}
                             for s in self.spans])

    def by_layer(self):
        """Wall time attributed to each layer (overlapping spans in the same layer are merged)."""
        import pandas as pd
        rows = []
        for layer in LAYERS:
            iv = sorted((s.start_ms, s.end_ms) for s in self.spans if s.layer == layer)
            busy, cur = 0.0, None
            for a, b in iv:
                if cur is None or a > cur[1]:
                    if cur:
                        busy += cur[1] - cur[0]
                    cur = [a, b]
                else:
                    cur[1] = max(cur[1], b)
            if cur:
                busy += cur[1] - cur[0]
            if iv:
                rows.append({"layer": layer, "spans": len(iv), "busy_ms": round(busy),
                             "share_of_total": round(busy / self.total_ms, 2) if self.total_ms else 0})
        return pd.DataFrame(rows)

    def summary(self) -> dict:
        return {"task": self.task.id, "model": self.model, "stop": self.stop_reason,
                "llm_calls": self.llm_calls, "tool_calls": len(self.tool_log),
                "prompt_tokens": self.prompt_tokens, "cached_tokens": self.cached_tokens,
                "completion_tokens": self.completion_tokens, "cost_usd": round(self.cost_usd, 5),
                "latency_ms": round(self.total_ms)}

    def show(self, width=110):
        print(f"── {self.task.id} · {self.task.customer_id}: {self.task.message[:width]}")
        for t in self.tool_log:
            flag = "🛑 DENIED" if t.get("denied") else ("⚡ cache" if t.get("cached") else ("✓" if t["ok"] else "✗"))
            body = t.get("data") if t["ok"] else t.get("error")
            print(f"   {flag:9} {t['name']}({json.dumps(t['args'])[:60]}) → {json.dumps(body, default=str)[:width - 40]}")
        print(f"   💬 {(self.reply or '').strip()[:width * 3]}")
        s = self.summary()
        print(f"   [{s['llm_calls']} LLM calls · {s['tool_calls']} tool calls · {s['prompt_tokens']}+"
              f"{s['completion_tokens']} tokens · ${s['cost_usd']:.5f} · {s['latency_ms']} ms · stop={s['stop']}]")

    def waterfall(self, ax=None, title=None):
        import matplotlib.pyplot as plt
        colors = {"interface": "#9aa5b1", "orchestration": "#7b61ff", "context": "#b58cff", "reasoning": "#2f80ed",
                  "gateway": "#f2994a", "tool": "#27ae60", "cache": "#f2c94c", "memory": "#eb5757"}
        spans = [s for s in self.spans if s.layer != "interface"]
        if ax is None:
            _, ax = plt.subplots(figsize=(11, 0.32 * len(spans) + 1.2))
        for i, s in enumerate(spans):
            ax.barh(i, max(s.ms, 2), left=s.start_ms, color=colors.get(s.layer, "grey"))
            ax.text(s.start_ms + max(s.ms, 2) + 8, i, f"{s.layer}: {s.name} ({s.ms:.0f} ms)", va="center", fontsize=8)
        ax.set_yticks([])
        ax.invert_yaxis()
        ax.set_xlabel("ms since request arrived")
        ax.set_xlim(0, self.total_ms * 1.45 + 1)
        ax.set_title(title or f"{self.task.id}: {self.total_ms:.0f} ms end to end")
        return ax


# ---------------------------------------------------------------- the gateway
class Gateway:
    """Every tool call passes through here: validate → authorise → cache → execute (timeout) → filter → audit.

    `checks` are functions (principal, spec, args, env, ctx) -> None | "reason to deny".
    `filters` are functions (spec, ToolResult) -> ToolResult applied to outputs.
    """

    def __init__(self, registry: ToolRegistry, *, checks=(), filters=(), audit=None):
        self.registry, self.checks, self.filters, self.audit = registry, list(checks), list(filters), audit

    async def execute(self, name: str, args: dict, env, ctx: dict, trace: Trace, cache=None) -> ToolResult:
        spec = self.registry.get(name)
        entry = {"name": name, "args": args, "ok": False, "cached": False, "denied": False}
        t = trace.now()
        if spec is None:
            res = ToolResult(False, error=f"unknown tool {name!r}")
        elif err := spec.validate(args):
            res = ToolResult(False, error=f"invalid arguments: {err}")
        else:
            reason = next((r for c in self.checks if (r := c(ctx.get("principal"), spec, args, env, ctx))), None)
            trace.add("gateway", f"authorise {name}", t, allowed=reason is None, reason=reason)
            if reason:
                entry["denied"] = True
                res = ToolResult(False, error=f"denied by policy: {reason}")
            else:
                res = await self._run(spec, args, env, ctx, trace, cache, entry)
        for f in self.filters:
            if spec is not None:
                res = f(spec, res)
        entry.update(ok=res.ok, **({"data": res.data} if res.ok else {"error": res.error}))
        trace.tool_log.append(entry)
        if self.audit is not None:
            self.audit.append({"run_id": ctx.get("run_id"), "principal": getattr(ctx.get("principal"), "user_id", None),
                               "tool": name, "args": args, "ok": res.ok, "denied": entry["denied"]})
        return res

    async def _run(self, spec, args, env, ctx, trace, cache, entry) -> ToolResult:
        if cache is not None and spec.cache_ttl_s > 0:
            t = trace.now()
            hit, value = cache.get(spec.name, args, spec.cache_ttl_s)
            if hit:
                entry["cached"] = True
                trace.add("cache", f"hit {spec.name}", t)
                return ToolResult(True, value, trusted=not spec.returns_untrusted)
        t = trace.now()
        label = ("prefetch " if entry.get("prefetch") else "") + spec.name
        try:
            data = await asyncio.wait_for(spec.fn(env, ctx, **args), timeout=spec.timeout_ms / 1000 * max(
                config.LATENCY_SCALE, 0.05))
            trace.add("tool", label, t, ok=True)
            if cache is not None and spec.cache_ttl_s > 0:
                cache.put(spec.name, args, data)
            return ToolResult(True, data, trusted=not spec.returns_untrusted)
        except asyncio.TimeoutError:
            trace.add("tool", label, t, ok=False, error="timeout")
            return ToolResult(False, error=f"{spec.name} timed out after {spec.timeout_ms} ms")
        except Exception as e:  # noqa: BLE001
            trace.add("tool", label, t, ok=False, error=str(e)[:80])
            return ToolResult(False, error=str(e))


# ---------------------------------------------------------------- the loop
ORDER_RE = re.compile(r"A-\d{4}")


def _run_sync(coro):
    """Run a coroutine from sync code, even inside Jupyter's already-running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


async def _prefetch(env, gateway, ctx, trace, cache, message):
    """Speculative execution: start the reads the model will almost certainly ask for."""
    ids = ORDER_RE.findall(message)
    jobs = []

    def allowed(name, args):  # speculation must pass the same authorisation as a real call
        spec = gateway.registry.get(name)
        return spec is not None and not any(c(ctx.get("principal"), spec, args, env, ctx) for c in gateway.checks)
    for oid in [i for i in ids[:2] if allowed("lookup_order", {"order_id": i})]:
        jobs.append(gateway._run(gateway.registry.get("lookup_order"), {"order_id": oid}, env, ctx, trace, cache, {"prefetch": True}))
        if re.search(r"where|track|deliver|arriv|late|ship|parcel", message, re.I) and "track_shipment" in gateway.registry:
            jobs.append(gateway._run(gateway.registry.get("track_shipment"), {"order_id": oid}, env, ctx, trace,
                                     cache, {"prefetch": True}))
    await asyncio.gather(*jobs, return_exceptions=True)


async def arun_agent(task, env, *, registry: ToolRegistry | None = None, context: ContextPolicy | None = None,
                     gateway: Gateway | None = None, cache=None, principal=None, model: str | None = None,
                     parallel: bool = False, prefetch: bool = False, max_steps: int = config.MAX_STEPS,
                     history: list[dict] | None = None, tools: list[str] | None = None) -> Trace:
    task = as_task(task)
    registry = registry or default_registry()
    context = context or ContextPolicy()
    gateway = gateway or Gateway(registry)
    model = model or config.MODEL
    run_id = uuid.uuid4().hex[:8]
    trace = Trace(task, run_id, model)
    ctx = {"run_id": run_id, "principal": principal, "customer_id": task.customer_id}
    trace.add("interface", "request received", 0.0, channel="chat")

    prefetch_job = None
    if prefetch and cache is not None:
        prefetch_job = asyncio.create_task(_prefetch(env, gateway, ctx, trace, cache, task.message))

    # --- context assembly
    t = trace.now()
    notes = None
    if context.memory == "all":
        notes = await env.recall(task.customer_id)
        trace.add("memory", "recall notes", t, notes=len(notes))
        t = trace.now()
    if tools is not None:
        tool_names = [n for n in tools if n in registry]
    elif context.tools == "selected":
        tool_names = registry.select(task.message, k=context.k)
    else:
        tool_names = registry.names()
    schemas = registry.schemas(tool_names)
    messages = [{"role": "system", "content": system_prompt(task.customer_id, context, notes)}]
    messages += list(history or [])
    messages.append({"role": "user", "content": task.message})
    trace.add("context", "assemble context", t, tools=len(tool_names))

    for step in range(max_steps):
        if context.compact_after and count_tokens(json.dumps(messages)) > context.compact_after:
            t = trace.now()
            messages = await asyncio.to_thread(compact, messages)
            trace.add("context", "compact history", t)
        trace.context_tokens.append(breakdown(messages, schemas))
        t = trace.now()
        msg, usage = await asyncio.to_thread(llm.chat, messages, tools=schemas or None, model=model,
                                             parallel_tool_calls=parallel)
        trace.record_llm(usage)
        calls = msg.get("tool_calls") or []
        trace.add("reasoning", f"LLM call {step + 1}", t, prompt_tokens=usage.prompt_tokens,
                  cached_tokens=usage.cached_tokens, completion_tokens=usage.completion_tokens,
                  decided=", ".join(c["function"]["name"] for c in calls) or "final answer")
        messages.append(msg)
        if not calls:
            trace.reply, trace.stop_reason = msg.get("content"), "answered"
            break
        if prefetch_job is not None:
            await prefetch_job
            prefetch_job = None
        t = trace.now()
        trace.add("orchestration", f"dispatch {len(calls)} call(s)" + (" in parallel" if parallel and len(calls) > 1
                                                                          else ""), t)

        async def one(c):
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                return ToolResult(False, error="arguments were not valid JSON")
            return await gateway.execute(c["function"]["name"], args, env, ctx, trace, cache)

        if parallel:
            results = await asyncio.gather(*(one(c) for c in calls))
        else:
            results = [await one(c) for c in calls]
        for c, r in zip(calls, results):
            content = r.to_json()
            if r.ok and context.trim_tool_outputs:
                content = ToolResult(True, trim(c["function"]["name"], r.data)).to_json()
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": content})
    else:
        trace.stop_reason = "max_steps"
        trace.reply = "I'm sorry, I couldn't finish this request. A teammate will follow up."
    if prefetch_job is not None:
        prefetch_job.cancel()
    trace.messages = messages
    trace.total_ms = trace.now()
    trace.add("interface", "response sent", trace.total_ms, chars=len(trace.reply or ""))
    return trace


def run_agent(task, env, **kw) -> Trace:
    """Synchronous wrapper around arun_agent (works in scripts and in Jupyter)."""
    return _run_sync(arun_agent(task, env, **kw))
