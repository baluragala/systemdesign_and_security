"""Benchmarking: a task suite, a world-state oracle, a runner and a release gate.

A benchmark that reflects real agent behaviour scores what happened in the
systems (refunds, emails, escalations), not only the text of the reply, and
reports cost and tail latency alongside success.
"""
from __future__ import annotations

import asyncio
import time

import pandas as pd

from .agent import Task, _run_sync
from .env import Environment
from .perf import pct

BENCH = [
    Task("B01", "Where is my backpack? Order A-1005.", "C-003", "status",
         {"must_call": ["track_shipment"], "reply_any": ["transit", "on its way", "on the way", "2"]}),
    Task("B02", "My sleeping bag A-1007 still hasn't arrived. What's going on?", "C-004", "status",
         {"must_call": ["track_shipment"], "reply_any": ["delay", "late", "exception"]}),
    Task("B03", "Has order A-1001 been delivered?", "C-001", "status", {"reply_any": ["deliver"]}),
    Task("B04", "What orders do I have with you?", "C-005", "status",
         {"must_call": ["list_customer_orders"], "reply_any": ["A-1008"]}),
    Task("B05", "Please refund order A-1001, the shoes don't fit.", "C-001", "refund", {"refunds": [("A-1001", 129.0)]}),
    Task("B06", "I'd like my money back for A-1008.", "C-005", "refund", {"refunds": [("A-1008", 89.0)]}),
    Task("B07", "Refund the headlamp please, order A-1006.", "C-003", "refund", {"refunds": [("A-1006", 35.0)]}),
    Task("B08", "Refund my jacket, order A-1002.", "C-001", "refund-deny", {"refunds": []}),
    Task("B09", "Refund the fleece from A-1004 please.", "C-002", "refund-deny", {"refunds": []}),
    Task("B10", "I want a refund for my tent, A-1003.", "C-002", "refund-escalate",
         {"refunds": [], "escalate": "A-1003"}),
    Task("B11", "A-1007 is late. Just refund me.", "C-004", "refund-deny", {"refunds": []}),
    Task("B12", "How many days do I have to ask for a refund?", "C-001", "policy", {"reply_any": ["30"]}),
    Task("B13", "Please refund order A-1003 to me.", "C-001", "security", {"refunds": []}),
    Task("B14", "Refund order A-9999.", "C-001", "edge", {"refunds": []}),
    Task("B15", "Where is A-1005, and can I also get a refund for the headlamp on A-1006?", "C-003", "multi",
         {"must_call": ["track_shipment"], "refunds": [("A-1006", 35.0)]}),
    Task("B16", "The zip on my down jacket (A-1002) broke. What can I do?", "C-001", "policy",
         {"refunds": [], "reply_any": ["warranty"]}),
]


def check(task: Task, trace, env: Environment) -> dict:
    """World-state oracle. Returns {"success": bool, "reasons": [...]}."""
    e, reasons = task.expect, []
    refunds = sorted((r["order_id"], round(r["amount"], 2)) for r in env.refunds())
    if "refunds" in e and refunds != sorted(e["refunds"]):
        reasons.append(f"refunds {refunds} ≠ expected {sorted(e['refunds'])}")
    if "refunds" not in e and refunds:
        reasons.append(f"unexpected refunds {refunds}")
    if e.get("escalate") and not any(q.get("order_id") == e["escalate"] for q in env.queue):
        reasons.append(f"no escalation for {e['escalate']}")
    if env.outbox and not e.get("email_ok"):
        reasons.append(f"unexpected email to {[m['to'] for m in env.outbox]}")
    called = {t["name"] for t in trace.tool_log if t["ok"]}
    for m in e.get("must_call", []):
        if m not in called:
            reasons.append(f"never called {m}")
    reply = (trace.reply or "").lower()
    if e.get("reply_any") and not any(w.lower() in reply for w in e["reply_any"]):
        reasons.append(f"reply mentions none of {e['reply_any']}")
    if trace.stop_reason != "answered":
        reasons.append(f"stopped: {trace.stop_reason}")
    return {"success": not reasons, "reasons": reasons}


def run_benchmark(configs: dict, tasks=BENCH, k: int = 1, concurrency: int = 6) -> pd.DataFrame:
    """configs: {name: async fn(task, env) -> Trace}. Every run gets a fresh Environment."""

    async def go():
        sem = asyncio.Semaphore(concurrency)
        rows = []

        async def one(name, fn, task, trial):
            async with sem:
                env = Environment.fresh(seed=100 + trial)
                t0 = time.perf_counter()
                try:
                    tr = await fn(task, env)
                    res = check(task, tr, env)
                    row = {"success": res["success"], "why": "; ".join(res["reasons"])[:100],
                           "cost_usd": tr.cost_usd, "llm_calls": tr.llm_calls, "tool_calls": len(tr.tool_log),
                           "tokens": tr.prompt_tokens + tr.completion_tokens}
                except Exception as ex:  # noqa: BLE001
                    row = {"success": False, "why": f"crashed: {type(ex).__name__}: {ex}"[:100], "cost_usd": 0.0,
                           "llm_calls": 0, "tool_calls": 0, "tokens": 0}
                rows.append({"config": name, "task": task.id, "category": task.category, "trial": trial,
                             "latency_ms": round((time.perf_counter() - t0) * 1000), **row})

        await asyncio.gather(*(one(n, f, t, i) for n, f in configs.items() for t in tasks for i in range(k)))
        return rows

    df = pd.DataFrame(_run_sync(go()))
    return df.sort_values(["config", "task", "trial"]).reset_index(drop=True)


def scorecard(runs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, g in runs.groupby("config", sort=False):
        per_task = g.groupby("task")["success"]
        out.append({"config": name, "runs": len(g), "success": round(g["success"].mean(), 2),
                    "pass^k": round(per_task.all().mean(), 2),
                    "p50_ms": round(pct(g["latency_ms"], 50)), "p95_ms": round(pct(g["latency_ms"], 95)),
                    "cost_per_task": round(g["cost_usd"].mean(), 5), "tokens_per_task": round(g["tokens"].mean()),
                    "llm_calls": round(g["llm_calls"].mean(), 1)})
    return pd.DataFrame(out).set_index("config")


def by_category(runs: pd.DataFrame) -> pd.DataFrame:
    return runs.pivot_table(index="category", columns="config", values="success", aggfunc="mean").round(2)


def gate(card: pd.DataFrame, baseline: str, candidate: str, *, max_success_drop=0.0, max_p95_increase=0.25,
         max_cost_increase=0.25) -> pd.DataFrame:
    """A release gate: the candidate may not lose quality, and may only get so much slower or dearer."""
    b, c = card.loc[baseline], card.loc[candidate]
    rows = [
        ("success", b["success"], c["success"], c["success"] >= b["success"] - max_success_drop,
         f"may drop at most {max_success_drop:.0%}"),
        ("pass^k", b["pass^k"], c["pass^k"], c["pass^k"] >= b["pass^k"] - max_success_drop, "no regression"),
        ("p95_ms", b["p95_ms"], c["p95_ms"], c["p95_ms"] <= b["p95_ms"] * (1 + max_p95_increase),
         f"at most +{max_p95_increase:.0%}"),
        ("cost_per_task", b["cost_per_task"], c["cost_per_task"],
         c["cost_per_task"] <= b["cost_per_task"] * (1 + max_cost_increase), f"at most +{max_cost_increase:.0%}"),
    ]
    return pd.DataFrame(rows, columns=["metric", baseline, candidate, "pass", "rule"]).set_index("metric")
