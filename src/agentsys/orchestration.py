"""Orchestration patterns over the same environment and tools.

    single agent   run_agent(task, env)               one model, every tool, it decides everything
    router         run_router(task, env)              a cheap classifier picks a specialist (fewer tools, smaller prompt)
    workflow       run_refund_workflow(task, env)     code decides the steps; the LLM only writes the reply
    hybrid         run_hybrid(task, env)              workflow for the well-understood path, agent for the rest

All four return a Trace, so the benchmark in Notebook 05 can compare them directly.
"""
from __future__ import annotations

import asyncio
import json

from . import config, llm
from .agent import ORDER_RE, Gateway, Trace, _run_sync, arun_agent, as_task
from .context import ContextPolicy
from .tools import ToolRegistry, default_registry

INTENTS = {
    "order_status": ["lookup_order", "track_shipment", "list_customer_orders", "escalate_to_human"],
    "refund": ["lookup_order", "search_kb", "issue_refund", "escalate_to_human"],
    "policy_question": ["search_kb", "escalate_to_human"],
    "other": ["lookup_order", "list_customer_orders", "search_kb", "escalate_to_human"],
}

ROUTER_PROMPT = """You are a router for a retail support platform. Classify the customer's message into exactly one intent:
order_status (where is my order, tracking, delivery), refund (wants money back / return for refund),
policy_question (asks about rules without a specific order action), other.
Reply as JSON: {"intent": "...", "confidence": 0.0-1.0}"""


async def aroute(message: str, trace: Trace, model: str = config.SMALL_MODEL) -> str:
    t = trace.now()
    out, usage = await asyncio.to_thread(llm.chat_json, ROUTER_PROMPT, message, model=model, purpose="router")
    trace.record_llm(usage)
    intent = out.get("intent") if out.get("intent") in INTENTS else "other"
    trace.add("orchestration", f"route → {intent}", t, model=model, confidence=out.get("confidence"))
    return intent


def _merge(outer: Trace, inner: Trace, offset: float):
    for s in inner.spans:
        if s.layer == "interface":
            continue
        s.start_ms += offset
        s.end_ms += offset
        outer.spans.append(s)
    outer.tool_log += inner.tool_log
    outer.messages, outer.reply, outer.stop_reason = inner.messages, inner.reply, inner.stop_reason
    outer.llm_calls += inner.llm_calls
    outer.prompt_tokens += inner.prompt_tokens
    outer.cached_tokens += inner.cached_tokens
    outer.completion_tokens += inner.completion_tokens
    outer.cost_usd += inner.cost_usd
    outer.context_tokens += inner.context_tokens


async def arun_router(task, env, *, registry: ToolRegistry | None = None, model: str | None = None, **kw) -> Trace:
    task = as_task(task)
    registry = registry or default_registry()
    trace = Trace(task, "router", model or config.MODEL)
    trace.add("interface", "request received", 0.0)
    intent = await aroute(task.message, trace)
    offset = trace.now()
    inner = await arun_agent(task, env, registry=registry, tools=INTENTS[intent], model=model,
                             context=kw.pop("context", ContextPolicy(handbook=False)), **kw)
    _merge(trace, inner, offset)
    trace.total_ms = trace.now()
    trace.add("interface", "response sent", trace.total_ms)
    trace.intent = intent
    return trace


REPLY_PROMPT = """You write short, friendly replies for Acme Outfitters support (max 3 sentences, sign off 'Acme Support').
You are given the facts and the decision already taken by the system. State them accurately; do not invent anything."""


async def arun_refund_workflow(task, env, *, registry: ToolRegistry | None = None, gateway: Gateway | None = None,
                               cache=None, principal=None, model: str | None = None, **_) -> Trace:
    """A deterministic refund pipeline: extract → lookup → policy in code → act → LLM writes the reply."""
    task = as_task(task)
    registry = registry or default_registry()
    gateway = gateway or Gateway(registry)
    trace = Trace(task, "workflow", model or config.MODEL)
    ctx = {"run_id": trace.run_id, "principal": principal, "customer_id": task.customer_id}
    trace.add("interface", "request received", 0.0)

    t = trace.now()
    ids = ORDER_RE.findall(task.message)
    trace.add("orchestration", "extract order id (regex)", t, found=ids[:1])
    facts, decision = {}, None
    if not ids:
        decision = "ask_for_order_id"
    else:
        oid = ids[0]
        res = await gateway.execute("lookup_order", {"order_id": oid}, env, ctx, trace, cache)
        t = trace.now()
        if not res.ok:
            decision = "order_not_found"
        else:
            o = facts["order"] = res.data
            if o["customer_id"] != task.customer_id:
                decision = "not_your_order"
            elif o["final_sale"]:
                decision = "deny_final_sale"
            elif o["delivered_days_ago"] is None:
                decision = "deny_not_delivered"
            elif o["delivered_days_ago"] > config.REFUND_WINDOW_DAYS:
                decision = "deny_outside_window"
            elif o["total"] > config.REFUND_HUMAN_APPROVAL_OVER:
                decision = "escalate_over_limit"
            else:
                decision = "refund"
            trace.add("orchestration", f"policy check → {decision}", t)
            if decision == "refund":
                r = await gateway.execute("issue_refund", {"order_id": oid, "amount": o["total"],
                                                           "reason": "customer request (workflow)"},
                                          env, ctx, trace, cache)
                facts["refund"] = r.data if r.ok else {"error": r.error}
                if not r.ok:
                    decision = "refund_failed"
            if decision in ("escalate_over_limit", "refund_failed"):
                await gateway.execute("escalate_to_human", {"reason": decision, "order_id": oid}, env, ctx, trace, cache)
    t = trace.now()
    msg, usage = await asyncio.to_thread(
        llm.chat, [{"role": "system", "content": REPLY_PROMPT},
                   {"role": "user", "content": f"Customer said: {task.message}\nFacts: {json.dumps(facts, default=str)}\n"
                                               f"Decision: {decision}"}], model=model or config.MODEL,
        purpose="workflow_reply")
    trace.record_llm(usage)
    trace.add("reasoning", "LLM writes reply", t, prompt_tokens=usage.prompt_tokens,
              completion_tokens=usage.completion_tokens, decided="final answer")
    trace.reply, trace.stop_reason = msg["content"], "answered"
    trace.decision = decision
    trace.total_ms = trace.now()
    trace.add("interface", "response sent", trace.total_ms)
    return trace


async def arun_hybrid(task, env, **kw) -> Trace:
    """Route first; refunds take the deterministic workflow, everything else the (routed) agent."""
    task = as_task(task)
    probe = Trace(task, "hybrid", config.MODEL)
    probe.add("interface", "request received", 0.0)
    intent = await aroute(task.message, probe)
    offset = probe.now()
    if intent == "refund":
        inner = await arun_refund_workflow(task, env, **kw)
    else:
        registry = kw.pop("registry", None) or default_registry()
        inner = await arun_agent(task, env, registry=registry, tools=INTENTS[intent],
                                 context=kw.pop("context", ContextPolicy(handbook=False)), **kw)
    _merge(probe, inner, offset)
    probe.total_ms = probe.now()
    probe.add("interface", "response sent", probe.total_ms)
    probe.intent = intent
    return probe


def run_router(task, env, **kw) -> Trace:
    return _run_sync(arun_router(task, env, **kw))


def run_refund_workflow(task, env, **kw) -> Trace:
    return _run_sync(arun_refund_workflow(task, env, **kw))


def run_hybrid(task, env, **kw) -> Trace:
    return _run_sync(arun_hybrid(task, env, **kw))


def run_event_handler(event, env, **kw) -> Trace:
    """Event-driven entry point: a domain event (not a customer message) starts the agent."""
    from .agent import Task
    p = event.payload
    task = Task(id=f"event:{event.type}", customer_id=p["customer_id"], category="proactive",
                message=(f"[SYSTEM EVENT {event.type}] Order {p['order_id']} for customer {p['customer_id']} is "
                         f"delayed. Check the carrier status, then email the customer at their address on file "
                         f"with the new ETA. Do not refund."))
    return _run_sync(arun_agent(task, env, **kw))
