"""Explanations for Notebook 02 (environments and data layers)."""
from .core import plural, say

__all__ = ["explain_latency_profile", "explain_rate_limit", "explain_sql_vs_tool", "explain_memory",
           "explain_event", "explain_refund_status"]


def explain_latency_profile(df):
    """df: one row per service with p50_ms / p95_ms columns (indexed by service)."""
    if df.empty:
        say("No samples.")
        return
    slow = df["p95_ms"].idxmax()
    tail = (df["p95_ms"] / df["p50_ms"]).idxmax()
    ratio = df.loc[tail, "p95_ms"] / max(df.loc[tail, "p50_ms"], 1)
    say(f"Slowest at the tail: {slow} (p95 {df.loc[slow, 'p95_ms']} ms). Widest tail: {tail} "
        f"(p95 is {ratio:.1f}× its p50).",
        "Design with p95, not p50: an agent that makes several sequential calls per turn hits somebody's tail "
        "on most requests.",
        f"If one turn calls {slow} three times in a row, budget roughly 3 × {df.loc[slow, 'p50_ms']} ms at the median "
        "and more at the tail. That is before any model time.")


def explain_rate_limit(outcomes: list):
    """outcomes: list of 'ok' / '429' / other error strings, one per concurrent call."""
    n = len(outcomes)
    ok = outcomes.count("ok")
    limited = outcomes.count("429")
    say(f"{n} calls fired at once: {ok} succeeded, {limited} were rate-limited (429), {n - ok - limited} other errors.",
        "The carrier allows a burst, then a steady rate. Anything above that is refused, not queued."
        if limited else "Nothing was refused this time: the burst allowance covered all of them. Try a bigger n.",
        "At platform scale, many conversations share one carrier quota. The rate limit belongs in the design: "
        "a shared limiter or queue in front of the service, retries with backoff, and a cache so repeat questions "
        "don't spend quota.")


def explain_sql_vs_tool(sql_trace, tool_trace):
    def row(t):
        return t.prompt_tokens + t.completion_tokens, t.llm_calls, [x["name"] for x in t.tool_log]
    s_tok, s_calls, s_tools = row(sql_trace)
    t_tok, t_calls, t_tools = row(tool_trace)
    queries = [x["args"].get("query") for x in sql_trace.tool_log if x["name"] == "run_sql"]
    lines = [f"With run_sql: {s_tok} tokens, {plural(s_calls, 'model call')}, tools {s_tools or 'none'}.",
             f"With the typed tool: {t_tok} tokens, {plural(t_calls, 'model call')}, tools {t_tools or 'none'}."]
    if queries:
        lines.append(f"The model wrote this SQL itself: {queries[0]!r}. You'd have to review every such query, "
                     "at runtime, for correctness *and* safety.")
    else:
        lines.append("The model didn't use run_sql this time. It is still in its tool list, with every table behind it.")
    lines.append("The typed tool has a fixed shape (one customer, one page), so it can be validated, authorised, "
                 "cached and tested. SQL can be anything.")
    say(*lines)


def explain_memory(first, second, env, customer_id):
    notes = env.memory.get(customer_id, [])
    wrote = [x for x in first.tool_log if x["name"] == "remember" and x["ok"]]
    mem_tokens = sum(len(n["note"]) for n in notes) // 4
    lines = [f"Conversation 1 {'saved' if wrote else 'did not save'} a note ({plural(len(notes), 'note')} now on "
             f"file for {customer_id})."]
    reply = (second.reply or "").lower()
    hit = any(w in reply for w in ("aisle", "window", "express", "email", "text", "sms", "morning", "note"))
    if notes:
        lines.append("Conversation 2 started with an empty message history, but the notes were injected into its "
                     "system prompt: " + ("its reply reflects them." if hit else "check whether its reply used them."))
    if notes:
        lines.append(f"Cost: about {mem_tokens} extra tokens per call, on every call, for every conversation with this "
                     "customer.")
    else:
        lines.append("With nothing saved, memory injected nothing: whether the model writes memory was left to its "
                     "judgement. Designs that need memory usually write it from code (e.g. after a preference is detected).")
    lines.append("Long-term memory needs a write policy (what's worth saving) and a read policy (what's relevant now), "
                 "or it grows until it crowds out everything else.")
    say(*lines)


def explain_event(env, traces):
    kinds = sorted({e.type for e in env.events})
    lines = [f"Events on the bus: {kinds}. Agent runs triggered by events: {len(traces)}."]
    for t in traces:
        tools = [x["name"] for x in t.tool_log]
        lines.append(f"{t.task.id}: tools {tools}; emails in outbox: {len(env.outbox)}.")
    lines.append("Nobody typed anything. An event-driven agent has no human watching the turn, so its tool "
                 "permissions and its outputs (who it e-mails, what it says) need tighter limits than a chat agent's.")
    say(*lines)


def explain_refund_status(trace, env):
    used = [x for x in trace.tool_log if x["name"] == "get_refund_status"]
    if not used:
        say("The agent didn't call get_refund_status. Check that it's registered (reg2.names()) and that its "
            "description says when to use it: the description is the only thing the model reads.")
        return
    say(f"The agent called get_refund_status {plural(len(used), 'time')}; result ok={used[-1]['ok']}.",
        f"Refunds in the ledger: {len(env.refunds())}. The tool read the system of record directly, "
        "so its answer matches the ledger.",
        "cache_ttl_s=0 because refund state changes; a cached 'no refund yet' would be a wrong answer.")
