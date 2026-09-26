"""Explanations for Notebook 01 (system architecture)."""
from .core import plural, say

__all__ = ["explain_layers", "explain_service_calls", "explain_architectures", "explain_design"]


def explain_layers(trace):
    """Which layer spent the time in this run, read from the learner's own trace."""
    df = trace.by_layer()
    if df.empty or not trace.total_ms:
        say("This trace has no timed spans, so there is nothing to attribute.")
        return
    busy = dict(zip(df["layer"], df["busy_ms"]))
    top = max(busy, key=busy.get)
    llm_ms, tool_ms = busy.get("reasoning", 0), busy.get("tool", 0)
    lines = [f"End to end: {trace.total_ms:.0f} ms. The busiest layer was '{top}' ({busy[top]} ms, "
             f"{busy[top] / trace.total_ms:.0%} of the wall clock).",
             f"Reasoning (model calls): {llm_ms} ms over {plural(trace.llm_calls, 'call')}. "
             f"Tools (the environment): {tool_ms} ms over {plural(len(trace.tool_log), 'call')}."]
    small = [k for k in ("context", "gateway", "orchestration", "cache") if k in busy]
    if small:
        lines.append("Context assembly, the gateway and orchestration are code: together "
                     f"{sum(busy[k] for k in small)} ms. They matter for correctness and security, not speed.")
    if llm_ms > tool_ms:
        lines.append("The model dominated. Fewer model round-trips (parallel tool calls, a workflow, a smaller model) "
                     "are the levers here: Notebook 04.")
    else:
        lines.append("The environment dominated. Slow services are the levers here: caching, parallel calls and "
                     "prefetching: Notebook 04.")
    lines.append(f"Every tool call cost a model round-trip too: {trace.llm_calls} model calls for "
                 f"{len(trace.tool_log)} tool calls (one extra to write the reply).")
    say(*lines)


def explain_service_calls(env):
    """Summarise env.calls: which backend services the run touched and how long each took."""
    if not env.calls:
        say("No service calls were recorded in this environment.")
        return
    per = {}
    for c in env.calls:
        per.setdefault(c.service, []).append(c.latency_ms)
    parts = [f"{s}: {plural(len(v), 'call')}, {sum(v):.0f} ms" for s, v in sorted(per.items(), key=lambda x: -sum(x[1]))]
    slow = max(env.calls, key=lambda c: c.latency_ms)
    say("The environment layer, as the services saw it: " + "; ".join(parts) + ".",
        f"Slowest single call: {slow.service}.{slow.op} at {slow.latency_ms:.0f} ms.",
        "A tool is not a service: track_shipment called the Orders API *and* the Carrier API. "
        "The registry hides that fan-out from the model, but the latency is still yours.")


def explain_architectures(table):
    """Compare the orchestration patterns row by row (a DataFrame indexed by pattern)."""
    if table.empty:
        say("No rows to compare.")
        return
    cheapest = table["cost_usd"].idxmin()
    fastest = table["latency_ms"].idxmin()
    most = table["llm_calls"].idxmax()
    lines = [f"Cheapest: {cheapest} (${table.loc[cheapest, 'cost_usd']:.5f}). Fastest: {fastest} "
             f"({table.loc[fastest, 'latency_ms']:.0f} ms). Most model calls: {most} ({table.loc[most, 'llm_calls']})."]
    if "refunded" in table.columns:
        ok = [i for i in table.index if table.loc[i, "refunded"]]
        lines.append(f"Did the refund actually happen in the payments ledger? {', '.join(ok) or 'none of them'}.")
        if len(ok) < len(table):
            lines.append("A pattern that is cheaper but wrong is not cheaper. Correctness is checked in the world, "
                         "not in the reply (Notebook 05).")
    lines.append("Same tools, same environment, same model. Only the architecture changed: who decides the next "
                 "step, the model or your code.")
    say(*lines)


LAYER_NAMES = {"interface", "orchestration", "context", "reasoning", "gateway", "tools", "memory", "environment",
               "observability", "security", "evaluation"}


def explain_design(design: dict):
    """Check a whiteboard design: which layers were filled in and which were left empty."""
    if not isinstance(design, dict) or not design:
        say("design is empty: fill in the dict in the exercise cell first.")
        return
    filled = {k for k, v in design.items() if v}
    unknown = sorted(set(design) - LAYER_NAMES)
    missing = sorted(LAYER_NAMES - filled)
    lines = [f"You placed components in {plural(len(filled & LAYER_NAMES), 'layer')}."]
    if unknown:
        lines.append(f"Not a layer name used here: {unknown}. Use one of {sorted(LAYER_NAMES)}.")
    if missing:
        lines.append(f"Still empty: {missing}. Ask of each: does this system need it? If yes, what goes there?")
    if not design.get("interface") or not any("event" in str(x).lower() for x in design.get("interface", [])):
        lines.append("Hint: this feature is started by an event (shipment.delayed), not by a chat message. "
                     "What sits in the interface layer then?")
    if not design.get("security"):
        lines.append("Hint: the agent sends e-mail on its own. Who may it e-mail, and who checks?")
    say(*lines)
