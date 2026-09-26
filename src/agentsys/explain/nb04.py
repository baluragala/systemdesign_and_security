"""Explanations for Notebook 04 (performance engineering). Every sentence is computed from the learner's run."""
from .core import plural, say

__all__ = ["explain_anatomy", "explain_parallel", "explain_fanout", "explain_stream", "explain_tool_cache",
           "explain_semantic", "explain_prompt_cache", "explain_prefetch", "explain_routing", "explain_depth",
           "explain_load", "explain_frontier"]


def _busy(trace, layer):
    df = trace.by_layer()
    row = df[df["layer"] == layer]
    return float(row["busy_ms"].iloc[0]) if len(row) else 0.0


def explain_anatomy(trace):
    llm_ms, tool_ms, total = _busy(trace, "reasoning"), _busy(trace, "tool"), trace.total_ms or 1
    tools = [s for s in trace.spans if s.layer == "tool"]
    slow = max(tools, key=lambda s: s.ms) if tools else None
    lines = [f"End to end: {total:.0f} ms over {plural(trace.llm_calls, 'LLM call')} and "
             f"{plural(len(trace.tool_log), 'tool call')}.",
             f"Model time {llm_ms:.0f} ms ({llm_ms / total:.0%}), tool time {tool_ms:.0f} ms ({tool_ms / total:.0%}); "
             f"the rest is orchestration, context assembly and gateway overhead."]
    if trace.llm_calls:
        lines.append(f"Each LLM call averaged {llm_ms / trace.llm_calls:.0f} ms. Every extra reasoning step adds one "
                     f"of those to the critical path, because the next step can't start until the model decides.")
    if slow:
        lines.append(f"Slowest tool span: {slow.name} at {slow.ms:.0f} ms.")
    bigger = "the model" if llm_ms >= tool_ms else "the tools"
    lines.append(f"So the biggest lever on this request is {bigger}: "
                 + ("fewer or cheaper LLM calls (routing, fewer steps, parallel calls in one turn)."
                    if bigger == "the model" else "overlapping or caching tool calls."))
    say(*lines)


def explain_parallel(seq, par):
    d = seq.total_ms - par.total_ms
    multi = [s for s in par.spans if s.layer == "orchestration" and "in parallel" in s.name]
    lines = [f"Sequential: {seq.total_ms:.0f} ms, {plural(seq.llm_calls, 'LLM call')}. "
             f"Parallel: {par.total_ms:.0f} ms, {plural(par.llm_calls, 'LLM call')}."]
    if multi:
        lines.append(f"The model asked for several tools in one turn ({plural(len(multi), 'parallel dispatch')}), "
                     f"so the gateway ran them concurrently and one reasoning round-trip disappeared.")
    else:
        lines.append("This time the model asked for one tool per turn even with parallel_tool_calls on, so there was "
                     "nothing to overlap. Parallelism is offered, not forced: the model decides whether calls are independent.")
    lines.append(f"Difference: {d:+.0f} ms " + ("saved." if d > 0 else "(no saving on this run; LLM latency noise can "
                                                                     "swamp a small gain, so compare over several runs)."))
    say(*lines)


def explain_fanout(seq_ms, par_ms, n):
    say(f"{n} carrier calls one after another took {seq_ms:.0f} ms; all {n} at once took {par_ms:.0f} ms "
        f"({seq_ms / max(par_ms, 1):.1f}× faster).",
        "Concurrent I/O costs roughly the slowest call, not the sum. That's the whole case for parallel tool calls,",
        "provided the calls are independent (no call needs another's result) and the downstream service can take the burst.")


def explain_stream(usage):
    ttft, total = usage.ttft_ms or 0, usage.latency_ms
    say(f"First token after {ttft:.0f} ms; full answer after {total:.0f} ms "
        f"({usage.completion_tokens} output tokens).",
        f"Streaming doesn't make the model faster: total time is the same. It makes the wait *feel* "
        f"{total / max(ttft, 1):.1f}× shorter, because the customer starts reading at {ttft:.0f} ms.",
        "Stream the final answer only. Tool-calling turns have to finish before the next step can run.")


def explain_tool_cache(df, cache):
    cold, warm = df[df["cache"] == "none"], df[df["cache"] == "shared ToolCache"]
    s = cache.stats()
    lines = [f"Cache hits {s['hits']}, misses {s['misses']} (hit rate {s['hit_rate']:.0%})."]
    if len(cold) and len(warm):
        lines.append(f"Mean latency without cache {cold['latency_ms'].mean():.0f} ms, with cache "
                     f"{warm['latency_ms'].mean():.0f} ms; tool time {cold['tool_ms'].mean():.0f} → "
                     f"{warm['tool_ms'].mean():.0f} ms per conversation.")
    lines.append("Only tool time shrinks: the LLM calls still happen. Caching read tools pays most when the tool is slow "
                 "(the carrier) and many conversations ask about the same thing (a delayed batch, a viral product).")
    lines.append("The TTL is a correctness decision, not a speed one: a 5-minute-old carrier status is fine, a "
                 "5-minute-old refund state is not, which is why write tools have cache_ttl_s = 0.")
    say(*lines)


def explain_semantic(sweep, labelled):
    lines = []
    for _, r in sweep.iterrows():
        lines.append(f"threshold {r['threshold']:.2f}: {int(r['hits'])} hits, {int(r['correct_hits'])} correct, "
                     f"{int(r['false_hits'])} false")
    false = labelled[(~labelled["same_answer"])].sort_values("similarity", ascending=False)
    if len(false):
        f = false.iloc[0]
        lines.append(f"The most dangerous query: {f['question']!r} scored {f['similarity']:.2f} against "
                     f"{f['nearest']!r}, but needs a different answer.")
    safe = sweep[sweep["false_hits"] == 0]
    if len(safe):
        best = safe.sort_values("correct_hits", ascending=False).iloc[0]
        lines.append(f"The lowest-risk threshold here is {best['threshold']:.2f} ({int(best['correct_hits'])} correct hits, "
                     f"no false ones). Tune it on labelled pairs like these, never by eye.")
    else:
        lines.append("Every threshold tried produced a false hit: for these questions a semantic cache is unsafe.")
    say(*lines)


def explain_prompt_cache(df):
    g = df.groupby("prefix")[["prompt_tokens", "cached_tokens", "cost_usd"]].sum()
    lines = []
    for name, r in g.iterrows():
        share = r["cached_tokens"] / r["prompt_tokens"] if r["prompt_tokens"] else 0
        lines.append(f"{name}: {int(r['cached_tokens'])} of {int(r['prompt_tokens'])} prompt tokens served from the "
                     f"provider cache ({share:.0%}), ${r['cost_usd']:.5f}.")
    if "stable" in g.index and g.loc["stable", "cached_tokens"] == 0:
        lines.append("No cache hits even for the stable prefix. Provider caching is best-effort: it needs ≥1024 identical "
                     "leading tokens and a recent identical request. Run the cell again and it usually warms up.")
    lines.append("The only difference between the two is *where* the changing text sits. A timestamp in line 1 changes "
                 "the prefix on every request, so nothing after it can ever be reused.")
    say(*lines)


def explain_prefetch(df):
    lines = []
    for _, r in df.iterrows():
        lines.append(f"{r['config']}: {r['latency_ms']:.0f} ms, {int(r['prefetched'])} prefetched, "
                     f"{int(r['used'])} used, {int(r['wasted'])} wasted.")
    right = df[df["config"] == "prefetch (right guess)"]
    base = df[df["config"] == "no prefetch"]
    if len(right) and len(base):
        d = base["latency_ms"].iloc[0] - right["latency_ms"].iloc[0]
        lines.append(f"A right guess saved {d:.0f} ms: the reads ran while the model was still thinking about "
                     f"its first step, so its tool calls hit the cache.")
    wrong = df[df["config"] == "prefetch (wrong guess)"]
    if len(wrong) and int(wrong["wasted"].iloc[0]) == 0:
        lines.append("On the 'wrong guess' task the model looked the order up anyway, so nothing was wasted this time. "
                     "The guess was only wrong about what the customer needed, not about what the model would call.")
    lines.append("A wrong guess costs calls to the downstream service and nothing else, because speculation is limited "
                 "to cacheable reads. Never speculate a write.")
    say(*lines)


def explain_routing(df):
    g = df.groupby("config").agg(success=("success", "mean"), ms=("latency_ms", "mean"), cost=("cost_usd", "sum"))
    lines = [f"{n}: success {r['success']:.0%}, mean {r['ms']:.0f} ms, total ${r['cost']:.5f}" for n, r in g.iterrows()]
    if len(g) == 2:
        a, b = g.index
        cheaper = g["cost"].idxmin()
        lines.append(f"The cheaper option was {cheaper}.")
        if g["success"].nunique() > 1:
            lines.append(f"Success differed ({g['success'].min():.0%} vs {g['success'].max():.0%}), so the saving has a "
                         "quality price here. Look at which task failed before routing it to the small model.")
        else:
            lines.append("Success was the same, so on these simple lookups the smaller model is pure saving.")
    lines.append("The router is a regex: 0 ms and $0. Routing only pays if the router is much cheaper than the "
                 "difference between the models.")
    say(*lines)


def explain_depth(df):
    g = df.groupby("config").agg(success=("success", "mean"), ms=("latency_ms", "mean"), cost=("cost_usd", "sum"),
                                 llm_calls=("llm_calls", "mean"))
    lines = [f"{n}: success {r['success']:.0%}, {r['llm_calls']:.1f} LLM calls, {r['ms']:.0f} ms, ${r['cost']:.5f}"
             for n, r in g.iterrows()]
    capped = [n for n in g.index if "max_steps" in n]
    if capped and g.loc[capped[0], "success"] < g["success"].max():
        lines.append(f"'{capped[0]}' is cheapest because it stops early, and it fails the tasks that need more steps. "
                     "A step budget is a safety net against loops, not a way to save money.")
    lines.append("More reasoning (a bigger model, more steps) buys quality only where the task needs it. "
                 "Measure per task category before paying for it everywhere.")
    say(*lines)


def explain_load(df):
    lines = []
    for _, r in df.iterrows():
        inflight = r["throughput_rps"] * r["mean_ms"] / 1000 if r["mean_ms"] else 0
        lines.append(f"concurrency {int(r['concurrency'])}: {r['throughput_rps']:.2f} req/s, p50 {r['p50_ms']:.0f} ms, "
                     f"p95 {r['p95_ms']:.0f} ms, {int(r['carrier_429s'])} carrier 429s · Little's law L = λ·W ≈ {inflight:.1f} in flight")
    first, last = df.iloc[0], df.iloc[-1]
    lines.append(f"Throughput went {first['throughput_rps']:.2f} → {last['throughput_rps']:.2f} req/s while p95 went "
                 f"{first['p95_ms']:.0f} → {last['p95_ms']:.0f} ms.")
    if last["carrier_429s"] > 0:
        lines.append("Past the carrier's rate limit, more concurrency buys 429s instead of throughput: the shared "
                     "dependency, not the agent, sets the ceiling.")
    else:
        lines.append("No 429s at these levels. Keep raising concurrency and the carrier's rate limit becomes the ceiling.")
    say(*lines)


def explain_frontier(card):
    best_q = card["success"].max()
    top = card[card["success"] == best_q]
    cheapest = top["cost_per_task"].idxmin()
    fastest = top["p95_ms"].idxmin()
    dominated = []
    for a, ra in card.iterrows():
        for b, rb in card.iterrows():
            if a != b and rb["success"] >= ra["success"] and rb["cost_per_task"] <= ra["cost_per_task"] \
                    and rb["p95_ms"] <= ra["p95_ms"] and (rb["success"], rb["cost_per_task"], rb["p95_ms"]) != \
                    (ra["success"], ra["cost_per_task"], ra["p95_ms"]):
                dominated.append(f"{a} (beaten by {b})")
                break
    lines = [f"Best success on this subset: {best_q:.0%}. Among configs at that level, cheapest is {cheapest}, "
             f"lowest p95 is {fastest}."]
    lines.append("Dominated (another config is at least as good on all three axes): "
                 + (", ".join(dominated) if dominated else "none, so every config is a genuine trade-off."))
    lines.append("There is rarely one winner. Pick the point on the frontier that meets your latency SLO and budget, "
                 "then re-check it on the full benchmark (Notebook 05).")
    say(*lines)
