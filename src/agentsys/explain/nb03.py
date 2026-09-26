"""Explanations for Notebook 03: tooling and orchestration."""
from __future__ import annotations

from .core import plural, say


def explain_registry(reg):
    df = reg.describe()
    writes = df[df["side_effect"] != "read"]["tool"].tolist()
    cached = df[df["cache_ttl_s"] > 0]["tool"].tolist()
    untrusted = df[df["untrusted_output"]]["tool"].tolist()
    owners = df["owner"].nunique()
    say(f"The registry holds {plural(len(df), 'tool')} owned by {plural(owners, 'team')}.",
        f"{len(writes)} have side effects ({', '.join(writes)}): these are the ones that need authorisation, "
        "idempotency and audit, and must never be cached.",
        f"{len(cached)} are cacheable reads ({', '.join(cached)}); the TTL is part of the contract, set by the owner "
        "who knows how fresh the data must be.",
        f"{len(untrusted)} return text the platform doesn't control ({', '.join(untrusted) or 'none'}). "
        "Their output is data, never instructions (Notebook 06 attacks exactly this).")


def explain_validation(df):
    rejected = df[~df["ok"]]
    accepted = df[df["ok"]]
    say(f"{len(rejected)} of {len(df)} calls were rejected by the gateway before any service was touched; "
        f"{len(accepted)} went through.")
    for _, r in rejected.iterrows():
        say(f"  ✗ {r['call']}: {r['result']}")
    say("A rejected call comes back to the model as an error it can read and correct on the next step, "
        "instead of a malformed request reaching the Orders API or the payments provider.")


def explain_tool_growth(tok):
    first, last = tok.iloc[0], tok.iloc[-1]
    per_tool = (last["schema_tokens"] - first["schema_tokens"]) / max(1, last["tools"] - first["tools"])
    say(f"Going from {first['tools']} to {last['tools']} tools grows the schemas from {first['schema_tokens']} to "
        f"{last['schema_tokens']} tokens, about {per_tool:.0f} tokens per extra tool.",
        "Those tokens are sent on every LLM call of every conversation, whether or not the tools are relevant.")


def explain_selection(df):
    g = df.groupby("tools")
    tok = g["prompt_tokens"].mean()
    cost = g["cost_usd"].mean()
    ok = g["success"].mean()
    names = list(tok.index)
    if len(names) == 2:
        big, small = sorted(names, key=lambda n: -tok[n])
        say(f"'{small}' sent {tok[small]:.0f} prompt tokens per task on average vs {tok[big]:.0f} for '{big}' "
            f"({1 - tok[small] / tok[big]:.0%} fewer); cost per task ${cost[small]:.5f} vs ${cost[big]:.5f}.")
        say(f"Success: {ok[small]:.0%} with '{small}' vs {ok[big]:.0%} with '{big}'.")
        if ok[small] < ok[big]:
            misses = df[(df["tools"] == small) & (~df["success"])]
            say("Selection cost you quality here: a needed tool wasn't offered, or the model chose differently. "
                f"Failed task(s): {', '.join(misses['task'])}. Read 'offered' vs 'called' for that row: "
                "selection recall matters more than selection precision.")
        else:
            say("No quality lost on these tasks, so the saved tokens are free. Keep checking that on the full benchmark "
                "(Notebook 05): a selector that drops a needed tool fails silently.")


def explain_patterns(df):
    piv = df.pivot_table(index="task", columns="pattern", values="success", aggfunc="mean")
    rates = df.groupby("pattern")["success"].mean().sort_values(ascending=False)
    say("Success by pattern: " + ", ".join(f"{p} {r:.0%}" for p, r in rates.items()) + ".")
    for task, row in piv.iterrows():
        failed = [p for p, v in row.items() if v == 0]
        if failed:
            why = df[(df["task"] == task) & (~df["success"])][["pattern", "why"]]
            for _, r in why.iterrows():
                say(f"  ❌ {task} · {r['pattern']}: {r['why'] or 'see trace'}")
    wf = df[(df["pattern"] == "workflow") & (df["category"] == "multi")]
    if len(wf):
        r = wf.iloc[0]
        say(f"Multi-intent ticket {r['task']}: the workflow took decision '{r['decision']}'. It extracts one order ID and "
            "runs one procedure, so the second request in the message is " +
            ("handled only by luck." if r["success"] else "dropped. That's the price of determinism."))
    routed = df[df["route"].notna()]
    if len(routed):
        say("Routes chosen: " + ", ".join(f"{r.task}→{r.route}" for r in routed[routed["pattern"] == "router"].itertuples())
            + ". A wrong route means the specialist lacks the tool it needs; the router is now a component you must test.")


def explain_pattern_costs(summary):
    cheapest = summary["cost_usd"].idxmin()
    fastest = summary["latency_ms"].idxmin()
    fewest = summary["llm_calls"].idxmin()
    say(f"Cheapest per task: {cheapest} (${summary.loc[cheapest, 'cost_usd']:.5f}); fastest: {fastest} "
        f"({summary.loc[fastest, 'latency_ms']:.0f} ms); fewest LLM calls: {fewest} "
        f"({summary.loc[fewest, 'llm_calls']:.1f}).",
        "Each LLM call is roughly a fixed chunk of latency and a chunk of tokens, so the pattern that lets code decide "
        "the steps usually wins on both. The single agent pays for its flexibility on every request.")
