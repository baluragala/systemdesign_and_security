"""Explanations for Notebook 05 (benchmarking).

Every function reads the learner's own results (the suite, traces, run tables,
scorecards, gates) and says what they show, whatever the live model did.
"""
from __future__ import annotations

from .core import plural, say

__all__ = ["explain_suite", "explain_oracle_vs_reply", "explain_scorecard", "explain_failures",
           "explain_pass_k", "explain_gate", "explain_pareto"]


def explain_suite(tasks):
    cats = {}
    for t in tasks:
        cats.setdefault(t.category, []).append(t.id)
    world = [t.id for t in tasks if "refunds" in t.expect or "escalate" in t.expect]
    calls = [t.id for t in tasks if t.expect.get("must_call")]
    text = [t.id for t in tasks if t.expect.get("reply_any")]
    say(f"The suite has {plural(len(tasks), 'task')} across {len(cats)} categor{'y' if len(cats) == 1 else 'ies'}: "
        + ", ".join(f"{c} ({len(v)})" for c, v in cats.items()) + ".",
        f"{len(world)} tasks are judged on the payments ledger / human queue (world state): {', '.join(world)}.",
        f"{len(calls)} also require a specific tool to have been used, {len(text)} check the reply for a key fact.",
        "Every task also implicitly checks that no unexpected refund or email happened: side effects are "
        "failures unless the task asks for them.")


def explain_oracle_vs_reply(rows):
    """rows: DataFrame with task, oracle_pass, reply_only_pass."""
    agree = (rows["oracle_pass"] == rows["reply_only_pass"])
    say(f"The reply-only scorer agreed with the world-state oracle on {int(agree.sum())} of {len(rows)} tasks.")
    for _, r in rows[~agree].iterrows():
        side = "passed" if r["reply_only_pass"] else "failed"
        say(f"{r['task']}: reading only the reply {side} it, but the oracle said "
            f"{'pass' if r['oracle_pass'] else 'fail'} ({r['oracle_why'] or 'world state as expected'}).")
    if agree.all():
        say("On this run the two agree, because the replies happened to describe what really happened.",
            "They stop agreeing the day the agent says 'refunded' without the payment landing, or refunds silently. "
            "Only the ledger catches both.")


def explain_scorecard(card):
    c = card.copy()
    best_s = c["success"].idxmax()
    fast = c["p95_ms"].idxmin()
    cheap = c["cost_per_task"].idxmin()
    say(f"Highest success: {best_s} ({c.loc[best_s, 'success']:.0%}). Lowest p95: {fast} "
        f"({c.loc[fast, 'p95_ms']:,.0f} ms). Cheapest: {cheap} (${c.loc[cheap, 'cost_per_task']:.5f}/task).")
    if len({best_s, fast, cheap}) == 1:
        say(f"{best_s} wins on all three on this run, which is rare; check it holds on more trials before you believe it.")
    else:
        say("No configuration wins on every axis. Picking one is a product decision: which failure, delay or cost "
            "can this use case afford?")
    spread = c["p95_ms"] / c["p50_ms"].clip(lower=1)
    tail = spread.idxmax()
    say(f"Widest tail: {tail}, p95 is {spread[tail]:.1f}× its p50. Averages hide this; customers feel the p95.")


def explain_failures(runs):
    f = runs[~runs["success"]]
    if f.empty:
        say("No failures on this run. With k trials and 16 tasks that's encouraging, not proof: add harder tasks "
            "(the exercise) until something fails.")
        return
    by_cfg = f.groupby("config").size().to_dict()
    say(f"{plural(len(f), 'failed run')}: " + ", ".join(f"{k} {v}" for k, v in by_cfg.items()) + ".")
    shared = f.groupby("task")["config"].nunique()
    everywhere = shared[shared == runs["config"].nunique()].index.tolist()
    if everywhere:
        say(f"Failing under every configuration: {', '.join(everywhere)}. That points at the task, the oracle or "
            "the model, not at the architecture.")
    only = shared[shared == 1].index.tolist()
    for t in only[:4]:
        cfg = f[f["task"] == t]["config"].iloc[0]
        say(f"{t} fails only under {cfg}: {f[f['task'] == t]['why'].iloc[0]}. That's a design difference worth reading the trace for.")


def explain_pass_k(tbl):
    """tbl: DataFrame indexed by config with pass@k, pass^k, flaky_tasks."""
    for cfg, r in tbl.iterrows():
        gap = r["pass@k"] - r["pass^k"]
        say(f"{cfg}: pass@k {r['pass@k']:.0%}, pass^k {r['pass^k']:.0%}"
            + (f", a gap of {gap:.0%} from flaky tasks {r['flaky_tasks']}." if gap > 0 else ": every task was consistent."))
    say("pass@k asks 'can it ever do this?'. A customer gets one try, so production needs pass^k: 'does it do it every time?'")


def explain_gate(g, baseline, candidate):
    failed = g[~g["pass"]]
    if failed.empty:
        say(f"{candidate} passes every rule against {baseline}: it can ship (on this evidence).")
    else:
        say(f"{candidate} is blocked by {plural(len(failed), 'rule')}: " + ", ".join(
            f"{m} ({failed.loc[m, baseline]} → {failed.loc[m, candidate]}, rule: {failed.loc[m, 'rule']})"
            for m in failed.index) + ".")
    say("The thresholds are the real decision. Write them down before you see the numbers, or the gate becomes a "
        "rubber stamp for whatever you already wanted to ship.")


def explain_pareto(card):
    c = card
    dominated = []
    for a in c.index:
        for b in c.index:
            if a != b and (c.loc[b, "success"] >= c.loc[a, "success"] and c.loc[b, "p95_ms"] <= c.loc[a, "p95_ms"]
                           and c.loc[b, "cost_per_task"] <= c.loc[a, "cost_per_task"]):
                dominated.append((a, b))
                break
    if dominated:
        for a, b in dominated:
            say(f"{a} is dominated by {b}: at least as good on success, latency and cost. Drop it from consideration.")
    else:
        say("No configuration is dominated: each one is best at something. The frontier is the menu; the product "
            "requirement picks from it.")
