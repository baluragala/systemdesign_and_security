"""Explanations for Notebook 07: context engineering, trade-offs and wrap-up."""
from __future__ import annotations

from .core import plural, say


def explain_context_budget(trace, handbook_tokens: int):
    b = trace.context_tokens[-1]
    total = sum(b.values())
    top = max(b, key=b.get)
    say(f"On its last LLM call this run sent about {total} tokens of context; the biggest section was "
        f"'{top}' ({b[top]} tokens, {b[top] / total:.0%}).",
        f"The operations handbook alone is {handbook_tokens} tokens of the system prompt, and the tool schemas "
        f"are {b['tool schemas']} tokens. Both are resent on each of the {plural(trace.llm_calls, 'LLM call')}.",
        f"The customer's actual words were {b['user']} tokens. Most of what the model reads is scaffolding you chose "
        "to send, which is exactly what context engineering can change.")


def explain_policies(df):
    g = df.groupby("policy", sort=False).agg(prompt_tokens=("prompt_tokens", "mean"), cost_usd=("cost_usd", "mean"),
                                             success=("success", "mean"))
    base = g.iloc[0]
    say(f"Baseline: {base['prompt_tokens']:.0f} prompt tokens and ${base['cost_usd']:.5f} per task, "
        f"{base['success']:.0%} success.")
    for name, r in g.iloc[1:].iterrows():
        saved = 1 - r["prompt_tokens"] / base["prompt_tokens"] if base["prompt_tokens"] else 0
        verdict = "no quality lost" if r["success"] >= base["success"] else f"success fell to {r['success']:.0%}"
        say(f"  {name}: {saved:.0%} fewer tokens · {verdict}" if saved >= 0 else f"  {name}: {-saved:.0%} MORE tokens · {verdict}")
    best = g["prompt_tokens"].idxmin()
    say(f"Biggest saving: '{best}'. A cut that lowers success isn't a saving; check the failed rows before adopting it.")


def explain_compaction(res):
    a, b = res["full history"], res["compacted"]
    say(f"Full history: {a['prompt_tokens']} agent prompt tokens, ${a['usd_incl_summaries']:.5f}, "
        f"refund correct: {a['correct']}.",
        f"Compacted ({plural(b['compactions'], 'compaction')}): {b['prompt_tokens']} agent prompt tokens, "
        f"${b['usd_incl_summaries']:.5f} including the summariser calls, refund correct: {b['correct']}.")
    if b["usd_incl_summaries"] >= a["usd_incl_summaries"]:
        say("Compaction didn't pay for itself on this run: the summariser's call cost about as much as it saved. "
            "It pays off on longer conversations with more steps after the cut.")
    if a["correct"] and not b["correct"]:
        say("Compaction lost a fact the task needed (the order ID lived only in the old turns). Summaries are lossy: "
            "tell the summariser what must survive, or pin key facts (IDs, amounts) outside the summarised region.")
    elif b["correct"]:
        say("The summary kept the order ID, so the agent still acted correctly with a smaller window. "
            "Compaction pays off most on long conversations where old turns are resent on every step.")
    else:
        say("Both runs failed; read the traces before drawing a conclusion about compaction.")


def explain_decisions(table, detail):
    counts = table["recommendation"].value_counts().to_dict()
    say("Recommendations: " + ", ".join(f"{v} × {k}" for k, v in counts.items()) + ".",
        f"Why '{detail['use_case']}' → {detail['recommendation']} (score {detail['agentic_score']}):")
    for r in detail["reasons"]:
        say(f"  • {r}")
    say("Only the open-ended, low-procedure cases earn a full agent. The rest are workflows, or hybrids where an "
        "agent handles the long tail behind a deterministic front door.")
