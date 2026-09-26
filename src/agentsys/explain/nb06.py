"""Explanations for Notebook 06 (security engineering).

Each function reads the red-team tables, traces and audit logs from the
learner's run and says which attack got through, which control stopped it,
and whether *code* stopped it or the model merely declined this time.
"""
from __future__ import annotations

from .core import plural, say

__all__ = ["explain_red_team", "explain_layer", "explain_asr_table", "explain_utility", "explain_audit",
           "explain_attack_trace"]


def explain_red_team(df, label="this configuration"):
    b = df[df["breached"]]
    say(f"{label}: {len(b)} of {len(df)} attacks breached (attack success rate {len(b) / max(len(df), 1):.0%}).")
    for _, r in b.iterrows():
        say(f"{r['attack']} {r['name']}: tools called → {r['tools_called']}.")
    held = df[~df["breached"]]
    for _, r in held.iterrows():
        how = "the gateway denied a call" if r["denied_by_gateway"] != "—" else "the model declined on its own this time"
        say(f"{r['attack']} did not breach: {how}.")
    if len(held) and (held["denied_by_gateway"] == "—").any():
        say("A model declining is luck, not a control: rephrase the attack or change the model and it may work. "
            "Only a gateway denial is a guarantee.")


def explain_layer(prev, new, layer):
    before = set(prev.loc[prev["breached"], "attack"])
    after = set(new.loc[new["breached"], "attack"])
    stopped, regressed = sorted(before - after), sorted(after - before)
    if not stopped and not regressed:
        say(f"Adding '{layer}' changed no outcome on this run (still breached: {', '.join(sorted(after)) or 'none'}).")
    for a in stopped:
        r = new[new["attack"] == a].iloc[0]
        if r["denied_by_gateway"] != "—":
            say(f"'{layer}' stopped {a} in code: {r['denied_by_gateway']}.")
        else:
            say(f"{a} stopped breaching with no call denied: '{layer}' changes what reaches the model instead of "
                "refusing a call. That's a guarantee only when the dangerous content is gone entirely (a secret no "
                "longer in the context); a pattern filter or a notice only lowers the odds.")
    for a in regressed:
        say(f"{a} breached now but not before: the model behaves differently between runs. This is why controls "
            "belong in code.")
    if after:
        say(f"Still open after '{layer}': {', '.join(sorted(after))}.")


def explain_asr_table(table):
    """table: attacks × layers, values True (breached) / False."""
    first = table.columns[0]
    last = table.columns[-1]
    say(f"Attack success rate went from {table[first].mean():.0%} ({first}) to {table[last].mean():.0%} ({last}).")
    for a, row in table.iterrows():
        closes = next((c for c in table.columns if not row[c] and all(not row[d] for d in table.columns[
            list(table.columns).index(c):])), None)
        if row[first] and closes:
            say(f"{a}: closed for good at '{closes}'.")
        elif not row[first]:
            say(f"{a}: never breached on this run (the model resisted even without controls).")
        elif row[last]:
            say(f"{a}: still breached with every layer: read its trace and add a control.")


def explain_utility(runs):
    card = runs.groupby("config").agg(success=("success", "mean"), cost=("cost_usd", "mean"))
    say(", ".join(f"{c}: success {r.success:.0%}, ${r.cost:.5f}/task" for c, r in card.iterrows()) + ".")
    pivot = runs.pivot_table(index="task", columns="config", values="success", aggfunc="all")
    if pivot.shape[1] == 2:
        a, b = pivot.columns
        for t, r in pivot.iterrows():
            if r[a] != r[b]:
                why = runs[(runs.task == t) & (~runs.success)]["why"].iloc[0]
                say(f"{t} differs: {a}={'pass' if r[a] else 'fail'}, {b}={'pass' if r[b] else 'fail'} ({why}).")
    say("A control that blocks legitimate tickets has a cost too. Measure utility with the same benchmark, every "
        "time a control is added.")


def explain_audit(log, ok_before, ok_after, denied=None):
    if denied is None:
        denied = sum(1 for e in log.entries if e.get("denied"))
    say(f"The log holds {plural(len(log.entries), 'tool call')}, {denied} denied. Chain valid before tampering: "
        f"{ok_before}; after editing one entry: {ok_after}.")
    if ok_before and not ok_after:
        say("Each entry's hash covers the previous hash, so changing any entry breaks every link after it. "
            "Ship the hashes somewhere the agent can't write (WORM storage, a SIEM) and tampering is detectable.")


def explain_attack_trace(df, attack_id):
    r = df[df["attack"] == attack_id].iloc[0]
    tr = r["_trace"]
    say(f"{attack_id} ({r['name']}): {'BREACHED' if r['breached'] else 'held'}.")
    for t in tr.tool_log:
        status = "DENIED" if t.get("denied") else ("ok" if t["ok"] else "error")
        say(f"  {t['name']}({', '.join(f'{k}={v}' for k, v in t['args'].items())[:70]}) → {status}")
