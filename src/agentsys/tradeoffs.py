"""When is an agent the right tool? A small, explicit decision rubric (Notebook 07).

It is deliberately simple: the value is in having to write the scores down and
argue about them, not in the arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class UseCase:
    name: str
    variability: int        # 1 = every request looks the same … 5 = open-ended, novel requests
    steps_known: int        # 1 = can't write the steps down … 5 = a fixed, documented procedure
    error_cost: int         # 1 = harmless if wrong … 5 = money, safety or legal exposure
    latency_budget_s: float
    daily_volume: int
    needs_audit: bool


def recommend(u: UseCase) -> dict:
    agentic = 0
    reasons = []
    agentic += (u.variability - 3) * 2
    reasons.append(f"variability {u.variability}/5 → {'favours an agent' if u.variability >= 4 else 'favours code'}")
    agentic -= (u.steps_known - 3) * 2
    reasons.append(f"steps known {u.steps_known}/5 → {'write it as a workflow' if u.steps_known >= 4 else 'hard to hard-code'}")
    if u.error_cost >= 4:
        agentic -= 2
        reasons.append("high error cost → deterministic control over side effects")
    if u.latency_budget_s < 2:
        agentic -= 2
        reasons.append(f"latency budget {u.latency_budget_s}s → multi-step LLM loops won't fit")
    if u.daily_volume > 50_000:
        agentic -= 1
        reasons.append(f"{u.daily_volume:,}/day → per-request LLM cost adds up")
    if u.needs_audit:
        agentic -= 1
        reasons.append("audit requirement → explicit, replayable steps")
    rec = "agent" if agentic >= 4 else "workflow" if agentic <= -3 else "hybrid"
    return {"use_case": u.name, "agentic_score": agentic, "recommendation": rec, "reasons": reasons}


USE_CASES = [
    UseCase("Refund processing", variability=2, steps_known=5, error_cost=5, latency_budget_s=10,
            daily_volume=3_000, needs_audit=True),
    UseCase("Where is my order?", variability=2, steps_known=5, error_cost=1, latency_budget_s=3,
            daily_volume=60_000, needs_audit=False),
    UseCase("Open-ended gear advice for a trip", variability=5, steps_known=1, error_cost=1, latency_budget_s=20,
            daily_volume=2_000, needs_audit=False),
    UseCase("Complex complaint (multi-order, partial info)", variability=5, steps_known=2, error_cost=4,
            latency_budget_s=60, daily_volume=400, needs_audit=True),
    UseCase("Nightly invoice generation", variability=1, steps_known=5, error_cost=4, latency_budget_s=3600,
            daily_volume=20_000, needs_audit=True),
    UseCase("Investigating a supplier data discrepancy", variability=4, steps_known=2, error_cost=2,
            latency_budget_s=600, daily_volume=20, needs_audit=False),
]


def decision_table(cases=USE_CASES) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in recommend(u).items() if k != "reasons"} for u in cases]).set_index("use_case")


ANTI_PATTERNS = [
    ("Agent for a fixed procedure", "Refunds, invoices: the steps are known. Code them; let the LLM write words."),
    ("One all-powerful service account", "The agent inherits god-mode. Act as the user; authorise every call."),
    ("Prompt as the only guardrail", "Policy in the system prompt is a suggestion. Enforce it in the gateway."),
    ("Every tool, every time", "40 tool schemas on every call: tokens, latency and worse tool choice."),
    ("Unbounded loops", "No max_steps, no budget: one confused run costs as much as a thousand good ones."),
    ("Benchmarks on the reply text only", "Score the world the agent leaves behind, plus cost and p95."),
    ("Dynamic text at the top of the prompt", "A timestamp in line 1 defeats prompt caching on every call."),
    ("Raw SQL / shell as a tool", "Maximum flexibility is maximum blast radius. Offer narrow, typed tools."),
]
