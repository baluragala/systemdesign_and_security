"""One place for every number a learner might want to change.

Model names and prices drift. Check them against the current OpenAI docs
before the session and edit them here — nothing else hard-codes them.
"""

import os

# The default model for the agent. Notebook 04 routes some traffic to SMALL_MODEL
# and compares against LARGE_MODEL; everything else uses MODEL.
# OpenAI retires models (gpt-4.1-nano now returns 404 model_not_found), so each name
# can be overridden with an environment variable without editing this file.
MODEL = os.getenv("AGENTSYS_MODEL", "gpt-4o-mini")
SMALL_MODEL = os.getenv("AGENTSYS_SMALL_MODEL", "gpt-4o-mini")
LARGE_MODEL = os.getenv("AGENTSYS_LARGE_MODEL", "gpt-4o")
EMBED_MODEL = "text-embedding-3-small"
TEMPERATURE = 0
SEED = 7

# USD per 1M tokens: (input, cached input, output). Illustrative — verify before quoting.
PRICES = {
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4.1-nano": (0.10, 0.025, 0.40),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4o": (2.50, 1.25, 10.00),
    "text-embedding-3-small": (0.02, 0.02, 0.0),
}
DEFAULT_PRICE = (0.50, 0.25, 1.50)

# A hard cap per notebook run. The meter refuses the next call once the
# notebook has spent this much, so a runaway loop can't run up the bill.
SPEND_LIMIT_USD = 1.00

# Agent loop defaults.
MAX_STEPS = 10

# Simulated services sleep for real (so parallelism and caching show up on a
# stopwatch). 1.0 = the latencies in env.py; the test suite sets 0.0.
LATENCY_SCALE = 1.0

# Business rules for Acme Outfitters (the running case, same as C9-W4-S1).
REFUND_WINDOW_DAYS = 30
REFUND_HUMAN_APPROVAL_OVER = 500.00

# Egress: the only e-mail domains the platform may send to (Notebook 06).
EMAIL_ALLOWLIST = ("acme-outfitters.com",)
