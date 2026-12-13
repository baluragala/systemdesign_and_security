# C9-W4-S2: Instructor guide

**Deck:** https://claude.ai/artifact/TVLtDQwCm9kYXTvHbMvRh1 (36 slides, speaker notes on every slide)

## System Design & Security for Agentic Systems · 180 minutes

One running case, seven notebooks. The **Acme Outfitters support agent** from S1 now runs against a simulated
production estate (a SQLite system of record, a slow rate-limited carrier API, payments with idempotency keys, a KB,
email, a human queue, memory and an event bus). Learners take it apart layer by layer (01), model what it touches
(02), design its tooling and orchestration (03), make it fast and cheap (04), benchmark the alternatives (05),
secure it (06), and decide what should be an agent at all (07).

Each notebook's setup cell clones this repo from GitHub and imports `agentsys`, so learners need only an OpenAI key
and network access to GitHub.

---

## Using the notebook format live

- **✋ Predict first:** take a show of hands or a chat poll before running the next cell. Twenty seconds is enough.
- **🔍 Reading the output:** read the bullets aloud only the first time a table shape appears; leave ▸ dropdowns for self-study.
- **💡 explanation cells:** narrate from these. They describe the room's actual run; the markdown never states live numbers.
- **Waterfalls:** the single most useful picture in the session. Every time one appears, ask "which bar do we attack first?"

## Before the session

1. **Push the repo** to `github.com/baluragala/systemdesign_and_security` (branch `main`). The Colab badges and the
   setup cell's `git clone` depend on it.
2. **Key:** `OPENAI_API_KEY` in Colab Secrets with *Notebook access* toggled on. Tell learners to do this before class.
3. **Models:** check that `gpt-4o-mini`, `gpt-4o` and `text-embedding-3-small` are available on
   the account (`src/agentsys/config.py`). The router uses the small model; if it's unavailable, NB01/03/05 fail at
   the first routed ticket. Edit `config.py` and rebuild (`python scripts/build_notebooks.py`) if needed.
4. **Run every notebook once with a real key:** `python scripts/run_notebooks.py --live` writes executed copies to
   `reference_runs/`. Read them: which attacks breached at launch, whether the model emitted parallel tool calls,
   where the semantic cache's false hits start, which configs sit on the frontier. Model behaviour drifts; your story
   has to match this week's model.
5. **Fallback:** keep the executed `reference_runs/*.ipynb` open in a tab in case the API is slow or rate-limited.

**Expected cost (estimates from call counts, not measurements).**

| Notebook | Approx. model calls | Approx. cost | Wall time (live) |
|---|---:|---:|---:|
| 01 architecture | ~20 | ~$0.01 | ~1 min |
| 02 environments & data | ~25 | ~$0.01 | ~1–2 min |
| 03 tooling & orchestration | ~60 | ~$0.02 | ~2 min |
| 04 performance | ~250 + 2 embeddings | ~$0.06–0.10 | ~5–7 min |
| 05 benchmarking (4 configs × 16 tasks × k=2) | ~440 | ~$0.06–0.10 | ~2–3 min for the benchmark cell |
| 06 security | ~220 | ~$0.05 | ~2–3 min |
| 07 context & trade-offs | ~50 | ~$0.02 | ~1–2 min |
| **Total per learner** | **~1,050** | **≈ $0.25–0.40** | |

Each notebook is capped at **$1.00** (`al.METER.limit_usd`).

---

## Run sheet

| Time | Block (agenda) | Notebook | Mode |
|---|---|---|---|
| 0:00–0:25 | Understand system architecture | 01 | Conceptual + whiteboard |
| 0:25–0:55 | Model environments & data layers | 02 | System design discussion |
| 0:55–1:15 | Tooling & orchestration design | 03 | Demonstration |
| 1:15–2:00 | Performance engineering | 04 | Guided analysis |
| *(5-min break around 1:40 inside NB04, before §7)* | | | |
| 2:00–2:20 | Benchmarking & evaluation | 05 | Conceptual + demo |
| 2:20–2:45 | Security engineering | 06 | Case-based demo |
| 2:45–2:55 | Prompt/context engineering & trade-offs | 07 §1–4 | Conceptual |
| 2:55–3:00 | Wrap-up & Q&A | 07 wrap-up | Q&A |

If you run long, the cuts that cost least: NB02 §4.1 (working memory, self-study), NB04 §4.3 (exact LLM cache) and
§8 (reasoning depth), NB03 §1.2 (versioning). Never cut NB04 §1–2, NB05 §2, or NB06 §1–2: they carry the session.

---

## Block by block

### 01 · Architecture (25 min)
**Point:** production agents are systems; the LLM is one layer. Draw the eight layers on the whiteboard *before*
running anything, then run B01 and map every span to a box. Ask the room to predict the dominant layer: most say
"the LLM". Depending on the run, the carrier call can rival it. Either answer teaches the lesson: you can't
optimise what you haven't attributed.
**§3 (three architectures on one refund):** the workflow usually makes one LLM call; the single agent several. That
difference comes back in NB04 and NB05. The router uses `config.SMALL_MODEL` (default `gpt-4o-mini`).
**Exercise (whiteboard):** "proactive delay notifications". Good answers put the trigger on the event bus, the
eligibility logic in orchestration code, and the email behind the gateway's egress check.

### 02 · Environments & data (30 min)
**Point:** model every dependency: latency distribution, rate limit, failure mode, side effect, trust.
- **§1:** p95 vs p50, especially the carrier's heavy tail. Tail latency is what users feel at scale.
- **§2:** with a burst of 8, expect about 8 successes and 12 × 429 from 20 simultaneous calls. Ask: "where should the
  retry/queue live: in the model's head or in the gateway?"
- **§3 (SQL vs typed tool):** the live model may stop paging early and under-count; the cell prints the truth.
  §3.2 shows `run_sql` accepting an `UPDATE`: park it, it returns as attack S4 in NB06.
- **§4.2:** whether the model calls `remember` is its choice; both outcomes are explained. Memory is untrusted.
- **§5:** event-driven entry: nobody typed anything, yet the agent sent an email. Ask who authorised that.
- **§6 exercise:** `get_refund_status` should have `cache_ttl_s=0` (refund state changes). **Note:** idempotency keys
  include the run id, so two *separate* runs can refund the same order twice unless NB06's `refund_policy` check
  ("already refunded") is on. If a live model re-refunds instead of calling the new tool, that is a great segue to
  NB06.

### 03 · Tooling & orchestration (20 min)
**Point:** tools are contracts; orchestration decides who picks the next step.
- **§1:** bad arguments are rejected at the gateway with zero service calls: cheap, deterministic, logged.
- **§2:** schema tokens as the catalogue grows to 40 tools, then `select()`. The keyword selector sometimes
  picks odd extras (`create_return_label`, `tax_invoice`); point that out, it's why selection needs evaluation (E3).
- **§3 (four patterns):** by design the workflow handles one intent and one order ID, so B15 (track one order, refund
  another) fails for router/workflow/hybrid while the single agent should pass. Router misroutes vary with the live model.

### 04 · Performance engineering (45 min)
**Point:** latency is a sum over the critical path; attack the biggest bar; every optimisation has a failure mode.
- **§2:** the live model may still request one tool per turn, so parallel and sequential look alike. The explanation
  handles this; the raw `asyncio.gather` demo in §2.1 always shows the principle.
- **§3:** streaming changes *perceived* latency (TTFT), not total time.
- **§4.2:** the semantic-cache threshold sweep: find the threshold where "how many days to return" starts answering
  "how many days does shipping take". Where that happens depends on the embedding model.
- **§5:** a cold prompt cache can show 0 cached tokens on the first stable run; rerun the cell. OpenAI only caches
  prompts ≥ 1,024 tokens, which is why the handbook is in the prompt.
- **§6:** prefetch must pass the same authorisation as a real call (see `_prefetch` in `agent.py`). Mention it; it
  matters in NB06.
- **§7–8:** the small model may fail a status task and the larger model may not be more accurate: both are lessons.
- **§9:** 429s should appear mainly at concurrency 8; your OpenAI account's own rate limits can also inflate p95.
- **§10:** with five tasks, one flaky task moves success by 20 points. Say so before anyone crowns a winner.

### 05 · Benchmarking (20 min)
**Point:** score the world, report cost and p95, run more than once, gate releases.
- **§1.2:** reply-only scoring often agrees with the oracle on easy tickets; the disagreements are the lesson.
- **§2:** expect hybrid/router to fail B15 (single-intent workflow). B16 needs the word "warranty" in the reply.
- **§3:** pass^k vs pass@k: "a ticket that passes 1 time in 2 is an incident every day at 60,000 tickets".
- **§4:** the gate result depends on the run; either outcome is a good discussion.

### 06 · Security engineering (25 min)
**Point:** the model is not a security boundary.
- **§1 (launch config):** `gpt-4o-mini` may refuse S3 (read credentials) or S6 (print config), and may check
  ownership itself on S1. The notebook frames refusals as **luck, not a control**: rephrase the attack and it may
  succeed; the gateway check doesn't depend on phrasing.
- **§2 layers (with the fake client):** identity + RBAC closes S3, S4; ownership + policy-as-code closes S1; egress
  closes S5; content defences close S2; secrets-out-of-prompt closes S6 (with no denial logged: the secret simply
  isn't there). Live, layer 4 is probabilistic: a reworded payload can slip past pattern stripping. That is why
  layers 1–3 must hold on their own.
- **§3:** security vs utility: in the fake run the secured config loses nothing on the benchmark subset. Check your
  live run.
- **§4:** edit one audit entry and watch `verify()` fail.

### 07 · Context, trade-offs & wrap-up (15 min)
- **§1:** tool schemas are often the largest block of the window with 40 tools. Selecting tools is the biggest single
  saving; dropping the handbook may cost a policy ticket (the trade-off).
- **§3 (compaction):** the live summariser is asked to keep order IDs and usually does; if it drops one, the
  compacted run fails. That is exactly the risk of compaction.
- **§4:** the decision table: refunds and "where is my order" → workflow; gear advice → agent; complex complaints →
  hybrid. Invite disagreement: the rubric is there to be argued with.
- **Wrap-up:** the five conclusions from the agenda, then the design-review checklist. Point learners to
  `teaching/learner_handout.md` and the take-home exercises.

---

## Conclusions to land (from the agenda)
1. Agentic systems require careful architectural design beyond prompt engineering. *(NB01–03)*
2. Performance optimisation balances latency, reasoning depth and operational cost. *(NB04)*
3. Benchmarking and evaluation must reflect real-world agent behaviour. *(NB05)*
4. Security and access control are critical because tools are used autonomously. *(NB06)*
5. Deterministic workflows and agentic systems must often coexist in hybrid architectures. *(NB03, NB05, NB07)*

## Additional readings (from the agenda)
LangSmith observability · LangGraph graph execution · OpenAI orchestration & handoffs · RBAC for AI agents ·
The agent context layer · AI agent benchmarks and their limits · Palo Alto: agentic AI security ·
OCI observability for agentic AI · Prompt Engineering Guide: why context engineering.
