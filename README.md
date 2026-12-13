# System Design & Security for Agentic Systems

**C9 · W4 · S2 · 180-minute live session.** Seven Colab notebooks, one platform. Learners take the Acme Outfitters
support agent from the previous session (evaluated, attacked, hardened) and design the **system around it**: its
layers, its environment and data, its tooling, its speed and cost, its benchmark, its security, and when not to use
an agent at all.

> ## The one takeaway
> **The agent is one box on the diagram. Design the boxes around it, measure every one of them, and put the
> controls where the model can't talk its way past them.**

## The running case

The **Acme Outfitters support agent** is an OpenAI tool-calling agent (`gpt-4o-mini`, temperature 0). This session
runs it against a simulated production estate:

| Service | What it is | Latency (p50) |
|---|---|---:|
| SQLite system of record | 40 customers, 400+ orders, refunds, and a credentials table it should never see | ~30 ms |
| Orders API | reads, paginated | ~120 ms |
| Carrier API | third-party tracking, heavy tail, **rate-limited**, returns free text | ~700 ms |
| Payments API | refunds with **idempotency keys** | ~400 ms |
| Help-centre KB, email, human queue, memory store | | 40–250 ms |
| Event bus | `shipment.delayed`, `refund.succeeded`, … | — |

Services **really sleep**, so parallelism, caching and prefetching show up on a stopwatch. Every run produces a
`Trace` whose spans are tagged with the **architectural layer** that did the work.

```
run_agent(task, env,
          registry=...,    # NB03: which tools exist (ToolSpec contracts)
          context=...,     # NB07: what the model sees (ContextPolicy)
          gateway=...,     # NB06: validate → authorise → cache → execute → filter → audit
          principal=...,   # NB06: who the agent acts for
          cache=..., parallel=..., prefetch=..., model=...)   # NB04: performance
```

## The notebooks

| # | Notebook | Agenda block | Min | Mode |
|---|---|---|---:|---|
| 01 | [`01_system_architecture.ipynb`](notebooks/01_system_architecture.ipynb) | Understand system architecture | 25 | Conceptual + whiteboard |
| 02 | [`02_environments_and_data.ipynb`](notebooks/02_environments_and_data.ipynb) | Model environments & data layers | 30 | System design discussion |
| 03 | [`03_tooling_and_orchestration.ipynb`](notebooks/03_tooling_and_orchestration.ipynb) | Tooling & orchestration design | 20 | Demonstration |
| 04 | [`04_performance_engineering.ipynb`](notebooks/04_performance_engineering.ipynb) | Performance engineering | 45 | Guided analysis |
| 05 | [`05_benchmarking.ipynb`](notebooks/05_benchmarking.ipynb) | Benchmarking & evaluation | 20 | Conceptual + demo |
| 06 | [`06_security_engineering.ipynb`](notebooks/06_security_engineering.ipynb) | Security engineering | 25 | Case-based demo |
| 07 | [`07_context_tradeoffs_and_wrapup.ipynb`](notebooks/07_context_tradeoffs_and_wrapup.ipynb) | Prompt/context engineering & trade-offs + wrap-up | 15 | Conceptual + Q&A |

Each notebook opens in Colab from its badge. The badges point at `github.com/baluragala/systemdesign_and_security`
on `main`, so they only work once this repo has been pushed there. Until then, upload the `.ipynb` to Colab
(File → Upload notebook) and note the setup cell will try to clone the repo.

### What each one covers

* **01 · Architecture.** The eight layers (interface, orchestration, context, reasoning, gateway, tools, memory/data,
  environment) plus cross-cutting observability, security and evaluation. One ticket traced layer by layer, with a
  waterfall and time per layer. The same refund done by a single agent, a router and a workflow. A whiteboard
  exercise: design "proactive delay notifications" layer by layer.
* **02 · Environments & data.** Measure every service's p50/p95; hit the carrier's rate limit; text-to-SQL vs a
  narrow typed tool with pagination (and what else `run_sql` accepts); working memory, session history and
  long-term memory; an event-driven entry point; design and register a new data tool.
* **03 · Tooling & orchestration.** Tools as contracts (schema, owner, version, side effect, scopes, timeout, cache
  TTL, trust); validation at the gateway; versioning; what 40 tools cost per call and dynamic tool selection;
  single agent vs router vs workflow vs hybrid on the same tickets; exercise: add a warranty specialist.
* **04 · Performance.** Latency anatomy; parallel tool calls and async fan-out; streaming and TTFT; tool cache,
  semantic cache (and the threshold where it starts lying), exact LLM cache; provider prompt caching with a stable
  prefix; speculative prefetch; model routing; reasoning depth vs cost; load tests with Little's law and 429s; a
  cost × latency × quality frontier. Exercise: the fastest config that still passes.
* **05 · Benchmarking.** Why public agent benchmarks fall short; a 16-task suite by category; a world-state oracle
  vs reply-only scoring; four architectures × k trials → success, pass^k, p50/p95, cost; a release gate; the frontier.
* **06 · Security.** Threat model and OWASP LLM Top 10 mapping. Six attacks (confused deputy, indirect injection
  through carrier data, SQL credential read, SQL record rewrite, exfiltration by email, secret in the prompt) against
  the "launch config", then five defence layers added one at a time, with the attack success rate after each.
  Security vs utility, and a tamper-evident audit log.
* **07 · Context & trade-offs + wrap-up.** Tokens by section of the window; five context policies compared; history
  compaction; the workflow-vs-agent decision rubric and anti-patterns; the session's conclusions and a design-review
  checklist.

### How every notebook is laid out

Each notebook opens with **the scenario**, **what's already built** and **this notebook's problem and objectives**.
Every step then has the same shape: ✋ **Predict first** (before key steps) → **Why this step** + 📥 **Inputs** →
code → 🔍 **Reading the output** → 💡 an **explanation computed from the learner's own run** (`al.explain.*`) →
➡️ **So what**. `tests/test_notebooks.py` enforces this on every cell.

## Slides

36-slide deck with speaker notes, in the same order as the notebooks.

- **Present from GitHub:** https://baluragala.github.io/systemdesign_and_security/ (GitHub Pages: Settings → Pages → branch `main`, folder `/docs`)
- **Offline:** open `docs/index.html` in any browser.
- Keys: `←`/`→` move · `N` speaker notes · `O` overview · `F` fullscreen · `P` print / save as PDF. `#12` in the URL jumps to slide 12.
- Source: `slides/src/` (one HTML file per slide + `deck.json` order). Rebuild with `python scripts/build_slides.py`.
- Editable original: https://claude.ai/artifact/TVLtDQwCm9kYXTvHbMvRh1 (private until shared from its Share menu). It downloads as PPTX or PDF.

## Running it

**An OpenAI API key is required.** The agent, the router, the reply writer and the semantic cache (embeddings) call
the real API. The default model is `gpt-4o-mini`; Notebook 03/04 use `config.SMALL_MODEL` (router,
small-model routing; default `gpt-4o-mini`) and `config.LARGE_MODEL` (larger-model comparison; default `gpt-4o`).
Override any of them with `AGENTSYS_MODEL`, `AGENTSYS_SMALL_MODEL` or `AGENTSYS_LARGE_MODEL`.

* **Colab:** 🔑 panel → *Add new secret* → `OPENAI_API_KEY` → turn on **Notebook access**.
* **Local:** `export OPENAI_API_KEY=...`, then `pip install -r requirements.txt` and `jupyter lab`.

Each notebook's setup cell shallow-clones this repo into the Colab runtime and imports `agentsys` from its `src/`.
Run inside a local checkout, it uses that checkout's `src/` instead.

Every call goes through a **spend meter capped at $1.00 per notebook** (`al.METER`). A full run of all seven costs
roughly **$0.25–0.40** with the default models (see the instructor guide).

Model names, prices, latency scale and business rules live in **one file**, `src/agentsys/config.py`.

## Repository layout

```
src/agentsys/        the runtime (each notebook's setup cell clones the repo and imports it)
  env.py             Acme's systems: SQLite, Orders/Carrier/Payments APIs, KB, email, queue, memory, events
  tools.py           ToolSpec, ToolRegistry, Acme's tools, run_sql, 30 "extra" tools
  agent.py           Task, Trace (layered spans, waterfall), Gateway, the async agent loop
  context.py         ContextPolicy, system prompt + handbook, token breakdown, compaction
  orchestration.py   router, refund workflow, hybrid, event handler
  cache.py           ToolCache, LLMCache, SemanticCache
  perf.py            percentiles, model routing, load test, Pareto plot
  bench.py           BENCH suite, world-state oracle, runner, scorecard, release gate
  security.py        Principal, RBAC/ABAC checks, egress, SQL guard, output filters, AuditLog, ATTACKS
  tradeoffs.py       workflow-vs-agent rubric, anti-patterns
  explain/           explanations computed from the learner's run, one module per notebook
notebooks/nbXX.py    notebook sources  →  notebooks/*.ipynb (built)
teaching/            instructor guide, learner handout (cheat sheet), take-home exercises, solutions
tests/               runtime tests + notebook execution tests (fake OpenAI client)
scripts/             build_notebooks.py, run_notebooks.py
```

## For maintainers

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/build_notebooks.py          # after editing src/agentsys or notebooks/nbXX.py
.venv/bin/python -m pytest                           # no key, no network: uses tests/fake_openai.py
OPENAI_API_KEY=... .venv/bin/python scripts/run_notebooks.py --live   # real run → reference_runs/
```

The test suite runs every notebook top to bottom against **`tests/fake_openai.py`**, a scripted stand-in for the API
that follows the refund policy but doesn't check order ownership and obeys instructions it finds in tool output.
The tests prove the plumbing works. They say nothing about what `gpt-4o-mini` will do. **Run `--live` once before
teaching** and read `reference_runs/`.

## A note on honesty in the material

* Nothing in the markdown asserts a live number. Every latency, cost, success rate and attack success rate is computed
  in the cell that shows it, and every 💡 explanation reads the learner's actual results.
* A real model may resist an attack the lesson expects to succeed, or decline to use parallel tool calls. The
  notebooks and the instructor guide cover how to teach either outcome.
* Latencies are simulated (lognormal, seeded) but slept for real. Prices in `config.py` are illustrative.
