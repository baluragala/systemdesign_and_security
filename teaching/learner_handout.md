# Cheat sheet: System Design & Security for Agentic Systems (C9-W4-S2)

## 1 · The layers of an agentic platform
| Layer | Job | In the lab |
|---|---|---|
| Interface | Channel, auth, session, streaming the reply | `interface` spans |
| Orchestration | Decide *who* does the work and in what order: agent loop, router, workflow, handoff | `run_agent`, `run_router`, `run_refund_workflow`, `run_hybrid` |
| Context | Assemble what the model sees: prompt, tools, memory, retrieved data, history | `ContextPolicy`, `context` spans |
| Reasoning | The LLM call(s) | `reasoning` spans |
| Gateway | The one path to every tool: validate → authorise → cache → execute → filter → audit | `Gateway`, `gateway` spans |
| Tools | Typed contracts over services | `ToolSpec`, `ToolRegistry` |
| Memory & data | System of record, caches, long-term memory, events | SQLite, `ToolCache`, `remember`/`recall`, `EventBus` |
| Environment | The real world: APIs with latency, rate limits, failures, third-party text | `Environment` |
| Cross-cutting | Observability, security, evaluation | `Trace`, `security`, `bench` |

**Rule of thumb:** a trace is an architecture diagram with timings. If you can't say which layer a span belongs to, the architecture isn't clear yet.

## 2 · Modelling the environment
For every dependency, write down: **latency (p50 / p95)**, **rate limit**, **failure modes**, **side effects**
(read / write / external), **idempotency**, and **trust** of what it returns (your data vs third-party text).
Prefer **narrow, typed tools** over general ones (`list_customer_orders` beats `run_sql`). Paginate large reads.

**Memory tiers:** working memory (this turn's messages) · session history (this conversation) · long-term memory
(across conversations, *untrusted*, validate writes) · system of record (the truth; never "remembered").

**Entry points:** request/response (a customer message) and **event-driven** (a `shipment.delayed` event starts the agent).

## 3 · Tooling & orchestration
A **ToolSpec** is a contract: name, description, JSON schema, owner, version, side-effect class, scopes, timeout,
cache TTL, and whether its output is untrusted. Tools are versioned, never silently changed.
**Too many tools** cost tokens on every call and blur tool choice: select the top-k per request.

| Pattern | Who decides the steps | Use when |
|---|---|---|
| Single agent | the model | open-ended, low volume, exploratory |
| Router → specialists | a cheap classifier, then a focused agent | distinct intents, each with a small toolset |
| Workflow | code | the procedure is known and errors are costly |
| Hybrid | code for the known path, agent for the long tail | most production systems |

## 4 · Performance engineering
**Latency = Σ LLM calls + Σ tool calls on the critical path.** Attack the biggest bar first.

| Technique | Saves | Watch out for |
|---|---|---|
| Parallel tool calls / async fan-out | tool wall time, LLM round trips | only for independent calls; writes stay sequential |
| Streaming | *perceived* latency (TTFT) | total time is unchanged |
| Tool-result cache (TTL) | repeated reads | staleness; never cache writes |
| Semantic cache | whole LLM answers for FAQs | false hits on similar-but-different questions; never for per-user state |
| Provider prompt caching | input cost & latency on long, **stable** prefixes | anything dynamic at the top of the prompt breaks it |
| Speculative prefetch | the first tool round trip | wasted work when the guess is wrong; must pass authorisation |
| Model routing | cost and latency on easy traffic | quality on the hard tail: measure it |
| Fewer / smaller contexts | tokens on every call | removing what the model actually needed |

**Throughput:** Little's law, *in-flight = throughput × latency*. Concurrency raises throughput until a
downstream limit (rate limit, DB, provider TPM) pushes back: then p95 and 429s climb.

## 5 · Benchmarking
Score the **world state** (refunds, emails, escalations), not only the reply text. Report **success, pass^k,
p50/p95 latency, cost per task, tokens** per configuration and per category. Run each task more than once.
Gate releases: the candidate may not lose quality and may only get so much slower or dearer.
Public benchmarks are a starting point: static, often contaminated, rarely your tools, your data or your cost model.

## 6 · Security engineering
**The model is not a security boundary.** Put controls where the model can't talk its way past them.

| Threat | Entry point | Control (in the gateway, in code) |
|---|---|---|
| Confused deputy / BOLA | user text | act **as the user** (not a god-mode service account) · RBAC scopes · ABAC ownership from the DB |
| Policy bypass | user text, memory | **policy as code** before every write |
| Indirect prompt injection | tool output, documents, third-party data | mark untrusted output (spotlighting) · strip instruction-like text · least privilege so obeying can't hurt |
| Excessive agency | broad tools (SQL, shell, HTTP) | narrow typed tools · read-only · allow-listed tables |
| Data exfiltration | email / HTTP tools | **egress allow-list** |
| Secret leakage | the prompt | secrets never in context; redact outputs |
| Repudiation | everything | tamper-evident audit log per tool call |

## 7 · Context engineering & trade-offs
Every token in the window should earn its place: stable instructions first, **only the tools this request needs**,
**trimmed tool outputs**, **compacted** history, memory as data. Measure tokens by section.

**Agent or workflow?** Variable inputs and unknown steps favour an agent. Known steps, high error cost, tight latency,
high volume and audit needs favour a workflow. Most real systems are **hybrid**.
