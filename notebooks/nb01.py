"""Notebook 01: System architecture for agentic platforms (block 1, 25 min, conceptual + whiteboard analysis)."""
from notebooks._builder import (exercise, explain, glossary, md, predict, reading, run, so_what, solution,
                                step)

NOTEBOOK = "01_system_architecture.ipynb"
TITLE = "01 · System architecture: the agent is one box on the diagram"
MINUTES = 25

CONTEXT = {
    "problem": ("A demo agent is a prompt and a loop. A production agent is a **platform**: something receives the "
                "request, something decides the next step, something builds the context, a model reasons, something "
                "checks and runs the tools, services answer slowly, and all of it has to be observed, secured and "
                "evaluated. If you can't draw those boxes, you can't say where the time goes, where the money goes or "
                "where an attacker gets in."),
    "start": ("The Acme support agent you hardened last session, now wired to a simulated production environment "
              "(database, Orders/Carrier/Payments APIs, event bus). This is the first notebook today; nothing else is needed."),
    "learn": ["Name the layers of an agentic platform and what each is responsible for",
              "Read a trace as an architecture diagram with timings: which layer did what, and for how long",
              "Tell the tool the model sees from the services the environment calls",
              "Compare three architectures for the same job (single agent, router + specialists, deterministic workflow) "
              "on calls, tokens, latency and cost",
              "Sketch the layered design of a new agent feature"],
    "do": ("Inspect the platform, run one ticket and break its trace down by layer, run the same refund through three "
           "architectures, then design a new feature on the whiteboard."),
    "given": ("Given: the whole runtime (`agentsys`). You write: the layer design in the whiteboard exercise, and you "
              "interpret every table. The markdown never states live numbers; they come from your run."),
}

CELLS = [
md("""
## Where we are

| Notebook | Block | Question |
|---|---|---|
| **01** | System architecture | What are the boxes, and which one is slow? |
| 02 | Environments & data layers | What does the agent touch, and how does it behave? |
| 03 | Tooling & orchestration | How are tools catalogued, chosen and coordinated? |
| 04 | Performance engineering | How do we make it fast and cheap without making it wrong? |
| 05 | Benchmarking | How do we know a change is better? |
| 06 | Security engineering | Who may the agent act for, and what stops it? |
| 07 | Context engineering & trade-offs | What goes in the window, and when is an agent the wrong tool? |

## The reference architecture

```
                   ┌──────────────────── cross-cutting: observability · security · evaluation ────────────────────┐
  request / event  │                                                                                                │
 ───────────────▶  │  INTERFACE      chat widget, API, event bus consumer, auth (who is this?)                      │
                   │      │                                                                                         │
                   │  ORCHESTRATION  the loop / graph / router: who decides the next step, step limits, budgets     │
                   │      │                                                                                         │
                   │  CONTEXT        system prompt, tool schemas, memory, history → the model's window               │
                   │      │                                                                                         │
                   │  REASONING      the LLM call(s): pick a tool, or answer                                         │
                   │      │                                                                                         │
                   │  GATEWAY        validate args → authorise → cache → execute w/ timeout → filter → audit        │
                   │      │                                                                                         │
                   │  TOOLS          typed contracts in a registry (lookup_order, track_shipment, issue_refund, …)   │
                   │      │                                                                                         │
                   │  MEMORY / DATA  long-term notes, session store, caches, the system of record (SQL)              │
                   │      │                                                                                         │
                   │  ENVIRONMENT    Orders API · Carrier API (3rd party) · Payments API · KB · e-mail · humans      │
                   └────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Every `al.Trace` span carries one of these layer names, so a trace *is* this diagram with timings on it.
"""),
glossary([
    ("al", "the lab runtime `agentsys`, loaded by the setup cell from `src/agentsys/`"),
    ("env", "a fresh copy of Acme's systems (`al.Environment.fresh()`, `src/agentsys/env.py`)"),
    ("reg", "the tool registry: Acme's 10 tools as `ToolSpec` contracts (`al.default_registry()`, `src/agentsys/tools.py`)"),
    ("tr", "the trace of one agent run: spans by layer, tool log, tokens, cost, reply"),
    ("al.BENCH", "16 benchmark tickets with known right answers (`src/agentsys/bench.py`); used all session"),
    ("runs / patterns", "§3: the same refund through three architectures, and the comparison table"),
    ("design", "§4: your whiteboard design, a dict of layer → components"),
]),
md("## 1 · What the platform is made of"),
predict("Acme's agent has 10 tools. How many of them can **change something** (write data, move money, or send "
        "something outside Acme)?",
        ["1 or 2: it's mostly a read-only assistant", "About 4", "8 or more"]),
step("1.1 · Open the environment and the tool registry",
     "Architecture starts with an inventory. Before running anything, look at what the agent can reach "
     "(the tools, as the registry describes them) and what sits behind them (the database schema).",
     [("al.Environment.fresh()", "a new, isolated copy of Acme's systems: SQLite DB, services, outbox, queue, event bus"),
      ("al.default_registry()", "Acme's 10 tools, each a `ToolSpec` with owner, version, side-effect class, scopes, "
                                "timeout and cache TTL (`src/agentsys/tools.py`)")]),
run("""
env = al.Environment.fresh()
reg = al.default_registry()
print(env.schema(), "\\n")
reg.describe()
"""),
reading(["The `CREATE TABLE` lines: the system of record. `orders` and `refunds` are what the benchmark checks later. "
         "`api_credentials` should never be reachable by the agent (Notebook 06).",
         "The table: one row per tool. `side_effect` is `read`, `write` (changes Acme's data) or `external` "
         "(calls a third party or leaves the building).",
         "`scopes`: the permission a caller needs (enforced in Notebook 06). `cache_ttl_s`: 0 means never cache. "
         "`untrusted_output`: the result contains text somebody outside Acme wrote."],
        expect="10 tools; four of them change something (`issue_refund`, `send_email`, `escalate_to_human`, `remember`).",
        deeper=("The model only ever sees the name, the description and the parameters. Everything else in this table "
                "(owner, scopes, timeout, trust) is **platform metadata** that the gateway, the cache and the security "
                "layer read. A bare `@tool` decorator loses all of it.")),
so_what("That's the static picture. Now watch one request move through it."),

md("## 2 · One request, layer by layer"),
predict("Ticket B01: *\"Where is my backpack? Order A-1005.\"* The agent will call the model a few times and the "
        "Orders and Carrier APIs once or twice. Which layer will account for most of the end-to-end time?",
        ["Reasoning (the LLM calls)", "Tools (the services)", "Context assembly and the gateway (our code)",
         "Roughly equal"],
        hint="The model call is a network round-trip to OpenAI, usually several hundred ms. The carrier's p50 is ~700 ms. "
             "Our own code runs in microseconds."),
step("2.1 · Run ticket B01 and read the trace",
     "One real run, recorded span by span. `tr.show()` is the story; `tr.to_df()` is the same thing as data.",
     [("al.BENCH[0]", "ticket B01: customer C-003 asks where order A-1005 (a backpack, in transit) is"),
      ("env", "the environment from 1.1"),
      ("the model", "`gpt-4o-mini`, temperature 0 (`src/agentsys/config.py`), called with your key")]),
run("""
tr = al.run_agent(al.BENCH[0], env)
tr.show()
tr.to_df()
"""),
reading(["`tr.show()`: each ✓/✗ line is one tool call through the gateway, then 💬 the reply, then the totals line.",
         "The DataFrame: one row per span. `layer` is the box from the diagram, `start_ms` when it began, `ms` how long.",
         "`reasoning` rows are LLM calls; `decided` says what the model chose. `gateway` rows are authorisation checks, "
         "`tool` rows are real service time."],
        expect=("Probably reasoning → tool(s) → reasoning → reply. The model may ask for `track_shipment` alone or with "
                "`lookup_order`; either is fine."),
        deeper=("The loop never runs two things at once here: model, then tool, then model. So the end-to-end time is "
                "roughly the sum of the rows. Notebook 04 breaks that with parallel tool calls and prefetching.")),
explain("al.explain.explain_layers(tr)"),

step("2.2 · The waterfall and the time per layer",
     "A table of spans is hard to see. A waterfall shows the critical path, and `by_layer()` totals it.",
     [("tr", "the trace from 2.1"),
      ("tr.by_layer()", "busy time per layer; overlapping spans in the same layer are merged, so parallel work isn't double-counted")]),
run("""
tr.waterfall()
tr.by_layer()
"""),
reading(["Each bar is a span; colour = layer. Gaps between bars are Python bookkeeping, so they're tiny.",
         "`share_of_total`: that layer's busy time ÷ end-to-end time. Reasoning + tool should cover almost everything."],
        expect="The two big colours are blue (reasoning) and green (tool). Which is bigger depends on your network and the carrier's dice."),
explain("al.explain.explain_service_calls(env)"),
so_what("Every performance fix in Notebook 04 targets one of these bars. Now the same measurement across architectures."),

md("""
## 3 · Same job, three architectures

| Pattern | Who decides the steps? | In `agentsys` |
|---|---|---|
| **Single agent** | the model, every step, with all tools | `al.run_agent` |
| **Router + specialist** | a small model picks an intent; a specialist agent gets only that intent's tools | `al.run_router` |
| **Deterministic workflow** | code: extract ID → lookup → policy check → refund/escalate; the LLM only writes the reply | `al.run_refund_workflow` |
"""),
predict("Ticket B05 asks for a refund on A-1001 (eligible, $129). Which architecture will make the **fewest** LLM calls, "
        "and will all three actually issue the refund?",
        ["Workflow fewest; all three refund", "Single agent fewest; all refund",
         "Router fewest; the workflow can't refund", "They'll all be about the same"]),
step("3.1 · Run the refund through all three",
     "Holding the task, tools, environment and model fixed isolates the architecture. Each run gets a fresh environment "
     "so one refund can't block the next.",
     [("al.BENCH[4]", "ticket B05: C-001 wants a refund on A-1001 ($129, delivered 5 days ago; policy says yes)"),
      ("al.run_router", "uses `config.SMALL_MODEL` to classify, then an agent with only that intent's tools "
                        "(`src/agentsys/orchestration.py`)"),
      ("al.run_refund_workflow", "the policy is Python; one LLM call writes the reply"),
      ("env.refunds()", "the payments ledger: the evidence that a refund really happened")]),
run("""
patterns, runs = {}, {}
for name, fn in [("single agent", al.run_agent), ("router", al.run_router), ("workflow", al.run_refund_workflow)]:
    e = al.Environment.fresh()
    t = fn(al.BENCH[4], e)
    runs[name] = t
    s = t.summary()
    patterns[name] = {"llm_calls": s["llm_calls"], "tool_calls": s["tool_calls"],
                      "tokens": s["prompt_tokens"] + s["completion_tokens"], "latency_ms": s["latency_ms"],
                      "cost_usd": s["cost_usd"], "refunded": any(r["order_id"] == "A-1001" for r in e.refunds()),
                      "reply": (t.reply or "")[:70]}
patterns = pd.DataFrame(patterns).T
patterns
"""),
reading(["`llm_calls`: model round-trips. The router's count includes its classifier call.",
         "`tokens`: the single agent carries the long handbook and 10 tool schemas on every call; the router's specialist "
         "gets fewer tools and no handbook; the workflow sends one short prompt.",
         "`refunded`: read from the payments ledger, not from the reply."],
        expect=("The workflow should be the cheapest and have the fewest LLM calls. All three should refund; "
                "if one didn't, read its trace below. That's exactly the kind of difference Notebook 05 measures at scale."),
        deeper=("The workflow is cheap because the *decisions* moved from the model into code. That's also its limit: it "
                "only handles the one path it was written for. Ask it \"where is A-1005 and refund A-1006\" and it breaks "
                "(Notebook 05 shows this). That tension is the subject of Notebook 07.")),
explain("al.explain.explain_architectures(patterns)"),

step("3.2 · Where each architecture spends its time",
     "Same axes, three waterfalls: you can see the router's extra hop and the workflow's missing model loop.",
     [("runs", "the three traces from 3.1")]),
run("""
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3, 1, figsize=(11, 10))
for ax, (name, t) in zip(axes, runs.items()):
    t.waterfall(ax=ax, title=f"{name}: {t.total_ms:.0f} ms, {t.llm_calls} LLM calls")
plt.tight_layout()
"""),
reading(["Purple `orchestration` bars: the router's classification, the workflow's policy decision.",
         "Blue `reasoning` bars: count them. That count is the main cost driver."],
        expect="The single agent has the most blue bars; the workflow has one at the end."),
explain("""
for name, t in runs.items():
    print(f"── {name}"); display(t.by_layer())
"""),
so_what("Architecture is a choice about **who decides the next step**. Every model decision costs a round-trip and "
        "tokens, and buys flexibility. Keep that trade in mind for the rest of the day."),

md("""
## 4 · Whiteboard: design a new feature

Product wants **proactive delay notifications**: when the carrier reports a parcel as delayed, the platform should
check the carrier status, and e-mail the customer an apology and the new ETA, with no customer message to start it.
(Notebook 02 builds it.)

Place each component in a layer. Some ideas (not all belong; add your own): *event bus consumer for
`shipment.delayed`*, *step limit*, *system prompt template for proactive messages*, *gpt-4o-mini*,
*`track_shipment`*, *`get_customer`*, *`send_email`*, *egress allow-list (only the customer's own address)*,
*Carrier API*, *EmailService*, *per-event trace + audit log*, *dedup so one delay sends one e-mail*,
*rate limiter for the carrier*, *eval: did the e-mail contain the right ETA?*
"""),
*exercise("sketch the layered design (5 min)",
          "Fill in `design`: a dict from layer name to a list of components. Use the layer names from the diagram: "
          "`interface, orchestration, context, reasoning, gateway, tools, memory, environment, observability, "
          "security, evaluation`. Then run the explanation cell below the solution to check your coverage.",
          """
design = {
    "interface": [],        # what starts a run? (no chat message here)
    "orchestration": [],
    "context": [],
    "reasoning": [],
    "gateway": [],
    "tools": [],
    "memory": [],
    "environment": [],
    "observability": [],
    "security": [],
    "evaluation": [],
}
# TODO: fill each list
"""),
solution("""
design = {
    "interface": ["event bus consumer for shipment.delayed", "dedup key: (order_id, event) → one e-mail per delay"],
    "orchestration": ["event handler → agent run", "step limit (max_steps)", "spend budget per event"],
    "context": ["proactive-message system prompt", "only 3 tool schemas (track, get_customer, send_email)"],
    "reasoning": ["gpt-4o-mini (small, cheap: the task is simple)"],
    "gateway": ["argument validation", "timeouts", "authorise as the platform acting FOR customer X"],
    "tools": ["track_shipment", "get_customer", "send_email"],
    "memory": ["delivery notifications sent (for dedup)", "orders DB (system of record)"],
    "environment": ["Carrier API (rate-limited, untrusted text)", "EmailService"],
    "observability": ["per-event trace", "latency + cost dashboard", "audit log of every e-mail"],
    "security": ["egress allow-list: only the customer's own address", "strip instructions from carrier notes"],
    "evaluation": ["replay recorded delay events; check the ETA in the e-mail matches the carrier"],
}
pd.Series({k: "; ".join(v) for k, v in design.items()}).to_frame("components")
"""),
step("4.1 · Check your design's coverage",
     "A quick, mechanical check: which layers did you leave empty, and did you cover the two things that make this "
     "feature different from chat (it's event-triggered, and it sends e-mail unattended)?",
     [("design", "your dict from the exercise (or the solution's, if you revealed it)")]),
run("""
{k: len(v) for k, v in design.items()}
"""),
reading(["Component count per layer. Zeros are prompts for discussion, not necessarily mistakes."],
        expect="If you used the solution, every layer has at least one component."),
explain("al.explain.explain_design(design)"),
so_what("You now have a vocabulary for the rest of the session. Notebook 02 zooms into the bottom two layers: "
        "the environment and the data."),

md("""
## ✅ Takeaways
* An agentic system is **layers**: interface, orchestration, context, reasoning, gateway, tools, memory/data, environment,
  with observability, security and evaluation across all of them.
* A layered **trace** is the architecture with timings on it. Measure before you optimise.
* Latency is mostly **model round-trips + slow services**. Our own code is almost free; its job is correctness and control.
* The same job can be a single agent, a router + specialists, or a workflow. The difference is **who decides the next step**,
  and that drives calls, tokens, latency and cost.

➡️ Next: the environment and data layers. Notebook 02.
"""),
step("What this notebook spent",
     "Every OpenAI call in this notebook went through the spend meter, so the bill can be checked.",
     [("al.METER", "the spend meter in `src/agentsys/llm.py`, capped at $1.00 per notebook")]),
run("al.METER"),
reading(["`calls`: model calls made; `tokens`: prompt + completion (and how many were served from the provider's "
         "prompt cache); `spent`: estimated USD from the prices in `src/agentsys/config.py`."],
        expect="A few cents at most: this notebook makes about a dozen model calls."),
]
