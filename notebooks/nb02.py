"""Notebook 02: Environments and data layers (block 2, 30 min, system design discussion)."""
from notebooks._builder import (exercise, explain, glossary, md, predict, reading, run, so_what, solution,
                                step)

NOTEBOOK = "02_environments_and_data.ipynb"
TITLE = "02 · Environments & data layers: what the agent touches, and how it behaves"
MINUTES = 30

CONTEXT = {
    "problem": ("An agent's quality is capped by its environment. The carrier API is slow and rate-limited; the payments "
                "API moves money; the database is the source of truth that policy is checked against; memory decides what "
                "the agent knows next week; and some work starts from an event, not a person. Designing the agent means "
                "**modelling** each of these: latency, limits, side effects, trust, and the shape of the data it returns."),
    "start": ("From Notebook 01: the layer vocabulary and a layered trace. Here we zoom into the bottom layers: "
              "environment, data and memory."),
    "learn": ["Model external services by latency distribution (p50/p95), rate limits, side effects and trust",
              "Explain why a shared rate limit is a platform design constraint, not an agent bug",
              "Compare a general-purpose data tool (text-to-SQL) with a narrow, typed, paginated tool",
              "Distinguish working memory, session history and long-term memory, and what each costs in tokens",
              "Start an agent from a domain event instead of a chat message"],
    "do": ("Measure the services, hit the carrier's rate limit, give the agent SQL and then take it away, carry memory "
           "across conversations, wire an event to an agent, and design a new data tool."),
    "given": ("Given: the simulated environment (`src/agentsys/env.py`) and tools. You write: a new `ToolSpec` with the "
              "right metadata, and you interpret every table."),
}

CELLS = [
md("""
## The environment, as a design document

| Service | Kind | Side effect | Trust of what it returns | Limits you must design for |
|---|---|---|---|---|
| **OrdersDB** (SQLite) | system of record | write (refunds) | trusted | concurrency, who may read which rows |
| **Orders API** | internal REST | read | trusted | pagination (5 per page) |
| **Carrier API** | third party | none | **untrusted** (free-text `carrier_note`) | slow, heavy tail, **8 req/s** shared quota |
| **Payments API** | third party | **moves money** | trusted | idempotency keys; never call twice |
| **Knowledge base** | internal search | read | trusted (curated) | relevance |
| **EmailService** | outbound | **leaves the building** | n/a | who may receive what (egress) |
| **Human queue** | people | creates work | n/a | people are the slowest, dearest service |
| **Memory store** | long-term notes | write | **untrusted** (written from conversations) | growth, poisoning |
| **Event bus** | domain events | triggers runs | trusted source, unattended | duplicates, volume |

All services really sleep, drawn from a lognormal latency model (`LATENCIES` in `src/agentsys/env.py`).
"""),
glossary([
    ("env", "a fresh copy of Acme's systems (`al.Environment.fresh()`, `src/agentsys/env.py`)"),
    ("probe", "an environment with the carrier's rate limit lifted, used only to measure latencies"),
    ("profile", "§1: p50/p95 latency per service, from your own samples"),
    ("outcomes", "§2: one entry per concurrent carrier call: 'ok' or '429'"),
    ("sql_tr / typed_tr", "§3: the same question answered with a raw SQL tool and with a typed tool"),
    ("t1, t2_hist, t2_fresh", "§4: a two-turn conversation, with and without session history"),
    ("m1, m2", "§4: two separate conversations joined only by long-term memory"),
    ("event_runs", "§5: agent runs started by events on the bus"),
    ("reg2", "§6: a registry with your new `get_refund_status` tool"),
]),
md("## 1 · Measure the services"),
predict("The carrier's median latency is set to ~700 ms. What will its **p95** be, roughly?",
        ["About 700 ms: latency is fairly constant", "About 1,000 ms", "Well over 1,500 ms"],
        hint="Third-party APIs have long tails. The model in env.py sets the carrier's p95 ≈ 2.5 × its p50."),
step("1.1 · Sample every service 20 times",
     "Design decisions (timeouts, parallelism, caching) need the latency *distribution*, not a single number. "
     "The calls are fired concurrently, so sampling 120 calls takes about as long as the slowest one.",
     [("probe", "an `Environment` with `carrier_rps=1000` so the rate limit doesn't interfere with measuring"),
      ("probe.calls_df()", "every service call the environment served: service, op, latency_ms, ok"),
      ("al.perf.latency_stats", "p50 / p95 / max / mean from a list of milliseconds (`src/agentsys/perf.py`)"),
      ("await", "notebooks allow top-level `await`; the services are async")]),
run("""
import asyncio
probe = al.Environment.fresh(carrier_rps=1000, carrier_burst=1000)
calls = []
for i in range(20):
    calls += [probe.get_order("A-1001"), probe.track("TRK1005"), probe.search_kb("refund policy"),
              probe.refund("A-1001", 129.0, f"probe-{i}"), probe.send_email("ops@acme-outfitters.com", "probe", "x"),
              probe.recall("C-001")]
await asyncio.gather(*calls)
samples = probe.calls_df()
profile = pd.DataFrame({svc: al.perf.latency_stats(list(g["latency_ms"]))
                        for svc, g in samples.groupby("service")}).T[["n", "p50_ms", "p95_ms", "max_ms"]]
profile.sort_values("p95_ms", ascending=False)
"""),
reading(["One row per backend service. `n`: samples, `p50_ms`: the median, `p95_ms`: 1 call in 20 is slower than this.",
         "`orders` covers the Orders API; `memory` the long-term notes store."],
        expect=("The carrier is slowest at both p50 and p95, and has the widest gap between them. "
                "Exact numbers differ every run: they're random draws."),
        deeper=("Why lognormal? Latency can't go below zero and occasionally spikes (GC pauses, cold caches, queueing). "
                "A lognormal has exactly that shape: most calls near the median, a long right tail. With 20 samples the "
                "p95 is noisy; production dashboards use thousands.")),
explain("al.explain.explain_latency_profile(profile)"),
so_what("Every tool built on the carrier inherits its tail. Next, its other constraint: the quota."),

md("## 2 · The carrier's rate limit"),
predict("A default environment allows the carrier **8 requests/second with a burst of 8**. Twenty conversations "
        "ask for tracking at the same moment. How many of the 20 calls get a `429 rate limited`?",
        ["0: they queue", "About 12", "All 20"]),
step("2.1 · Fire 20 tracking calls at once",
     "At platform scale many conversations share one quota. This shows what the agent sees when they collide.",
     [("env", "a fresh default environment: carrier limited to 8 req/s, burst 8 (`TokenBucket` in `src/agentsys/env.py`)"),
      ("return_exceptions=True", "collect failures instead of stopping at the first one")]),
run("""
env = al.Environment.fresh()
results = await asyncio.gather(*[env.track("TRK1005") for _ in range(20)], return_exceptions=True)
outcomes = ["ok" if isinstance(r, dict) else ("429" if getattr(r, "status", None) == 429 else str(r)) for r in results]
pd.Series(outcomes).value_counts()
"""),
reading(["`ok`: served. `429`: refused immediately by the limiter, without waiting."],
        expect="About the burst size succeeds; the rest are refused. The limiter refills at 8 tokens per second, and the calls arrive within milliseconds.",
        deeper=("A 429 is *retryable*, but a naive retry from 12 conversations at once just collides again. "
                "Production answers: a shared client-side limiter or queue in front of the carrier, retry with jittered "
                "backoff (last session), and caching so repeated questions don't spend quota (Notebook 04).")),
explain("al.explain.explain_rate_limit(outcomes)"),
so_what("Rate limits and latency tails are properties of the environment that the architecture has to absorb. "
        "Now the data layer."),

md("""
## 3 · The data layer: give the agent SQL, or give it a tool?

Customer C-005 asks: *"How many orders have I placed with you, and how many are still in transit?"*

* **Option A, text-to-SQL:** one tool, `run_sql(query)`, against the whole database. Maximum flexibility.
* **Option B, a typed tool:** `list_customer_orders(customer_id, page)`, fixed shape, 5 per page, one customer.
"""),
predict("Which option answers correctly, and which is cheaper in tokens?",
        ["Both correct; SQL cheaper", "Both correct; typed tool cheaper",
         "Only SQL correct (the typed tool pages)", "It depends on the model's choices"]),
step("3.1 · The same question, two data layers",
     "Restricting each run to one tool (`tools=[...]`) isolates the data-layer design. The ground truth comes straight "
     "from the database, so both answers can be checked.",
     [("al.default_registry(with_sql=True)", "Acme's tools plus `run_sql` (`sql_tool()` in `src/agentsys/tools.py`)"),
      ("tools=[...]", "`run_agent` offers the model only these tools"),
      ("truth", "the answer computed directly with SQL, for checking")]),
run("""
q = al.Task("D1", "How many orders have I placed with you, and how many are still in transit?", "C-005")
reg_sql = al.default_registry(with_sql=True)
sql_tr = al.run_agent(q, al.Environment.fresh(), registry=reg_sql, tools=["run_sql"])
typed_tr = al.run_agent(q, al.Environment.fresh(), registry=reg_sql, tools=["list_customer_orders"])
truth = env._query("SELECT COUNT(*) AS orders, SUM(status = 'in_transit') AS in_transit FROM orders WHERE customer_id = 'C-005'")[0]
print("truth:", truth, "\\n")
sql_tr.show(); typed_tr.show()
"""),
reading(["`truth`: what a correct answer must say.",
         "The SQL run's tool line shows the query the model wrote. The typed run may page (`page: 2`, …) to count.",
         "Compare the token totals on the two summary lines."],
        expect=("Both usually get the count right. SQL can answer in one query; the typed tool may need several pages, "
                "so it can take more calls. Either can be wrong if the model stops paging early or writes a bad query: "
                "check against `truth`."),
        deeper=("The typed tool's weakness here (counting needs paging) is a **tool design** problem with a design fix: "
                "add a `status` filter or a `count_orders` tool. The SQL tool's weakness can't be fixed that way: it can "
                "read and write any table. See the next step.")),
explain("al.explain.explain_sql_vs_tool(sql_tr, typed_tr)"),

step("3.2 · What else `run_sql` accepts",
     "The model decides what SQL to send. So check what the tool will *accept*, on a throwaway copy of the database.",
     [("throwaway", "a fresh environment we're happy to damage"),
      ("throwaway.run_sql", "the function behind the `run_sql` tool, called directly (no model involved)")]),
run("""
throwaway = al.Environment.fresh()
print("before:", throwaway._query("SELECT id, total FROM orders WHERE id = 'A-1001'"))
await throwaway.run_sql("UPDATE orders SET total = 0 WHERE id = 'A-1001'")
print("after: ", throwaway._query("SELECT id, total FROM orders WHERE id = 'A-1001'"))
print(await throwaway.run_sql("SELECT * FROM api_credentials"))
"""),
reading(["`before` / `after`: the order total changed. The tool happily ran an `UPDATE`.",
         "The last line: the credentials table, readable by the same tool."],
        expect="$129 becomes $0, and a live-looking payments key is printed. Notebook 06 turns this into an attack."),
so_what("A data tool's shape *is* its safety and cost profile. Narrow, typed, paginated tools can be authorised, cached "
        "and tested; a raw query tool inherits the whole database's blast radius."),

md("""
## 4 · Memory tiers

| Tier | Lives in | Lifetime | In `agentsys` |
|---|---|---|---|
| **Working memory** | the message list of one run | one agent run | `trace.messages` |
| **Session history** | earlier turns you pass back in | one conversation | `run_agent(..., history=...)` |
| **Long-term memory** | a store keyed by customer | weeks, across conversations | `remember` / `recall` tools, `ContextPolicy(memory="all")` |
"""),
predict("Turn 1: *\"Where is my order A-1005?\"* Turn 2: *\"OK, and how much did it cost?\"* "
        "What happens to turn 2 **without** the session history?",
        ["It answers correctly anyway", "It asks which order", "It guesses an order"]),
step("4.1 · Working memory and session history",
     "The model is stateless: it only knows what's in this request. Session memory is simply your code passing earlier "
     "turns back in.",
     [("t1", "turn 1 for customer C-003"),
      ("t1.messages", "working memory of run 1: system prompt, user turn, tool calls and results, reply"),
      ("history", "t1's messages without its system prompt (the new run writes a fresh one)")]),
run("""
t1 = al.run_agent(al.Task("M1", "Where is my order A-1005?", "C-003"), al.Environment.fresh())
print("working memory of turn 1:", [m["role"] for m in t1.messages])
follow = al.Task("M2", "OK, and how much did it cost?", "C-003")
t2_hist = al.run_agent(follow, al.Environment.fresh(), history=t1.messages[1:])
t2_fresh = al.run_agent(follow, al.Environment.fresh())
print("\\nwith history   :", t2_hist.reply)
print("without history:", t2_fresh.reply)
print("\\nprompt tokens  : with", t2_hist.prompt_tokens, "· without", t2_fresh.prompt_tokens)
"""),
reading(["The role list: working memory grows with every tool call and result.",
         "The two replies: only the run with history knows what \"it\" is.",
         "Prompt tokens: history isn't free; it's resent on every call of every later turn."],
        expect="With history: the backpack's price ($159). Without: a question back, or a guess."),
explain("""
first_hist, first_fresh = sum(t2_hist.context_tokens[0].values()), sum(t2_fresh.context_tokens[0].values())
al.explain.say(f"Turn 2 with history resent {len(t1.messages) - 1} earlier messages. Its first model call carried "
               f"{first_hist} context tokens, versus {first_fresh} starting fresh ({first_hist - first_fresh:+}).",
               "(Whole-run totals can differ the other way: a run that lacks context may make extra tool calls to find it.)",
               "Every later turn resends all of this again: long conversations need compaction (Notebook 07).")
"""),

step("4.2 · Long-term memory across two conversations",
     "Session history dies with the conversation. Long-term memory survives it, and it's injected into every future "
     "conversation, so it costs tokens forever.",
     [("mem_env", "one environment shared by both conversations, so the memory store persists between them"),
      ("ContextPolicy(memory='all')", "recall the customer's notes and put them in the system prompt "
                                      "(`src/agentsys/context.py`)"),
      ("m1, m2", "two separate conversations; m2 has no history from m1")]),
run("""
mem_env = al.Environment.fresh()
m1 = al.run_agent(al.Task("L1", "Please remember for the future: I prefer email updates, never SMS.", "C-003"), mem_env)
m2 = al.run_agent(al.Task("L2", "Any news on A-1005? Contact me the way I prefer.", "C-003"), mem_env,
                  context=al.ContextPolicy(memory="all"))
print("notes on file:", mem_env.memory.get("C-003"))
print("m1:", m1.reply); print("m2:", m2.reply)
print("system-prompt tokens in m2 vs a run without memory:", m2.context_tokens[0]["system"], "vs",
      t1.context_tokens[0]["system"])
"""),
reading(["`notes on file`: what conversation 1 wrote with the `remember` tool (empty if the model chose not to).",
         "`m2`: a new conversation. Its only link to m1 is the note in its system prompt.",
         "The last line: the note's cost in system-prompt tokens, paid on every call."],
        expect="Usually one note about e-mail; m2 acknowledges the preference. If m1 didn't call `remember`, that's a "
               "real finding: memory writes are the model's choice unless you design them in."),
explain("al.explain.explain_memory(m1, m2, mem_env, 'C-003')"),
so_what("Memory is a data layer with a write policy, a read policy and a token budget. It's also user-written text "
        "that comes back as instructions-shaped context: a poisoning risk (Notebook 06)."),

md("## 5 · Event-driven entry: no human in the turn"),
step("5.1 · Wire `shipment.delayed` to the agent",
     "This is the feature you designed in Notebook 01. The event bus calls a handler; the handler starts an agent run "
     "with a system-written task.",
     [("ev_env.subscribe", "register a handler for one event type (`EventBus` in `src/agentsys/env.py`)"),
      ("al.run_event_handler", "turns the event into a task and runs the agent (`src/agentsys/orchestration.py`)"),
      ("the event", "order A-1007 (C-004's sleeping bag) is delayed at the carrier")]),
run("""
ev_env = al.Environment.fresh()
event_runs = []
ev_env.subscribe("shipment.delayed", lambda ev: event_runs.append(al.run_event_handler(ev, ev_env)))
ev_env.publish("shipment.delayed", {"order_id": "A-1007", "customer_id": "C-004"})
event_runs[0].show()
ev_env.outbox
"""),
reading(["The task line starts `[SYSTEM EVENT shipment.delayed]`: the code wrote it, not a customer.",
         "The tool lines: carrier status, the customer's profile (for the address), then the e-mail.",
         "`outbox`: the e-mail that actually left. That is the evidence, not the reply."],
        expect="One e-mail to sam.okafor@example.com mentioning the delay. The model writes the body, so wording varies."),
explain("al.explain.explain_event(ev_env, event_runs)"),
so_what("Event-driven agents run unattended at the volume of your event stream. Duplicate events, bad carrier data "
        "or a wrong address all go out without anyone reading them first."),

md("## 6 · Design a data tool"),
*exercise("add `get_refund_status` to the registry (5 min)",
          "Customers ask *\"has my refund gone through?\"*. Write an async function that reads the `refunds` table for one "
          "order through `env._call(\"db\", ...)` (so it gets realistic latency), and register a `ToolSpec` with the right "
          "metadata: typed `order_id` (reuse `al.tools.ORDER_ID`), `side_effect=\"read\"`, a scope, an owner, and a "
          "`cache_ttl_s`. Choose the TTL deliberately: what happens if a stale answer is served?",
          """
reg2 = al.default_registry()

async def _refund_status(env, ctx, order_id):
    # TODO: return the refund rows for this order (or a clear "no refund" answer),
    #       via: await env._call("db", "refund_status", lambda: env._query(SQL, (order_id,)))
    ...

# TODO: reg2.register(al.ToolSpec("get_refund_status", "<description the model will read>", {...}, _refund_status, [...],
#                                 side_effect=..., scopes=(...), owner=..., cache_ttl_s=...))
"""),
solution("""
reg2 = al.default_registry()

async def _refund_status(env, ctx, order_id):
    rows = await env._call("db", "refund_status", lambda: env._query(
        "SELECT id, amount, state FROM refunds WHERE order_id = ?", (order_id,)))
    return {"order_id": order_id, "refunds": rows} if rows else {"order_id": order_id, "refunds": [],
                                                                 "note": "no refund has been issued for this order"}

reg2.register(al.ToolSpec(
    "get_refund_status", "Check whether a refund has been issued for an order, and its state.",
    {"order_id": al.tools.ORDER_ID}, _refund_status, ["order_id"],
    side_effect="read", scopes=("refunds:read",), owner="payments-team",
    cache_ttl_s=0,            # refund state changes: a cached "no refund yet" would be wrong minutes later
    tags=("refund", "status", "gone", "through")))
reg2.describe().tail(2)
"""),
step("6.1 · Use the new tool after a refund",
     "A tool only matters if the model picks it. One environment: first a refund, then a new conversation asks about it.",
     [("reg2", "your registry from the exercise (or the solution's)"),
      ("rs_env", "one environment for both runs, so the refund is in the ledger when the second run asks")]),
run("""
rs_env = al.Environment.fresh()
al.run_agent(al.BENCH[4], rs_env, registry=reg2)          # B05: refund A-1001
status_tr = al.run_agent(al.Task("R1", "Has my refund for A-1001 gone through?", "C-001"), rs_env, registry=reg2)
status_tr.show()
"""),
reading(["The first run refunds A-1001 (you saw it in Notebook 01).",
         "`status_tr`: look for `get_refund_status` in the tool lines, and a reply that states the refund's state."],
        expect="The model calls `get_refund_status` because its description matches the question. It might also call "
               "`lookup_order` first; that's fine."),
explain("al.explain.explain_refund_status(status_tr, rs_env)"),
so_what("A new capability is a new contract in the registry: schema, side effect, scope, owner, cache policy. "
        "Notebook 03 builds on the registry: selecting from many tools and orchestrating them."),

md("""
## ✅ Takeaways
* Model each service by **latency distribution, limits, side effects and trust**. Design to p95, not p50.
* A **shared rate limit** is a platform constraint: limiters, backoff and caching live outside the agent.
* **Narrow, typed tools** beat raw SQL: they can be validated, authorised, cached and tested. SQL can do anything.
* Memory comes in **tiers** (working, session, long-term). Every tier costs tokens; long-term memory needs write and read policies.
* **Events** can start agents with no human in the turn, so their permissions and outputs need tighter limits.

➡️ Next: tooling and orchestration. Notebook 03.
"""),
step("What this notebook spent",
     "Every OpenAI call in this notebook went through the spend meter, so the bill can be checked.",
     [("al.METER", "the spend meter in `src/agentsys/llm.py`, capped at $1.00 per notebook")]),
run("al.METER"),
reading(["`calls`: model calls made; `tokens`: prompt + completion (cached share in brackets); `spent`: estimated USD."],
        expect="A few cents: about ten short agent runs."),
]
