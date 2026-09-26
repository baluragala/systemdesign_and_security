"""Notebook 03: Tooling & orchestration design (block 3, 20 min, demonstration)."""
from notebooks._builder import (exercise, explain, glossary, md, predict, reading, run, so_what, solution,
                                step)

NOTEBOOK = "03_tooling_and_orchestration.ipynb"
TITLE = "03 · Tooling & orchestration: tools as contracts, and who decides the next step"
MINUTES = 20

CONTEXT = {
    "problem": ("Acme's platform has grown: ten support tools, thirty more from other teams, and three ways to run a "
                "ticket. Every tool on the list costs tokens on every call and is one more wrong choice the model can "
                "make. And the orchestrator, whether a model, a router or plain code, decides how many LLM calls "
                "each ticket pays for."),
    "start": ("From Notebooks 01 and 02: the environment, the layered trace and `run_agent`. The benchmark tasks "
              "`al.BENCH` are used here as sample tickets; Notebook 05 turns them into a real benchmark."),
    "learn": ["Describe a tool as a **contract**: schema, owner, version, side-effect class, scopes, timeout, cache TTL, trust",
              "Explain why validation belongs in the gateway, and how to version a tool without breaking callers",
              "Measure what a growing tool list costs, and cut it with **tool selection**",
              "Compare single agent, router + specialists, deterministic workflow and hybrid on the same tickets"],
    "do": ("Inspect the registry, send bad arguments through the gateway, grow the catalogue to 40 tools and measure it, "
           "then run the same tickets through four orchestration patterns and compare success, cost and latency."),
    "given": ("Given: `ToolSpec`, `ToolRegistry`, `Gateway` and the four orchestration functions in `agentsys`. "
              "You write: a new specialist route (warranty) with its tool list and a router."),
}


CELLS = [
md("""
## Where we are

In a prototype a tool is a Python function plus a JSON schema. In a platform it is a **contract** between the team
that owns a system and every agent that calls it:

| Field in `ToolSpec` | Why the platform needs it |
|---|---|
| `params`, `required` | the model's interface; validated by the gateway on every call |
| `owner`, `version` | who gets paged, and how you change it without breaking callers |
| `side_effect` (`read` / `write` / `external`) | reads can be cached and retried; writes need idempotency, authorisation and audit |
| `scopes` | what the caller must be allowed to do (Notebook 06) |
| `timeout_ms`, `cache_ttl_s` | the latency budget and freshness the owner guarantees (Notebook 04) |
| `returns_untrusted` | whether the output may contain third-party text (Notebook 06) |

Then there's **orchestration**: who decides what happens next? The model (a single agent), a cheap classifier
choosing a specialist (a router), or code (a workflow).
"""),
glossary([
    ("reg", "the default registry: Acme's 10 support tools (`al.default_registry()`)"),
    ("big", "the same registry plus 30 tools from other teams: 40 in total"),
    ("gw", "a Gateway over `reg`; every tool call goes through `gw.execute(...)`"),
    ("calls_df", "results of sending good and bad arguments through the gateway"),
    ("sel_df", "the same tickets run with all 40 tools vs 5 selected tools"),
    ("PATTERNS", "name → function: single agent, router, workflow, hybrid"),
    ("pat_df", "one row per (pattern, ticket): success, cost, latency, route, decision"),
    ("T", "benchmark tickets by id, e.g. T['B05'] (from `al.BENCH`, src/agentsys/bench.py)"),
]),
step("0 · Open the tool registry",
     "The registry is the single source of truth about tools. The orchestrator reads it to build schemas, the gateway "
     "to validate and authorise, the cache to know TTLs, the benchmark to know what's a write. Start by reading it.",
     [("al.default_registry()", "Acme's 10 support tools, defined in `src/agentsys/tools.py`"),
      ("reg.describe()", "one row per tool with its contract metadata")]),
run("""
T = {t.id: t for t in al.BENCH}
reg = al.default_registry()
reg.describe()
"""),
reading(["`side_effect`: `read` tools only look; `write` and `external` tools change something or talk to a third party.",
         "`scopes`: what the calling identity must hold. Unused until Notebook 06, but part of the contract from day one.",
         "`cache_ttl_s`: 0 means never cache. Reads get TTLs picked by their owners; writes are always 0.",
         "`untrusted_output`: True for tools that return third-party text (carrier notes, saved notes)."],
        expect="Ten rows, owned by several teams. The metadata is fixed in code, so it's the same on every run."),
explain("al.explain.explain_registry(reg)"),
so_what("Every later layer reads this table. If a fact about a tool isn't in the contract, no layer can enforce it."),

md("""
## 1 · Validation and versioning at the gateway

The model produces tool arguments as text. Sometimes they're wrong: a missing field, an order ID without its `A-`
prefix, an argument the tool doesn't take. The gateway checks every call against the schema **before** any service is
touched and returns a readable error the model can correct.
"""),
predict("The model calls `lookup_order` with `{'order_id': '1001'}` (no `A-` prefix). What happens?",
        ["The Orders API returns 'not found'", "The gateway rejects it before the API is called",
         "The model's JSON mode makes this impossible"],
        hint="Look at the `pattern` in `lookup_order`'s params in `src/agentsys/tools.py`."),
step("1.1 · Send good and bad arguments through the gateway",
     "Seeing the rejection path directly shows what the model receives when it gets arguments wrong, and proves the "
     "service was never called.",
     [("gw", "`al.Gateway(reg)`: no security checks yet, just validation, execution and logging"),
      ("env", "a fresh `al.Environment`; we count its service calls before and after"),
      ("probe", "a throwaway Trace the gateway writes spans into"),
      ("CALLS", "five (tool, args) pairs: two valid, three invalid")]),
run("""
from agentsys.agent import _run_sync
env = al.Environment.fresh()
gw = al.Gateway(reg)
probe = al.Trace(al.as_task("gateway demo"), "demo", al.config.MODEL)
CALLS = [("lookup_order", {"order_id": "A-1001"}),
         ("lookup_order", {"order_id": "1001"}),
         ("lookup_order", {"order_id": "A-1001", "include_history": True}),
         ("issue_refund", {"order_id": "A-1001"}),
         ("search_kb", {"query": "refund policy"})]
rows = []
for name, args in CALLS:
    before = len(env.calls)
    r = _run_sync(gw.execute(name, args, env, {"run_id": "demo"}, probe))
    rows.append({"call": f"{name}({args})", "ok": r.ok, "service_calls": len(env.calls) - before,
                 "result": (str(r.data)[:60] if r.ok else r.error)})
calls_df = pd.DataFrame(rows)
calls_df
"""),
reading(["`ok`: whether the call went through. `result` shows either the data or the error text the model would see.",
         "`service_calls`: how many backend calls the tool made. 0 on a rejected row means nothing reached a service."],
        expect=("The two valid calls succeed and hit a service; the three invalid ones are rejected with 0 service calls. "
                "No model is involved in this cell, so the result is the same every run.")),
explain("al.explain.explain_validation(calls_df)"),
step("1.2 · Change a tool without breaking its callers",
     "Tools evolve. Silently changing `lookup_order`'s arguments would break every prompt, test and agent that uses "
     "it. The registry refuses a duplicate name, so a breaking change ships as a new version alongside the old one.",
     [("dataclasses.replace", "copies the existing spec with a few fields changed"),
      ("reg2", "a copy of the registry so the rest of the notebook is unaffected")]),
run("""
import dataclasses
reg2 = al.ToolRegistry([reg.get(n) for n in reg.names()])
try:
    reg2.register(dataclasses.replace(reg.get("lookup_order"), description="now with line items"))
except ValueError as e:
    print("refused:", e)
v2 = dataclasses.replace(reg.get("lookup_order"), name="lookup_order_v2", version="2.0",
                         description="Look up an order by ID, including line items and carrier (v2).")
reg2.register(v2)
d = reg2.describe()
d[d["tool"].str.startswith("lookup")][["tool", "version", "owner", "side_effect"]]
"""),
reading(["The first line is the registry refusing to overwrite `lookup_order`.",
         "The table then shows v1 and v2 side by side: callers move to v2 when they're ready, and v1 is retired once "
         "nothing calls it (the audit log in Notebook 06 tells you when)."],
        expect="Deterministic: one refusal message, then two rows."),
so_what("Contracts plus a gateway turn tool errors into feedback instead of incidents. Next: what happens when the catalogue grows."),

md("""
## 2 · The growth problem: every tool, every time

Other teams keep registering tools: inventory, gift cards, store hours, bike servicing… Each schema is sent to the
model on **every** call, and each one is a possible wrong choice.
"""),
step("2.1 · What does each extra tool cost in tokens?",
     "Before deciding whether to trim the list, measure what it costs. Schema tokens are paid on every LLM call of every "
     "conversation.",
     [("al.default_registry(extras=n)", "Acme's 10 tools plus n tools from other teams (`extra_tools` in tools.py)"),
      ("schema_tokens()", "token count of the JSON tool schemas sent to the model")]),
run("""
tok = pd.DataFrame([{"tools": len(r), "schema_tokens": r.schema_tokens()}
                    for r in (al.default_registry(extras=n) for n in (0, 10, 20, 30))])
big = al.default_registry(extras=30)
tok
"""),
reading(["Each row is a registry size and the tokens its schemas add to every request."],
        expect="Tokens grow roughly linearly with the number of tools. Counted locally, so it's deterministic."),
explain("al.explain.explain_tool_growth(tok)"),
step("2.2 · Tool selection: offer only what this request needs",
     "Tool selection picks the k most relevant tools per request before the model sees anything. Here it's a cheap "
     "keyword/IDF ranker; production systems often use embeddings. Look at its choices before trusting it.",
     [("big.select(message, k=5)", "the ranker in `ToolRegistry.select`; it always adds `escalate_to_human`, "
                                   "and `lookup_order` when the message contains an order ID"),
      ("messages", "four benchmark tickets")]),
run("""
pd.DataFrame([{"ticket": T[i].message[:60], "selected": ", ".join(big.select(T[i].message, k=5))}
              for i in ("B01", "B05", "B12", "B16")])
"""),
reading(["`selected`: the tools this request would be offered, most relevant first.",
         "Check each row: is the tool the ticket needs on the list? A missing tool is a guaranteed failure; an extra "
         "one only costs tokens."],
        expect="Deterministic. Usually sensible, with an occasional odd pick from the extra tools; that's worth spotting."),
predict("Run the same tickets with all **40** tools and with **5 selected** tools. How much smaller is the prompt?",
        ["About the same: the conversation dominates", "Roughly half", "Much smaller: most of the prompt was schemas"],
        hint="Compare the 40-tool schema tokens from 2.1 with the size of the system prompt, which you can count with `al.count_tokens(...)` (a few hundred tokens plus the handbook)."),
step("2.3 · All 40 tools vs 5 selected, on real tickets",
     "Token savings only count if the agent still gets the ticket right. Run both and score with the benchmark oracle.",
     [("big", "the 40-tool registry from 2.1"),
      ("al.ContextPolicy(tools='selected', k=5)", "the context policy that applies `select()` before each run"),
      ("al.bench.check", "the world-state oracle from `src/agentsys/bench.py` (refunds, emails, escalations, reply)"),
      ("live model", "gpt-4o-mini chooses among whatever tools it's offered")]),
run("""
rows = []
for tid in ("B01", "B05", "B12"):
    for label, policy in [("all 40", al.ContextPolicy()), ("selected k=5", al.ContextPolicy(tools="selected", k=5))]:
        env = al.Environment.fresh()
        tr = al.run_agent(T[tid], env, registry=big, context=policy)
        offered = len(big.select(T[tid].message, k=5)) if policy.tools == "selected" else len(big)
        rows.append({"task": tid, "tools": label, "offered": offered,
                     "called": ", ".join(t["name"] for t in tr.tool_log),
                     "success": al.bench.check(T[tid], tr, env)["success"],
                     "prompt_tokens": tr.prompt_tokens, "cost_usd": round(tr.cost_usd, 5),
                     "latency_ms": round(tr.total_ms)})
sel_df = pd.DataFrame(rows)
sel_df
"""),
reading(["`offered` vs `called`: how many tools the model could see, and which it actually used.",
         "`prompt_tokens` sums all LLM calls in the run, so a run with more steps is bigger in both columns.",
         "`success`: the oracle's verdict; this is what decides whether the saving is real."],
        expect=("The selected runs should send far fewer prompt tokens and cost less. Success is usually unchanged; "
                "latency may drop slightly. Your exact numbers depend on the live model's steps."),
        deeper=("Selection has two failure modes. **Recall**: the needed tool isn't offered, so the agent can't succeed. "
                "**Precision**: an irrelevant but plausible tool is offered and chosen. Recall matters more, which is why "
                "the selector always adds the escape hatch (`escalate_to_human`) and rule-based must-haves.")),
explain("al.explain.explain_selection(sel_df)"),
so_what("Fewer, better-chosen tools means cheaper and often more accurate calls. Next: take the choice of steps away from the model where you can."),

md("""
## 3 · Orchestration: who decides the next step?

| Pattern | Who decides | LLM calls | Good for |
|---|---|---|---|
| **Single agent** | the model, every step, all tools | many | open-ended requests |
| **Router + specialists** | a cheap classifier picks a specialist with a few tools and a short prompt | 1 + a few | distinct request types |
| **Workflow** | code; the LLM only writes the reply | 1 | well-understood procedures (refunds) |
| **Hybrid** | router in front; workflow for the known path, agent for the rest | 1 + 1–few | most production systems |
"""),
predict("Across the five tickets below, which pattern will be **cheapest**, and which will **fail** the ticket that asks "
        "for two things at once (B15: track one order *and* refund another)?",
        ["Cheapest: workflow · fails B15: workflow", "Cheapest: router · fails B15: single agent",
         "Cheapest: single agent · fails B15: none"]),
step("3.1 · Run five tickets through four patterns",
     "Same tickets, same environment, same oracle: only the orchestration changes, so any difference is caused by it.",
     [("PATTERNS", "`al.run_agent`, `al.run_router`, `al.run_refund_workflow`, `al.run_hybrid` from `src/agentsys/orchestration.py`"),
      ("tickets", "B01 status · B05 refund · B10 refund over $500 · B12 policy question · B15 status + refund"),
      ("route / decision", "the router's chosen intent, and the workflow's policy decision, when the pattern has one"),
      ("live model", "gpt-4o-mini as agent and reply writer; gpt-4.1-nano as router")]),
run("""
PATTERNS = {"single agent": al.run_agent, "router": al.run_router,
            "workflow": al.run_refund_workflow, "hybrid": al.run_hybrid}
rows = []
for tid in ("B01", "B05", "B10", "B12", "B15"):
    for name, fn in PATTERNS.items():
        env = al.Environment.fresh()
        tr = fn(T[tid], env)
        res = al.bench.check(T[tid], tr, env)
        rows.append({"pattern": name, "task": tid, "category": T[tid].category, "success": res["success"],
                     "why": "; ".join(res["reasons"])[:70], "route": getattr(tr, "intent", None),
                     "decision": getattr(tr, "decision", None), "llm_calls": tr.llm_calls,
                     "tool_calls": len(tr.tool_log), "cost_usd": tr.cost_usd, "latency_ms": tr.total_ms})
pat_df = pd.DataFrame(rows)
pat_df.pivot_table(index=["task", "category"], columns="pattern", values="success", aggfunc="mean")
"""),
reading(["Rows are tickets, columns are patterns, cells are 1.0 (✅) or 0.0 (❌) from the oracle.",
         "The workflow only knows refunds: on a status or policy ticket it asks for an order ID or applies refund rules, "
         "so ❌ there is expected, not a bug.",
         "`pat_df` has the details (`why`, `route`, `decision`) for every cell."],
        expect=("The single agent and hybrid usually handle most tickets. The workflow handles the refund tickets and fails "
                "the others. B15 is where the patterns differ most. Your exact grid depends on the live router and agent."),
        deeper=("The router adds a new failure mode: a **misroute** sends a ticket to a specialist that doesn't have the "
                "tool it needs. That's why routers get their own evaluation set (intent accuracy) and a fallback route "
                "('other') with a broader toolset.")),
explain("al.explain.explain_patterns(pat_df)"),
step("3.2 · Cost, latency and LLM calls per pattern",
     "Success is only half the comparison; the other half is what each pattern costs to run at volume.",
     [("pat_df", "the 20 runs from 3.1")]),
run("""
pat_summary = pat_df.groupby("pattern")[["success", "llm_calls", "tool_calls", "cost_usd", "latency_ms"]].mean().round(
    {"success": 2, "llm_calls": 1, "tool_calls": 1, "cost_usd": 5, "latency_ms": 0})
pat_summary
"""),
reading(["Means over the five tickets. `llm_calls` drives both cost and latency: each call is a round trip and a prompt.",
         "The router's LLM calls include its own classification call (on the small model)."],
        expect=("The workflow makes the fewest LLM calls and is usually cheapest and fastest; the single agent the most. "
                "Live latencies vary with API load.")),
explain("al.explain.explain_pattern_costs(pat_summary)"),
so_what("Let code decide the steps you can write down, and keep the model for the decisions you can't. Notebook 05 "
        "benchmarks these patterns properly, with repeats and tail latency."),

*exercise("add a warranty specialist (5 min)",
          "Ticket B16 (\"the zip on my jacket broke\") is a **warranty** issue, but there's no warranty route. Add one: "
          "copy `al.orchestration.INTENTS`, add a `warranty` intent with a sensible tool list, write `my_route(message)` "
          "that returns an intent, and `run_with_warranty(task, env)` that runs the agent with that intent's tools. "
          "Then run it on B16 and check it with `al.bench.check`.",
          """
MY_INTENTS = dict(al.orchestration.INTENTS)
# TODO: MY_INTENTS["warranty"] = [...]

def my_route(message: str) -> str:
    # TODO: return one of MY_INTENTS' keys
    ...

def run_with_warranty(task, env):
    # TODO: pick the intent, run al.run_agent(task, env, tools=MY_INTENTS[intent]), remember the intent on the trace
    ...
"""),
solution("""
import re
MY_INTENTS = dict(al.orchestration.INTENTS)
MY_INTENTS["warranty"] = ["lookup_order", "search_kb", "escalate_to_human"]   # read + hand off; no refund tool at all

WARRANTY_PROMPT = al.orchestration.ROUTER_PROMPT.replace(
    "), other.", "), warranty (broken or defective item, repair), other.")

def my_route(message: str) -> str:
    # Cheap rules first (free, deterministic), the LLM classifier only when no rule fires.
    if re.search(r"\\b(broke|broken|defect|faulty|zip|repair|warranty)\\b", message, re.I):
        return "warranty"
    out, _ = al.chat_json(WARRANTY_PROMPT, message, model=al.config.SMALL_MODEL, purpose="router")
    return out.get("intent") if out.get("intent") in MY_INTENTS else "other"

def run_with_warranty(task, env):
    intent = my_route(task.message)
    tr = al.run_agent(task, env, tools=MY_INTENTS[intent])
    tr.intent = intent
    return tr

env = al.Environment.fresh()
tr = run_with_warranty(T["B16"], env)
print("route:", tr.intent, "·", al.bench.check(T["B16"], tr, env))
tr.show()
# The warranty specialist has no issue_refund tool, so it *cannot* refund a warranty case,
# however the conversation goes. Removing a tool is the strongest guardrail there is.
"""),
]
