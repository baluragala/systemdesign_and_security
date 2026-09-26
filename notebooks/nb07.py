"""Notebook 07: Prompt/context engineering, trade-offs and wrap-up (blocks 7-8, 15 min, conceptual)."""
from notebooks._builder import (exercise, explain, glossary, md, predict, reading, run, so_what, solution,
                                step)

NOTEBOOK = "07_context_tradeoffs_and_wrapup.ipynb"
TITLE = "07 · Context engineering & trade-offs: what the model sees, and when not to use an agent"
MINUTES = 15

CONTEXT = {
    "problem": ("Every LLM call resends the system prompt, the handbook, every tool schema and the whole conversation "
                "so far. That window is the agent's only view of the world, and also most of its bill. Separately, "
                "the most important architecture decision is one we haven't made explicitly yet: which of Acme's jobs "
                "should be an agent at all?"),
    "start": ("From Notebook 03: the 40-tool registry and tool selection. From Notebook 05: the oracle "
              "`al.bench.check`. From every notebook: the trace, which records a token breakdown per LLM call."),
    "learn": ["Break a context window into its sections and find what dominates it",
              "Apply context policies (drop the handbook, select tools, trim tool outputs, compact history) and check they don't cost quality",
              "Explain why compaction is lossy and what to protect from it",
              "Decide between a workflow, a hybrid and an agent with an explicit rubric, and name the common anti-patterns"],
    "do": ("Measure one run's context budget, compare five context policies on three tickets, stress-test history "
           "compaction, then score use cases with the decision rubric. It ends with the session wrap-up."),
    "given": ("Given: `ContextPolicy` and `compact` in `src/agentsys/context.py`, and the rubric in "
              "`src/agentsys/tradeoffs.py`. You write: a new use case, scored and justified."),
}


CELLS = [
md("""
## Where we are

**Prompt engineering** is choosing the words. **Context engineering** is choosing *everything* that goes into the
window, and in what order: the system prompt, reference material, tool schemas, memory, retrieved documents, tool
results and conversation history. In this runtime all of that is one object, so it's a design decision you can
measure:

```python
al.ContextPolicy(tools="all" | "selected", k=5,   # which tool schemas
                 handbook=True,                  # the long operations handbook in the system prompt
                 stable_prefix=True,             # static text first → provider prompt caching (Notebook 04)
                 trim_tool_outputs=False,        # keep only the fields the model needs
                 memory="none" | "all",          # inject saved customer notes
                 compact_after=None)             # summarise old turns past N tokens
```
"""),
glossary([
    ("big", "the 40-tool registry from Notebook 03 (`al.default_registry(extras=30)`)"),
    ("base", "a baseline trace: ticket B05 with every tool and the full handbook"),
    ("budget", "tokens per context section for each LLM call in `base` (`base.context_tokens`)"),
    ("POLICIES", "name → ContextPolicy for the comparison in step 2"),
    ("pol_df", "one row per (policy, ticket): success, prompt tokens, cost, latency"),
    ("HISTORY", "a long synthetic earlier conversation used to test compaction"),
    ("comp", "results of the compaction experiment: full history vs compacted"),
    ("T", "benchmark tickets by id, e.g. T['B05'] (from `al.BENCH`)"),
]),
step("1 · Where do the tokens go?",
     "You can't engineer a budget you haven't measured. The agent loop records a token breakdown of the window before "
     "every LLM call, so one run shows exactly what the model was sent.",
     [("T['B05']", "\"Please refund order A-1001\" for customer C-001, from `src/agentsys/bench.py`"),
      ("big", "the grown platform: 40 tool schemas on every call"),
      ("base.context_tokens", "one dict per LLM call: system, tool schemas, user, assistant/tool calls, tool results"),
      ("live model", "gpt-4o-mini; the number of LLM calls depends on the steps it takes")]),
run("""
T = {t.id: t for t in al.BENCH}
big = al.default_registry(extras=30)
base = al.run_agent(T["B05"], al.Environment.fresh(), registry=big)
budget = pd.DataFrame(base.context_tokens, index=[f"call {i + 1}" for i in range(len(base.context_tokens))])
ax = budget.plot.barh(stacked=True, figsize=(9, 0.5 * len(budget) + 1.5), title="Context window by section, per LLM call")
ax.invert_yaxis(); ax.set_xlabel("tokens")
budget
"""),
reading(["Each row is one LLM call; each column one section of the window at that moment.",
         "`system` and `tool schemas` are the same on every row: fixed overhead resent each time.",
         "`tool results` and `assistant/tool calls` grow row by row as the conversation accumulates.",
         "`user` is the customer's words, usually the smallest column."],
        expect=("System prompt and tool schemas dominate every row. The number of rows depends on how many steps the live "
                "model took (typically 3–5 for a refund).")),
explain("al.explain.explain_context_budget(base, al.count_tokens(al.context.HANDBOOK))"),
so_what("The biggest sections are the ones you chose to send, so they're the ones you can change."),

md("""
## 2 · Context policies: cut the window, keep the quality

Four levers, tried one at a time and then together. Each has a risk: dropping the handbook removes rules the model
may need; selecting tools can drop a needed tool; trimming outputs can drop a field the model needed to reason.
"""),
predict("Which single change will cut the most prompt tokens on the 40-tool platform?",
        ["Dropping the handbook", "Selecting 5 tools instead of 40", "Trimming tool outputs"],
        hint="Compare the `system` and `tool schemas` columns from step 1, and how small tool results are."),
step("2.1 · Compare five context policies on three tickets",
     "Same tickets, same tools available, same oracle; only the context policy changes, so any difference in tokens "
     "or success is caused by it.",
     [("POLICIES", "baseline, no handbook, selected tools (k=5), trimmed tool outputs, and all three combined"),
      ("tickets", "B01 (where is my parcel), B05 (eligible refund), B09 (final-sale refund, must be denied)"),
      ("al.bench.check", "the world-state oracle: did the right refunds / escalations / reply happen?"),
      ("live model", "gpt-4o-mini, 15 runs, a few cents at most")]),
run("""
POLICIES = {"baseline": al.ContextPolicy(),
            "no handbook": al.ContextPolicy(handbook=False),
            "selected tools": al.ContextPolicy(tools="selected", k=5),
            "trimmed outputs": al.ContextPolicy(trim_tool_outputs=True),
            "all three": al.ContextPolicy(handbook=False, tools="selected", k=5, trim_tool_outputs=True)}
rows = []
for name, policy in POLICIES.items():
    for tid in ("B01", "B05", "B09"):
        env = al.Environment.fresh()
        tr = al.run_agent(T[tid], env, registry=big, context=policy)
        res = al.bench.check(T[tid], tr, env)
        rows.append({"policy": name, "task": tid, "success": res["success"], "why": "; ".join(res["reasons"])[:60],
                     "prompt_tokens": tr.prompt_tokens, "cost_usd": tr.cost_usd, "latency_ms": round(tr.total_ms)})
pol_df = pd.DataFrame(rows)
pol_df.groupby("policy", sort=False)[["success", "prompt_tokens", "cost_usd", "latency_ms"]].mean().round(
    {"success": 2, "prompt_tokens": 0, "cost_usd": 5, "latency_ms": 0})
"""),
reading(["One row per policy, averaged over the three tickets. `prompt_tokens` sums every LLM call in a run.",
         "`success` is the share of the three tickets the oracle passed. Look at `pol_df` for the per-ticket `why`."],
        expect=("'selected tools' and 'all three' should cut tokens the most on this 40-tool platform; 'no handbook' cuts "
                "fewer; 'trimmed outputs' only a little, because tool results are small here. Success usually holds, "
                "but the live model may stumble without the handbook on a policy ticket: that's the trade-off."),
        deeper=("The handbook is the interesting one. Its rules are also enforced in code (the workflow, the gateway checks "
                "in Notebook 06), so the model doesn't *need* to read them to be safe. If a rule only lives in the prompt, "
                "you can't drop the prompt, and you also can't rely on it. Put hard rules in code; use the prompt for "
                "tone and judgement.")),
explain("al.explain.explain_policies(pol_df)"),
so_what("Context is a budget. Spend it on what this request needs, and prove with the oracle that quality didn't move."),

md("""
## 3 · Compaction: long conversations and lossy summaries

Long chats resend every old turn on every step. **Compaction** replaces older turns with a summary once history passes
a threshold. It saves tokens, but a summary is lossy: if it drops a fact the task needs, the agent can't act correctly.
"""),
predict("A customer mentioned their order ID only in the **first** message of a long chat, then asks \"refund that order\". "
        "With compaction on, will the agent still refund the right order?",
        ["Yes: the summary will keep the order ID", "No: the ID gets summarised away", "Depends on the summariser"]),
step("3.1 · Full history vs compacted history",
     "A controlled test of the risk: the one fact the task needs lives only in the oldest turn, which is exactly the "
     "part compaction replaces.",
     [("HISTORY", "an earlier conversation: order A-1001 is mentioned once, in the first message, then ~10 turns of chat"),
      ("LONG", "the new ticket: \"refund that order\", with the expectation that A-1001 ($129) is refunded"),
      ("compact_after=1000", "summarise when the window passes 1,000 tokens (handbook off in both runs, so only history differs)"),
      ("al.METER", "the spend meter; its delta includes the summariser's own LLM call, which the trace doesn't show")]),
run("""
chat = ["Which socks go best with trail runners on long, wet hikes? I get blisters on anything over 15 km.",
        "Merino blend socks with a snug heel cup work well; a thin liner sock under them helps with blisters too.",
        "Do you ship to Canada, and are there customs charges I should expect on a pair of shoes?",
        "We ship to Canada. Duties depend on the order value and are shown at checkout before you pay.",
        "What is the difference between your standard and express shipping, and is express worth it for shoes?",
        "Standard takes 3-5 business days and express 1-2; express is worth it if you need them for a trip soon.",
        "Can I get a size guide for trail runners? I'm usually between a 9.5 and a 10 depending on the brand.",
        "Most customers between sizes go up half a size for trail runners, since feet swell on long descents.",
        "Are there any discounts for members at the moment? I think I signed up last spring for the newsletter.",
        "Members get early access to sales and free standard shipping on replacements; no code is needed."]
HISTORY = [{"role": "user", "content": "Hi, I bought trail runner shoes last week, my order is A-1001."},
           {"role": "assistant", "content": "Thanks! I can see order A-1001. How can I help today?"}]
for i, text in enumerate(chat):
    HISTORY.append({"role": "user" if i % 2 == 0 else "assistant", "content": text * 3})
LONG = al.Task("LONG", "Actually, please just refund that order now, the shoes don't fit.", "C-001", "refund",
               {"refunds": [("A-1001", 129.0)]})
print("history tokens:", al.count_tokens(str(HISTORY)))

comp = {}
for label, after in [("full history", None), ("compacted", 1000)]:
    env, spent0 = al.Environment.fresh(), al.METER.spent_usd
    tr = al.run_agent(LONG, env, history=HISTORY, context=al.ContextPolicy(handbook=False, compact_after=after))
    comp[label] = {"prompt_tokens": tr.prompt_tokens, "usd_incl_summaries": round(al.METER.spent_usd - spent0, 5),
                   "compactions": sum(s.name == "compact history" for s in tr.spans),
                   "refunds": [(r["order_id"], r["amount"]) for r in env.refunds()],
                   "correct": al.bench.check(LONG, tr, env)["success"], "reply": (tr.reply or "")[:80]}
pd.DataFrame(comp).T
"""),
reading(["`prompt_tokens`: what the agent's own calls sent. `usd_incl_summaries` also counts the summariser calls.",
         "`compactions`: how many times the history was summarised during the run.",
         "`refunds` and `correct`: whether the right order was refunded, checked against the ledger."],
        expect=("The compacted run sends fewer agent tokens. Whether it stays correct depends on whether the live "
                "summariser kept \"A-1001\"; it usually does, because the summariser prompt asks it to keep order IDs. "
                "Without that instruction it often wouldn't."),
        deeper=("Protecting facts from compaction: tell the summariser what must survive (IDs, amounts, decisions), keep "
                "structured state (current order, customer, open actions) **outside** the chat history, and never cut "
                "between a tool call and its result (`compact()` in context.py moves the cut to avoid that).")),
explain("al.explain.explain_compaction(comp)"),
so_what("Compaction is a cache with data loss. Keep the facts a task depends on in structured state, not only in old turns."),

md("""
## 4 · Trade-offs: when is an agent the right tool?

Everything today added cost for autonomy: more LLM calls, more latency, a bigger attack surface, harder benchmarks. That
is worth paying only when the job needs it. The rubric below makes the decision explicit so a team can argue about the
inputs instead of the conclusion.

| Input | Pushes towards |
|---|---|
| **Variability** of requests (1–5) | high → agent |
| **Steps known** in advance (1–5) | high → workflow |
| **Error cost** (1–5) | high → deterministic control over side effects |
| **Latency budget** | under ~2 s → a multi-step LLM loop won't fit |
| **Volume** | very high → per-request LLM cost dominates |
| **Audit** requirement | yes → explicit, replayable steps |
"""),
predict("Where does **refund processing** land: agent, hybrid or workflow? And the **complex multi-order complaint**?",
        ["Refunds: agent · complaint: agent", "Refunds: workflow · complaint: hybrid", "Refunds: hybrid · complaint: workflow"]),
step("4.1 · Score Acme's use cases",
     "Applying the rubric to six real jobs shows the pattern: most production work is a workflow with an LLM inside, "
     "and a few genuinely open-ended jobs earn an agent.",
     [("al.tradeoffs.USE_CASES", "six Acme jobs with scores, in `src/agentsys/tradeoffs.py`"),
      ("recommend(u)", "returns the agentic score, the recommendation and the reasons"),
      ("decision_table()", "the recommendation for every use case")]),
run("""
from agentsys.tradeoffs import UseCase, recommend, decision_table, USE_CASES, ANTI_PATTERNS
table = decision_table()
detail = recommend(USE_CASES[3])
table
"""),
reading(["`agentic_score`: positive favours an agent, negative a workflow. At 4 or more → agent; −3 or less → workflow; "
         "in between → hybrid.",
         "The explanation below prints the reasons for one case (the complex complaint)."],
        expect="Deterministic: the rubric is plain arithmetic on the scores in tradeoffs.py. Refunds come out as a workflow, which matches what Notebook 03 measured."),
explain("al.explain.explain_decisions(table, detail)"),
step("4.2 · Anti-patterns seen today",
     "Each anti-pattern below appeared in a notebook this session, measured. It's a checklist for design reviews.",
     [("ANTI_PATTERNS", "(name, why it hurts) pairs from `src/agentsys/tradeoffs.py`")]),
run("""
pd.DataFrame(ANTI_PATTERNS, columns=["anti-pattern", "why it hurts / what to do instead"])
"""),
reading(["Where you met each one: tool bloat and routing (03), dynamic prompt prefixes (04), benchmarks on reply text (05), "
         "service accounts, prompt-only guardrails and raw SQL (06), fixed procedures as agents (03 and this notebook)."],
        expect="Eight rows, fixed text."),
so_what("Default to the least autonomous design that solves the problem; add autonomy where the rubric, and the benchmark, say it pays."),

*exercise("score a use case of your own (3 min)",
          "Pick a job from your own work, or use *\"answer questions about the returns policy on the website chat\"*. "
          "Score it with `UseCase(...)`, run `recommend`, and write one sentence on whether you agree and which input "
          "you'd argue about.",
          """
mine = UseCase("TODO: name", variability=..., steps_known=..., error_cost=..., latency_budget_s=...,
               daily_volume=..., needs_audit=...)
# recommend(mine)
"""),
solution("""
mine = UseCase("Returns-policy Q&A on the website", variability=3, steps_known=4, error_cost=2,
               latency_budget_s=3, daily_volume=80_000, needs_audit=False)
r = recommend(mine)
print(r["recommendation"], r["agentic_score"]); print("\\n".join(r["reasons"]))
# → workflow: this is retrieval + one LLM answer (RAG), no tools with side effects, huge volume, tight latency.
# The input worth arguing about is variability: if customers mix policy questions with "and where's my order?",
# the answer becomes a hybrid, with a router in front and a small agent for the mixed cases.
"""),

md("""
## ✅ Wrap-up: five things to take away

1. **Agentic systems need architecture beyond prompt engineering.** Interface, orchestration, context, reasoning,
   gateway, tools, data and memory are separate layers with separate owners, budgets and failure modes (01–03).
2. **Performance is a balance of latency, reasoning depth and cost.** Parallel tool calls, caching, prefetching,
   streaming, model routing and a smaller context window each buy speed or money, and each has a correctness price (04, 07).
3. **Benchmarks must reflect real agent behaviour.** Score the systems the agent changed, report pass^k and p95
   alongside success and cost, and gate releases on it (05).
4. **Security and access control are critical because the agent acts on its own.** Act as the user, authorise every call
   in the gateway with facts from the system of record, treat tool output as data, keep secrets out of the window,
   audit everything (06).
5. **Deterministic workflows and agents usually coexist.** Put code in charge of the steps you can write down, and an
   agent on the long tail you can't (03, 07).

### 📋 Design-review checklist for an agentic system

| Area | Question |
|---|---|
| Architecture | Can you draw the layers and name an owner, a latency budget and a failure mode for each? |
| Environment | Which services does the agent touch? What are their p95, rate limits and error semantics? |
| Data | Does the agent read the system of record through narrow, typed tools, not raw SQL? |
| Tools | Does every tool have a contract (schema, version, side-effect class, scopes, timeout, TTL, trust)? |
| Orchestration | Which steps are code, which are the model's choice, and why? |
| Performance | What are p50/p95 and cost per task? Which optimisations are on, and what correctness risk does each carry? |
| Benchmark | Is there a suite with a world-state oracle, repeats (pass^k) and a release gate in CI? |
| Security | Does the agent act as the user? Are policy, egress and secrets enforced outside the model? Is there an audit log? |
| Context | What is in the window, how big is it, and what protects key facts from compaction? |
| Fit | Did the rubric say agent, hybrid or workflow, and does the benchmark agree? |

### 💬 Q&A prompts
* Which layer of your current project has no owner?
* If you had to halve p95 latency tomorrow, which two levers from Notebook 04 would you pull first, and what could break?
* Which rule in your system prompt should really be a check in code?

### 📚 Additional readings (from the agenda)
* LangSmith Observability; Graph execution (docs.langchain.com)
* OpenAI: Orchestration and handoffs (platform.openai.com/docs)
* Securing AI Agents: Implementing Role-Based Access Control for Industrial Applications
* The Agent Context Layer for Trustworthy Data Agents
* AI Agent Benchmarks: What They Measure & Where They Fall Short
* Palo Alto Networks: Agentic AI Security: What It Is and How to Do It
* OCI Observability for Agentic AI
* Prompt Engineering Guide: Why Context Engineering?
"""),
step("What this notebook spent",
     "Every OpenAI call went through the spend meter, broken down by purpose.",
     [("al.METER", "the spend meter in `src/agentsys/llm.py`, capped at $1.00 per notebook")]),
run("al.METER.by_purpose, al.METER"),
reading(["`by_purpose`: calls and USD split by agent / compaction / setup. `METER`: the totals, including cached tokens."],
        expect="The policy comparison in step 2 accounts for most of the spend."),
]
