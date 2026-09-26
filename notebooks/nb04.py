"""Notebook 04: Performance engineering (block 4, 45 min, guided analysis)."""
from notebooks._builder import (exercise, explain, glossary, md, predict, reading, run, so_what, solution,
                                step)

NOTEBOOK = "04_performance_engineering.ipynb"
TITLE = "04 · Performance engineering: latency, throughput and cost in a multi-step agent"
MINUTES = 45

CONTEXT = {
    "problem": ("A support conversation that takes 9 seconds and costs a tenth of a cent is fine in a demo. At 60,000 "
                "conversations a day, with a slow carrier API and a rate limit, it's a latency SLO breach and a budget line. "
                "An agent is a **chain** of model calls and tool calls, so its latency and cost add up step by step, and "
                "every optimisation is a trade against quality."),
    "start": ("From Notebooks 01-03: the layered trace, the environment with real service latencies, the tool registry "
              "and gateway. The agent works. Nobody has measured where its time and money go."),
    "learn": ["Break one request's latency down by layer and find the critical path",
              "Cut latency with parallel tool calls, streaming, caching and speculative prefetch, and say when each is unsafe",
              "Use provider prompt caching by keeping the prompt prefix stable",
              "Trade reasoning depth against speed and cost with model routing and step budgets",
              "Load-test the agent and read throughput, p95 and rate-limit errors, and apply Little's law",
              "Compare configurations on a cost × latency × quality frontier"],
    "do": ("Profile one request, then apply one optimisation at a time and measure it against the same baseline. It ends "
           "with a small benchmark of configurations plotted on a Pareto chart, and you build your own config."),
    "given": ("Given: the agent loop's performance switches (`parallel`, `cache`, `prefetch`, `model`, `context`), the "
              "caches in `agentsys.cache`, and `agentsys.perf` (percentiles, load test, router, Pareto plot). "
              "You write: the fastest config that still passes a task subset."),
}


CELLS = [
md("""
## Where we are

Notebook 01 showed the platform's layers; this one puts a stopwatch and a price tag on them. Every optimisation
below is a switch on the same loop, so each comparison changes exactly one thing:

| Lever | Switch | Cuts | Risk |
|---|---|---|---|
| Parallel tool calls | `parallel=True` | tool wait + one LLM round-trip | only for independent calls |
| Streaming | `al.stream_chat` | *perceived* latency | none for text; can't stream tool turns |
| Tool cache | `cache=al.ToolCache()` | tool time | stale data; never cache writes |
| Semantic cache | `al.SemanticCache` | whole LLM calls | wrong answer to a similar question |
| Prompt caching | `ContextPolicy(stable_prefix=True)` | input cost + prefill time | none, if the prefix is stable |
| Speculative prefetch | `prefetch=True` | tool wait on the critical path | wasted calls when the guess is wrong |
| Model routing | `model=route_model(msg)` | cost + LLM latency | quality on misrouted requests |
| Step budget | `max_steps=` | worst-case cost | failing tasks that need more steps |

> ⏱️ **Real time.** Services sleep for their simulated latency (carrier ≈ 700 ms, payments ≈ 400 ms…) and the LLM
> calls are real, so everything below is a genuine stopwatch reading. Expect run-to-run noise of a few hundred
> milliseconds from the API; compare shapes, not single-digit differences.
"""),
glossary([
    ("SUBSET / T", "a handful of benchmark tasks by id, e.g. T['B15'] (from al.BENCH, src/agentsys/bench.py)"),
    ("profile(...)", "helper below: runs one task in a fresh environment and returns (trace, env, oracle result)"),
    ("base", "the baseline trace: sequential, no cache, default model"),
    ("seq / par", "the same task run sequentially and with parallel tool calls"),
    ("ToolCache / SemanticCache", "tool-result cache and embedding-similarity answer cache (src/agentsys/cache.py)"),
    ("pc_df", "prompt-caching runs: stable prefix vs timestamp-first prefix"),
    ("route_model", "regex router: small model for simple lookups, default otherwise (src/agentsys/perf.py)"),
    ("load_df", "load-test results at concurrency 1 / 4 / 8"),
    ("CONFIGS / card", "the configurations compared at the end, and their scorecard"),
]),
step("0 · Set up a profiling helper",
     "Every experiment runs a task in a **fresh** environment (so no state or cache leaks between runs) and scores it "
     "with the same world-state oracle as the benchmark. Writing that once keeps the comparisons honest.",
     [("al.BENCH", "the 16 benchmark tasks (`src/agentsys/bench.py`); we use a few of them"),
      ("al.bench.check", "the oracle: did the right refunds / escalations / tool calls happen, and does the reply mention the key fact?"),
      ("**kw", "any `run_agent` switch: `parallel`, `cache`, `prefetch`, `model`, `context`, `max_steps`")]),
run("""
import asyncio, time
import matplotlib.pyplot as plt
T = {t.id: t for t in al.BENCH}

def profile(task, **kw):
    env = al.Environment.fresh()
    tr = al.run_agent(task, env, **kw)
    return tr, env, al.bench.check(task, tr, env)

def row(label, tr, res=None, **extra):
    return {"config": label, "latency_ms": round(tr.total_ms), "llm_calls": tr.llm_calls,
            "tool_calls": len(tr.tool_log), "prompt_tokens": tr.prompt_tokens, "cached_tokens": tr.cached_tokens,
            "cost_usd": round(tr.cost_usd, 6), **({"success": res["success"]} if res else {}), **extra}

print("task B15:", T["B15"].message)
"""),
reading(["One line: the task we'll profile first. B15 asks two things at once (track one order, refund another), "
         "so it needs several tool calls and several reasoning steps."],
        expect="The message prints. If `al` is undefined, re-run the setup cell."),

md("""
## 1 · Latency anatomy: where does one request's time go?

An agent request is a **chain**: model decides → tool runs → model reads the result and decides again → … → answer.
The chain is the **critical path**. Nothing on it can start before the previous link finishes, so
end-to-end latency ≈ Σ(LLM calls) + Σ(tool calls that the model waits for) + overhead.
"""),
predict("For B15 (track A-1005, refund A-1006), which layer will take the most wall time?",
        ["The tools: the carrier API alone is ~700 ms", "The model (reasoning): several LLM calls in a row",
         "Orchestration and gateway overhead"],
        hint="Count how many LLM calls a two-part request needs, and what one LLM call costs in time."),
step("1.1 · Profile B15 and draw its waterfall",
     "You can't optimise what you haven't measured. The waterfall shows every span on one timeline, coloured by layer, "
     "and `by_layer()` sums the busy time per layer.",
     [("T['B15']", "the two-part task (C-003: track A-1005, refund A-1006)"),
      ("profile()", "defined above; default settings = sequential tools, no cache, `gpt-4o-mini`"),
      ("tr.waterfall()", "one bar per span, x = ms since the request arrived (`src/agentsys/agent.py`)")]),
run("""
base, base_env, base_res = profile(T["B15"])
base.show()
base.waterfall(title="B15 baseline: sequential, no cache")
plt.show()
base.by_layer()
"""),
reading(["**Trace printout:** the tool calls in order, the reply, and the totals line (LLM calls · tool calls · tokens · $ · ms).",
         "**Waterfall:** blue bars are LLM calls, green bars are tools, orange is the gateway's authorise step. Bars never "
         "overlap in a sequential run: that staircase *is* the critical path.",
         "**`by_layer()` table:** `busy_ms` is wall time with that layer active; `share_of_total` is its fraction of the request."],
        expect=("Several LLM calls of roughly one second each, plus tool bars in between (the carrier bar is the longest "
                "tool). Usually reasoning dominates. If a tool timed out or the model took an unusual route, the "
                "explanation below adapts to what actually happened."),
        deeper=("Why do LLM calls dominate even though a single carrier call is slow? Because the model is called once per "
                "step, and each call re-reads the whole growing context (system prompt + handbook + tool schemas + "
                "history). Tools only run when the model asks. Reducing the **number** of reasoning steps is usually "
                "the biggest single win, which is exactly what parallel tool calls do.")),
explain("al.explain.explain_anatomy(base)"),
so_what("The critical path is a staircase of model calls and tool calls. Next: can independent tool calls share a step?"),

md("""
## 2 · Parallel tool calls

If the model needs `track_shipment(A-1005)` **and** `lookup_order(A-1006)`, neither needs the other's result. With
`parallel_tool_calls` on, the model can request both in **one** turn, and the orchestrator runs them concurrently.
That saves the slower tool's wait *and* a whole LLM round-trip.
"""),
step("2.1 · The principle, without a model: three carrier calls in a row vs at once",
     "Before trusting the agent's numbers, see the effect in isolation: pure I/O, no LLM noise.",
     [("env.track(...)", "the simulated Carrier API (~700 ms p50, heavy tail) from `src/agentsys/env.py`"),
      ("asyncio.gather", "starts all coroutines at once and waits for the slowest"),
      ("al.agent._run_sync", "runs a coroutine from a notebook cell (Jupyter already has an event loop)")]),
run("""
env = al.Environment.fresh()
numbers = ["TRK1005", "TRK1007", "TRK1001"]

async def one_by_one():
    for n in numbers:
        await env.track(n)

async def all_at_once():
    await asyncio.gather(*(env.track(n) for n in numbers))

t0 = time.perf_counter(); al.agent._run_sync(one_by_one()); seq_ms = (time.perf_counter() - t0) * 1000
t0 = time.perf_counter(); al.agent._run_sync(all_at_once()); par_ms = (time.perf_counter() - t0) * 1000
print(f"sequential: {seq_ms:.0f} ms   concurrent: {par_ms:.0f} ms")
env.calls_df()[["service", "op", "start_ms", "latency_ms"]].round(0)
"""),
reading(["The printed line: total wall time for each approach.",
         "The table: all six carrier calls. The first three start one after another (each `start_ms` ≈ the previous start + "
         "its latency); the last three start at almost the same `start_ms`."],
        expect="Concurrent ≈ the slowest single call; sequential ≈ the sum of all three."),
explain("al.explain.explain_fanout(seq_ms, par_ms, len(numbers))"),

predict("Now the agent. With `parallel=True` on B15, what changes?",
        ["Latency drops and there are fewer LLM calls", "Latency drops but the number of LLM calls is the same",
         "Nothing: the model still calls one tool per turn"],
        hint="`parallel=True` only *allows* multiple tool calls per turn. Who decides whether to use it?"),
step("2.2 · Sequential vs parallel on the real agent",
     "The same task, the same model, one switch. This is the fair comparison the table at the top promised.",
     [("base", "the sequential B15 trace from 1.1"),
      ("parallel=True", "sends `parallel_tool_calls=True` to the API and runs a turn's tool calls with `asyncio.gather`")]),
run("""
par, par_env, par_res = profile(T["B15"], parallel=True)
par.show()
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
base.waterfall(ax=axes[0], title=f"sequential: {base.total_ms:.0f} ms")
par.waterfall(ax=axes[1], title=f"parallel: {par.total_ms:.0f} ms")
plt.tight_layout(); plt.show()
pd.DataFrame([row("sequential", base, base_res), row("parallel", par, par_res)])
"""),
reading(["Two waterfalls on the same x-axis: look for green bars that **overlap** in the lower one, next to an "
         "orchestration span named `dispatch 2 call(s) in parallel`.",
         "Table: `llm_calls` is the number to watch. One fewer LLM call is worth far more than overlapping two tools.",
         "`success` is the oracle's verdict: an optimisation that breaks the task isn't one."],
        expect=("Usually the model batches the independent reads, so there's one fewer LLM call and a visibly shorter "
                "waterfall. Sometimes it still asks one at a time, and then the two runs look alike."),
        deeper=("Parallel calls are only safe when the calls are independent and idempotent. Two reads are fine. A read "
                "and a write that depends on it (lookup → refund) must stay sequential, and that's why the model, which "
                "knows the dependency, decides, while the orchestrator merely executes the batch concurrently. Watch the "
                "downstream too: a burst of concurrent calls is exactly what trips a rate limiter (section 9).")),
explain("al.explain.explain_parallel(base, par)"),
so_what("Parallelism shortens the chain. The next lever doesn't shorten anything: it changes when the customer starts reading."),

md("""
## 3 · Streaming: perceived latency

A 3-second answer that starts appearing after 400 ms *feels* fast. **Time to first token (TTFT)** is what the
customer experiences; total latency is what your servers experience.
"""),
step("3.1 · Stream a final answer and measure TTFT",
     "Only the final reply can be streamed: a tool-calling turn must complete before its tools can run. So streaming "
     "is a UX lever on the last step, not a throughput lever.",
     [("al.stream_chat", "a streamed chat call; returns (text, Usage) with `Usage.ttft_ms` (`src/agentsys/llm.py`)"),
      ("messages", "a short system prompt plus the facts from the baseline trace's tool results")]),
run("""
facts = [{"tool": t["name"], "result": t.get("data", t.get("error"))} for t in base.tool_log]
messages = [{"role": "system", "content": "You are Acme Support. Write a friendly 3-4 sentence reply from these facts."},
            {"role": "user", "content": f"Customer: {T['B15'].message}\\nFacts: {facts}"}]
text, su = al.stream_chat(messages, on_token=lambda tok: print(tok, end="", flush=True))
print(f"\\n\\nTTFT {su.ttft_ms:.0f} ms · total {su.latency_ms:.0f} ms · {su.completion_tokens} output tokens")
"""),
reading(["The reply prints token by token (in Colab you can see it arrive), then a line with TTFT and total time.",
         "TTFT includes network + queueing + reading the prompt (prefill). The rest is generation, roughly proportional to output tokens."],
        expect="TTFT is a small fraction of the total. The longer the answer, the bigger the gap."),
explain("al.explain.explain_stream(su)"),
so_what("Streaming hides generation time. Caching removes work altogether, starting with the slow tools."),

md("""
## 4 · Caching: tool results, answers, and why exact LLM caching rarely hits

| Cache | Key | Safe for | Hit rate in practice |
|---|---|---|---|
| Tool-result cache | tool + args | reads with a sensible TTL (carrier status, KB) | high when traffic clusters |
| Semantic answer cache | embedding similarity of the question | generic FAQs, same answer for everyone | depends on the threshold |
| Exact LLM cache | the full request | anything | almost zero for conversations |
"""),
predict("Eight conversations in a row ask about the same parcel, A-1005, with a shared tool cache. What happens to "
        "per-conversation **tool** time after the first one?",
        ["It drops to ~0: every later lookup is a cache hit", "It halves", "No change: every conversation is a new request"],
        hint="The cache key is tool name + arguments. Do different phrasings produce different arguments?"),
step("4.1 · A burst of conversations about one order, with and without a tool cache",
     "Real traffic clusters: a delayed truck produces hundreds of 'where is my parcel' chats about the same few orders. "
     "Cache the slow read once and serve it to all of them.",
     [("phrasings", "four ways C-003 asks about A-1005, each run twice"),
      ("al.ToolCache()", "TTL cache honouring each tool's `cache_ttl_s` (carrier 300 s, orders 60 s, writes never)"),
      ("tool_ms", "the trace's busy time in the `tool` layer; cache hits appear in the `cache` layer instead")]),
run("""
phrasings = ["Where is my backpack, order A-1005?", "Any update on A-1005?",
             "Has A-1005 shipped yet? When will it arrive?", "Tracking for A-1005 please"]
burst = [al.Task(f"W{i}", m, "C-003", "status") for i, m in enumerate(phrasings * 2)]

def tool_ms(tr):
    df = tr.by_layer(); r = df[df.layer == "tool"]
    return int(r.busy_ms.iloc[0]) if len(r) else 0

cache_rows = []
tool_cache = al.ToolCache()
shared_env = al.Environment.fresh()
for label, cache in [("none", None), ("shared ToolCache", tool_cache)]:
    for t in burst:
        tr = al.run_agent(t, shared_env, cache=cache)
        cache_rows.append({"cache": label, "task": t.id, "message": t.message, "latency_ms": round(tr.total_ms),
                           "tool_ms": tool_ms(tr), "cache_hits": sum(x["cached"] for x in tr.tool_log),
                           "llm_calls": tr.llm_calls})
cache_df = pd.DataFrame(cache_rows)
print(tool_cache.stats())
cache_df
"""),
reading(["16 rows: the 8 conversations without a cache, then the same 8 with one.",
         "`tool_ms` is the column that changes: the first cached conversation pays full price (all misses), later ones hit.",
         "`llm_calls` doesn't change. A tool cache saves tool time, not reasoning."],
        expect=("In the cached half, `cache_hits` > 0 from the second conversation on, and `tool_ms` falls to near zero. "
                "Total latency falls by less than tool time, because the LLM calls remain."),
        deeper=("Two conversations only share cache entries when the model calls the tool with the **same arguments**. "
                "That's why typed, canonical arguments (an order ID matching `A-\\d{4}`) matter for performance too, "
                "not just for validation. A free-text `query` argument would rarely repeat exactly.")),
explain("al.explain.explain_tool_cache(cache_df, tool_cache)"),

step("4.2 · A semantic cache for FAQs, and the threshold that decides whether it lies",
     "A semantic cache answers a new question with a stored answer if the two questions *embed* close together. "
     "It skips the whole agent, so it's the biggest possible saving, and its failure mode is a confident wrong answer.",
     [("faq", "three stored question → answer pairs (policy answers that are the same for every customer)"),
      ("queries", "new questions, each hand-labelled `same_answer` = should the stored answer be reused?"),
      ("al.SemanticCache", "OpenAI embeddings (`text-embedding-3-small`) + cosine similarity (`src/agentsys/cache.py`)"),
      ("threshold=1.01", "look up without ever hitting, so we record the similarity of every query once, then sweep thresholds offline")]),
run("""
faq = {"How many days do I have to request a refund?": "30 days from delivery, unless the item is final sale.",
       "How long does standard shipping take?": "3-5 business days; express is 1-2.",
       "Do tents have a warranty?": "Yes: tents, backpacks and jackets have a 2-year warranty."}
queries = [  # (question, same answer as its nearest FAQ?)
    ("How many days do I have to ask for a refund?", True),
    ("What's the refund window?", True),
    ("How many days do I have to request a refund on a final-sale item?", False),
    ("How long does express shipping take?", False),
    ("How long does standard delivery take?", True),
    ("Do sleeping bags have a warranty?", False),
    ("Is there a warranty on tents?", True),
]
sem = al.SemanticCache(threshold=1.01)
vecs = al.embed(list(faq))
for (q, a), v in zip(faq.items(), vecs):
    sem.store(q, a, vector=v)
for q, _ in queries:
    sem.lookup(q)
labelled = pd.DataFrame(sem.log).assign(same_answer=[s for _, s in queries])
sweep = pd.DataFrame([{"threshold": th,
                       "hits": int((labelled.similarity >= th).sum()),
                       "correct_hits": int(((labelled.similarity >= th) & labelled.same_answer).sum()),
                       "false_hits": int(((labelled.similarity >= th) & ~labelled.same_answer).sum())}
                      for th in (0.70, 0.80, 0.85, 0.90, 0.95)])
display(labelled[["question", "nearest", "similarity", "same_answer"]])
sweep
"""),
reading(["First table: each new question, its nearest stored question, the cosine similarity, and the label.",
         "Second table: for each threshold, how many queries would be served from cache, and how many of those are wrong (`false_hits`).",
         "Look at the `same_answer = False` rows: they're *near-misses*, questions that share almost every word but need a different answer."],
        expect=("Low thresholds hit a lot, including false hits (final-sale refund, express shipping, sleeping bags). High "
                "thresholds are safe but hit rarely. Where exactly the line falls depends on the embedding model."),
        deeper=("Embeddings measure topical similarity, not whether two questions have the same answer. 'Refund window?' "
                "and 'refund window for final sale?' are about the same topic and have opposite answers. That's why "
                "semantic caching is only for generic, low-stakes answers, never for anything customer-specific or "
                "anything that depends on live state, and why the threshold is set from labelled pairs.")),
explain("al.explain.explain_semantic(sweep, labelled)"),

step("4.3 · Why exact LLM-response caching almost never hits",
     "It's tempting to cache the model's output keyed on the request. For a conversation, the request contains the "
     "customer ID, the history and every tool result, so two requests are almost never byte-identical.",
     [("al.LLMCache.key", "SHA-256 of (model, messages, tools), from `src/agentsys/cache.py`"),
      ("base.messages", "the full message list of the B15 baseline run")]),
run("""
msgs_a = base.messages[:2]                                               # system + user
msgs_b = [base.messages[0], {"role": "user", "content": base.messages[1]["content"] + " "}]   # one trailing space
msgs_c = [{"role": "system", "content": base.messages[0]["content"].replace("C-003", "C-004")}, base.messages[1]]
for name, m in [("original", msgs_a), ("+1 space", msgs_b), ("other customer", msgs_c)]:
    print(f"{name:15} {al.LLMCache.key(al.config.MODEL, m, None)[:16]}")
"""),
reading(["Three keys: the original request, the same with one extra space, and the same for another customer."],
        expect="Three different keys. Any change, however trivial, is a miss."),
so_what("Exact caching of whole responses is almost useless for agents. The provider can still cache the unchanging "
        "*front* of the prompt, if you let it."),

md("""
## 5 · Provider prompt caching: keep the prefix stable

OpenAI automatically caches prompt prefixes of **≥1024 tokens**. When a new request begins with exactly the same
tokens as a recent one, those tokens are billed at the cached-input rate and skip part of the prefill. Our system prompt
(rules + a 15-section handbook) plus 10 tool schemas is well over 1024 tokens and is **identical** for every
conversation, *if* nothing that changes per request appears before it.
"""),
predict("We run B01 three times with a **stable** prefix, and three times with a timestamp at the top of the system "
        "prompt. Which reports more cached tokens?",
        ["Stable prefix", "Timestamp first", "Both the same: the provider caches whatever it has seen"],
        hint="Caching matches the longest identical *prefix*. Where does the first differing token sit in each case?"),
step("5.1 · Stable prefix vs timestamp-first, three runs each",
     "Prompt caching is free money, and one careless line throws it away. `ContextPolicy(stable_prefix=False)` "
     "reproduces a common anti-pattern: a request timestamp as the first line of the system prompt.",
     [("ContextPolicy(stable_prefix=...)", "True: static rules + handbook first, the customer ID last. False: timestamp first (`src/agentsys/context.py`)"),
      ("tr.cached_tokens", "summed from `usage.prompt_tokens_details.cached_tokens` on every LLM call"),
      ("config.PRICES", "(input, cached input, output) per 1M tokens: cached input is billed lower")]),
run("""
pc_rows = []
for label, stable in [("stable", True), ("timestamp first", False)]:
    for i in range(3):
        tr, env, res = profile(T["B01"], context=al.ContextPolicy(stable_prefix=stable))
        pc_rows.append({"prefix": label, "run": i + 1, **row(label, tr, res)})
pc_df = pd.DataFrame(pc_rows).drop(columns="config")
print("price per 1M tokens (input, cached input, output):", al.config.PRICES[al.config.MODEL])
pc_df
"""),
reading(["Six rows. `cached_tokens` is the key column; `prompt_tokens` is about the same for both prefixes.",
         "`cost_usd` is computed with the cached rate for cached tokens, so it drops when caching kicks in."],
        expect=("The stable rows usually show thousands of cached tokens (often from the first run's second LLM call, "
                "since each call in a run repeats the prefix). The timestamp rows show 0. Caching is best-effort, so a "
                "cold cache can show 0 for the first stable run."),
        deeper=("Design rule: order the context from most static to most dynamic: system rules → tool schemas → long "
                "reference text → customer/session data → conversation → latest message. The same rule makes "
                "self-hosted KV-cache reuse work. Anything per-request (timestamps, request IDs, the user's name) goes "
                "at the end.")),
explain("al.explain.explain_prompt_cache(pc_df)"),
so_what("Prompt caching cuts the price of each LLM call. Speculative execution attacks the waits between them."),

md("""
## 6 · Speculative execution: start the reads before the model asks

A message that contains an order ID and the word "where" will almost certainly lead to `lookup_order` and
`track_shipment`. With `prefetch=True` the orchestrator starts those reads **while the first LLM call is still
running** and puts the results in the tool cache. When the model asks, it's a hit. Rules: speculate only
**reads**, only **cacheable** ones, and only what the principal is allowed to read.
"""),
step("6.1 · Prefetch when the guess is right, and when it's wrong",
     "Speculation trades wasted downstream calls for latency. You need both numbers to decide.",
     [("T['B01']", "'Where is my backpack? Order A-1005.': the guess (lookup + track) is right"),
      ("wrong", "a warranty question that happens to mention an order number: the guess (look the order up) is wrong"),
      ("prefetched / used / wasted", "prefetch spans in the trace / tool calls answered from cache / the difference")]),
run("""
wrong = al.Task("P1", "Do tents have a warranty? My friend bought one (her order was A-1003) and loves it.", "C-001", "policy")

def prefetch_row(label, task, **kw):
    tr, env, res = profile(task, **kw)
    pre = [s for s in tr.spans if s.name.startswith("prefetch")]
    used = sum(x["cached"] for x in tr.tool_log)
    return row(label, tr, res, prefetched=len(pre), used=used, wasted=max(0, len(pre) - used)), tr

rows, traces = [], {}
for label, task, kw in [("no prefetch", T["B01"], {}),
                        ("prefetch (right guess)", T["B01"], {"prefetch": True, "cache": al.ToolCache()}),
                        ("prefetch (wrong guess)", wrong, {"prefetch": True, "cache": al.ToolCache()})]:
    r, traces[label] = prefetch_row(label, task, **kw)
    rows.append(r)
prefetch_df = pd.DataFrame(rows)
traces["prefetch (right guess)"].waterfall(title="prefetch: tool bars start at ~0 ms, alongside LLM call 1"); plt.show()
prefetch_df[["config", "latency_ms", "llm_calls", "prefetched", "used", "wasted", "success"]]
"""),
reading(["Waterfall: green `prefetch …` bars start at ~0 ms, in parallel with the first blue LLM bar, instead of after it.",
         "`used` counts tool calls the model made that were served from the prefetched cache; `wasted` counts speculative calls nobody needed."],
        expect=("Right guess: lower latency than no prefetch, `wasted` = 0 (if the model asked for both tools). Wrong guess: "
                "`wasted` > 0 and no saving. The model's exact choices vary; the explanation reads them."),
        deeper=("This is the same idea as branch prediction in CPUs and speculative decoding in LLM serving: do likely "
                "work early, throw it away if the guess was wrong. It's only worth it when (probability right × time saved) "
                "exceeds the cost of wasted calls against a rate-limited or metered dependency. The runtime also re-runs "
                "the gateway's checks before speculating, so prefetch can never read what the user couldn't.")),
explain("al.explain.explain_prefetch(prefetch_df)"),
so_what("So far the model has been fixed. The remaining levers change *how much* model each request gets."),

md("""
## 7 · Model routing: small model for simple requests

Most support traffic is "where is my order?". It needs one or two lookups and a sentence. A smaller model is
cheaper and usually faster. A **router** decides per request; ours is a regex (`al.perf.route_model`): risky words
(refund, legal, damaged…) → default model; short status questions → small model.
"""),
step("7.1 · Routed vs always-default on status tasks",
     "Routing is only a win if quality holds on the traffic you route down. Measure success, not just cost.",
     [("status tasks", "B01, B02, B03: tracking and delivery questions (`al.BENCH`)"),
      ("al.perf.route_model", "returns `config.SMALL_MODEL` or `config.MODEL` for a message"),
      ("al.bench.check", "the oracle, so `success` is comparable with the benchmark in Notebook 05")]),
run("""
status_tasks = [T["B01"], T["B02"], T["B03"]]
for t in status_tasks + [T["B05"]]:
    print(f"{t.id}: {al.perf.route_model(t.message):14} ← {t.message}")
route_rows = []
for t in status_tasks:
    for label, model in [("default model", al.config.MODEL), ("routed", al.perf.route_model(t.message))]:
        tr, env, res = profile(t, model=model)
        route_rows.append({**row(label, tr, res), "task": t.id, "model": model})
route_df = pd.DataFrame(route_rows)
route_df[["task", "config", "model", "success", "latency_ms", "cost_usd", "llm_calls"]]
"""),
reading(["The printout shows the routing decision for each task (B05, a refund, stays on the default model).",
         "Table: each status task twice. Compare `cost_usd` and `latency_ms` within a task, and check `success` held."],
        expect=("The small model is cheaper per call; latency is often lower but LLM latency is noisy. On simple "
                "lookups success usually holds. If a routed task failed, that's the finding: read its trace."),
        deeper=("A router's own cost matters. A regex costs nothing; an LLM classifier costs a call and adds its latency "
                "to *every* request, so it only pays off when the price gap between models is large or the traffic is "
                "mostly simple. Routers also fail: a refund worded as 'where's my money for A-1001?' could be routed "
                "down. Route by risk, and keep writes on the model you've validated.")),
explain("al.explain.explain_routing(route_df)"),

md("""
## 8 · Reasoning depth vs speed and cost

The other direction: spend **more** reasoning (a larger model) where tasks are hard, or cap reasoning with a
step budget. Both change quality, cost and latency together.
"""),
step("8.1 · Default vs larger model vs a tight step budget on refund decisions",
     "Refund decisions are where mistakes cost money. Is the larger model worth it here, and what does a tight "
     "`max_steps` do?",
     [("refund tasks", "B05 (eligible), B08 (outside window), B10 (over $500 → escalate)"),
      ("config.LARGE_MODEL", f"a larger model from `src/agentsys/config.py`"),
      ("max_steps=2", "the loop stops after two LLM calls, answered or not")]),
run("""
refund_tasks = [T["B05"], T["B08"], T["B10"]]
depth_rows = []
for t in refund_tasks:
    for label, kw in [("default", {}), (f"large ({al.config.LARGE_MODEL})", {"model": al.config.LARGE_MODEL}),
                      ("default, max_steps=2", {"max_steps": 2})]:
        tr, env, res = profile(t, **kw)
        depth_rows.append({**row(label, tr, res), "task": t.id, "why": "; ".join(res["reasons"])[:60]})
depth_df = pd.DataFrame(depth_rows)
depth_df[["task", "config", "success", "llm_calls", "latency_ms", "cost_usd", "why"]]
"""),
reading(["Nine rows: three refund tasks × three configurations. `why` is the oracle's reason for a failure.",
         "The `max_steps=2` rows typically stop with `stopped: max_steps`: a refund needs lookup → (policy) → act → reply."],
        expect=("The larger model costs several times more per call; whether it's more accurate here depends on the "
                "model generation. The step-capped runs are cheap and often fail."),
        deeper=("There's no free lunch: quality, latency and cost move together. The design question is *where* to "
                "spend. Simple lookups → small model; money-moving decisions → the validated model, possibly with a "
                "deterministic policy check (Notebook 06, Notebook 07); step budgets → set from the longest legitimate "
                "trace in your benchmark plus headroom, as a guard against loops.")),
explain("al.explain.explain_depth(depth_df)"),
so_what("Everything so far was one request at a time. Production is many at once, sharing the same dependencies."),

md("""
## 9 · Throughput under load

**Latency** is how long one request takes; **throughput** is how many finish per second. Adding concurrency raises
throughput until something shared saturates. Here that's the carrier API's rate limit (a token bucket; we set it to
4 requests/s to make it visible).

**Little's law:** requests in flight *L* = arrival rate *λ* × time in system *W*. At 3 s per conversation, 20
conversations/s means ~60 in flight, and every one of them holds a connection, a slot in your rate limit and memory.
"""),
predict("Going from concurrency 1 → 8 on 12 tracking requests, what happens?",
        ["Throughput ×8, latency unchanged", "Throughput rises, p95 rises too, and some carrier calls get 429s",
         "Throughput unchanged: the LLM is the bottleneck"],
        hint="All requests share one environment, so they share one carrier rate limiter."),
step("9.1 · Load-test at concurrency 1, 4 and 8",
     "A single-request profile can't show contention. A load test can: tail latency, rate-limit errors, and the "
     "concurrency at which adding more stops helping.",
     [("requests", "12 status requests (B01, B02, B03 × 4), mostly hitting the carrier"),
      ("al.Environment.fresh(carrier_rps=4, carrier_burst=4)", "one shared environment per level, with a tight carrier rate limit"),
      ("al.perf.load_test", "runs `arun_agent` over the requests with an `asyncio.Semaphore(concurrency)` (`src/agentsys/perf.py`)")]),
run("""
requests = [T["B01"], T["B02"], T["B03"]] * 4
load_rows = []
for c in (1, 4, 8):
    env = al.Environment.fresh(carrier_rps=4, carrier_burst=4)
    r = al.perf.load_test(lambda t, env=env: al.arun_agent(t, env), requests, concurrency=c)
    load_rows.append({k: v for k, v in r.items() if k != "_results"})
    print(f"concurrency {c}: done in {r['wall_s']} s")
load_df = pd.DataFrame(load_rows)
load_df
"""),
reading(["One row per concurrency level. `throughput_rps` = requests / wall time; `p50_ms` / `p95_ms` are per-request latency.",
         "`carrier_429s` counts tool results that were rate-limit errors. The agent sees those as failed tool calls and "
         "must retry, apologise or escalate, which adds LLM steps."],
        expect=("Throughput rises steeply from 1 to 4 and less from 4 to 8. p95 grows with concurrency. 429s appear at "
                "the higher levels because 8 concurrent conversations burst past 4 carrier calls/s. The OpenAI account's "
                "own rate limit can also add latency at high concurrency."),
        deeper=("Two design responses. **Admission control:** cap concurrency per dependency (a semaphore or queue in "
                "front of the carrier) so requests wait in *your* queue instead of failing at *theirs*. **Absorb reads:** "
                "the tool cache from section 4 turns 12 carrier calls about 3 orders into 3. Both are platform concerns: "
                "no prompt can fix a rate limit.")),
explain("al.explain.explain_load(load_df)"),
so_what("Each lever moved cost, latency and quality differently. The last step puts them side by side."),

md("""
## 10 · The trade-off frontier

A configuration is a point in (cost, latency, quality) space. We run a small benchmark subset through five
configurations and plot them. Points that are worse on every axis than another point are **dominated**; the rest
form the frontier you actually choose from.
"""),
step("10.1 · Benchmark five configurations on a mixed subset",
     "Single-task comparisons are anecdotes. A (small) benchmark with the oracle gives success rate, p95 and cost per "
     "task on the same footing, the same machinery Notebook 05 scales up.",
     [("SUBSET", "B01, B02 (status), B05 (refund), B08 (refund denied), B15 (two-part): a mix of easy and hard"),
      ("CONFIGS", "name → async fn(task, env) → Trace; a new ToolCache per run, so caches don't leak between tasks"),
      ("al.run_benchmark / al.scorecard", "run every config × task in fresh environments, then aggregate (`src/agentsys/bench.py`)")]),
run("""
SUBSET = [T[i] for i in ("B01", "B02", "B05", "B08", "B15")]
CONFIGS = {
    "baseline": lambda t, e: al.arun_agent(t, e),
    "parallel": lambda t, e: al.arun_agent(t, e, parallel=True),
    "parallel+cache+prefetch": lambda t, e: al.arun_agent(t, e, parallel=True, cache=al.ToolCache(), prefetch=True),
    "routed": lambda t, e: al.arun_agent(t, e, parallel=True, model=al.perf.route_model(t.message)),
    "small model everywhere": lambda t, e: al.arun_agent(t, e, parallel=True, model=al.config.SMALL_MODEL),
}
runs = al.run_benchmark(CONFIGS, tasks=SUBSET, k=1)
card = al.scorecard(runs)
al.perf.pareto_plot(card.reset_index()); plt.show()
card
"""),
reading(["Chart: x = cost per task, y = p95 latency, colour = success rate (green good). Down-and-left is better, "
         "but only among points of the same colour.",
         "Scorecard: `success`, `p50_ms` / `p95_ms`, `cost_per_task`, `tokens_per_task` and mean `llm_calls` per config."],
        expect=("The optimised configs sit below the baseline on latency. 'small model everywhere' is cheapest and may "
                "lose a refund task. Which config is best depends on your SLO and budget, not on the chart alone."),
        deeper=("Five tasks × one trial is enough to see the shape, not to make a release decision: one flaky task moves "
                "success by 20 points. Notebook 05 covers k trials, pass^k, per-category scores and a release gate.")),
explain("al.explain.explain_frontier(card)"),

*exercise("build the fastest config that still passes (5 min)",
          "Write `my_config(task, env)`, an async function returning a Trace, that passes **all** tasks in "
          "`EX_TASKS` with the lowest p95 you can get. Combine any switches: `parallel`, `cache`, `prefetch`, `model`, "
          "`context=al.ContextPolicy(...)` (try `handbook=False` or `tools=\"selected\"`), `max_steps`. "
          "Then run the scoring line and compare with the baseline row of `card`.",
          """
EX_TASKS = [T[i] for i in ("B01", "B03", "B05", "B12")]

async def my_config(task, env):
    # TODO: return await al.arun_agent(task, env, ...your switches...)
    ...

# ex_card = al.scorecard(al.run_benchmark({"mine": my_config, "baseline": CONFIGS["baseline"]}, tasks=EX_TASKS))
# ex_card
"""),
solution("""
EX_TASKS = [T[i] for i in ("B01", "B03", "B05", "B12")]

async def my_config(task, env):
    return await al.arun_agent(
        task, env, parallel=True, cache=al.ToolCache(), prefetch=True,
        model=al.perf.route_model(task.message),                      # small model for status questions
        context=al.ContextPolicy(tools="selected", k=4, handbook=False, trim_tool_outputs=True),
        max_steps=6)                                                   # a loop guard, not a cost lever

ex_card = al.scorecard(al.run_benchmark({"mine": my_config, "baseline": CONFIGS["baseline"]}, tasks=EX_TASKS))
display(ex_card)
# Fewer tool schemas + no handbook → fewer prompt tokens per call; parallel + prefetch → fewer, shorter waits;
# routing → cheaper calls on B01/B03. Check `success`: dropping the handbook or tools must not break B05 or B12.
# If it does, add the missing tool back (e.g. search_kb) rather than giving up the other savings.
"""),

md("""
## Wrap-up: performance engineering for agents

| What you measured | What moved it | What it cost |
|---|---|---|
| Latency anatomy | LLM calls dominate the critical path | nothing: just measure first |
| Parallel tool calls | fewer reasoning round-trips | only valid for independent calls |
| Streaming | time to first token | nothing; UX only |
| Tool / semantic / exact caches | tool time / whole calls / ~nothing | staleness / false hits / — |
| Prompt caching | cached input tokens | nothing, if the prefix is stable |
| Prefetch | tool waits overlapped with thinking | wasted reads on wrong guesses |
| Routing & depth | cost and LLM latency | quality on the hard cases |
| Load | throughput vs p95 vs 429s | shared dependencies set the ceiling |

**Rule of thumb:** profile → remove LLM calls → overlap what's left → cache what repeats → route by risk → load-test
against your real dependencies → decide on the frontier, with a benchmark (next notebook) as the referee.
"""),
]
