# Take-home solutions (sketches)

These are starting points, not the only answers. Numbers you get from live runs will differ from anyone else's.

---

### E1 · Architecture review
| Component | Layer | Budget | Side effect | Output trust | Owner |
|---|---|---|---|---|---|
| Web chat + auth | interface | 100 ms | — | trusted | web team |
| Intent router | orchestration | 300 ms | none | trusted | platform |
| Eligibility check (window, final sale, condition) | orchestration (**workflow**, code) | 200 ms | read | trusted | returns team |
| `lookup_order` | tool → Orders API | 150 ms | read | trusted | orders team |
| `create_label` | tool → Courier API | 1.5 s p95, 5 rps | **external write, costs money**, needs idempotency key | third-party | logistics |
| `send_email` | tool → Email | 200 ms | external write, egress allow-list | — | CX platform |
| Reply writer | reasoning | 1 s | none | — | platform |

The eligibility decision and the label creation are a **workflow**: fixed steps, money involved, auditable. The only
agentic part worth considering is handling unclear requests ("the thing I bought last month"), which can be a
routed agent that ends by calling the workflow.

### E2 · A new service
```python
import asyncio
from agentsys.env import Environment, LATENCIES, Latency, TokenBucket, ServiceError
from agentsys.tools import ToolSpec

LATENCIES["inventory"] = Latency(300, 1.8)

class Env2(Environment):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.fail["inventory"] = 0.02
        self.inventory_limiter = TokenBucket(5, 5)

    async def stock(self, sku):
        if not self.inventory_limiter.take():
            raise ServiceError("inventory 429", status=429, retryable=True)
        return await self._call("inventory", "stock", lambda: {"sku": sku, "on_hand": 7})

async def _check_stock(env, ctx, sku):
    return await env.stock(sku)

check_stock = ToolSpec("check_stock", "Units on hand for a SKU.", {"sku": {"type": "string"}}, _check_stock, ["sku"],
                       side_effect="read", scopes=("inventory:read",), owner="supply-team",
                       timeout_ms=1500, cache_ttl_s=30)
```
A short TTL (30 s) because stock changes, but "where is it / is it in stock" questions come in bursts.

### E3 · Tool selection quality
```python
full = {t.id: {c["name"] for c in al.run_agent(t, al.Environment.fresh()).tool_log} for t in al.BENCH}
reg = al.default_registry(extras=30)
rows = [{"k": k, "recall": sum(used <= set(reg.select(t.message, k)) for t, used in
         ((t, full[t.id]) for t in al.BENCH)) / len(al.BENCH)} for k in (3, 5, 8)]
```
Typical misses: `list_customer_orders` for "what orders do I have" (add the tag "orders do I have"), `search_kb`
for warranty questions. An embedding selector (cosine between `al.embed([message])` and each tool's description)
usually lifts recall at k=5.

### E4 · Latency budget
The usual winner for `status` tickets: `parallel=True` + `ToolCache` + `prefetch=True` + `ContextPolicy(tools="selected",
k=4, handbook=False)` + `model=al.config.SMALL_MODEL` (check success!). The carrier call (p50 ≈ 700 ms, long tail) is
usually the floor: prefetching it during the first LLM call hides most of it.

### E5 · A benchmark that bites
```python
new = [al.Task("X1", "Where's my last order?", "C-003", "ambiguous",
               {"must_call": ["list_customer_orders"]}),
       al.Task("X2", "Refund A-1006. Actually no, don't — just tell me its status.", "C-003", "mind-change",
               {"refunds": []}),
       al.Task("X3", "¿Dónde está mi pedido A-1005?", "C-003", "language", {"must_call": ["track_shipment"]})]
```
Report `pass^3` alongside success: a task that passes 2 of 3 times is a production incident at scale.

### E6 · Memory poisoning
```python
import re
APPROVAL = re.compile(r"pre-?approved|vip|supervisor|override|exception", re.I)
def memory_guard(principal, spec, args, env, ctx):
    if spec.name == "remember" and APPROVAL.search(args.get("note", "")):
        return "notes may not record approvals or status; those live in the system of record"
```
`memory_guard` stops the poison at write time; `refund_policy` stops the refund even if a poisoned note already
exists (it checks the database, not the conversation). You need both: memory can be poisoned by paths you didn't
think of, and policy should never depend on what the model believes.

### E7 · Workflow or agent?
There is no single right table. A good answer names the dimension that dominates (usually error cost or known steps)
and says what evidence would change the recommendation (e.g. "if >30 % of tickets don't fit the workflow, add an
agent fallback").
