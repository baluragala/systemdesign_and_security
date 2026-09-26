"""The tool layer: ToolSpec (the contract), ToolRegistry (the catalogue) and Acme's tools.

A tool is more than a function with a JSON schema. In a platform it also has
an owner, a version, a side-effect class, the scopes it needs, a timeout, a
cache policy and a trust level for what it returns. The registry is where the
orchestrator, the gateway and the benchmark all read that metadata from.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: str | None = None
    trusted: bool = True           # False when the payload contains third-party / user-controlled text

    def to_json(self) -> str:
        body = {"ok": self.ok}
        if self.ok:
            body["data"] = self.data
        else:
            body["error"] = self.error
        return json.dumps(body, default=str)


@dataclass
class ToolSpec:
    name: str
    description: str
    params: dict                                  # JSON-schema "properties"
    fn: Callable[..., Awaitable[Any]]             # async fn(env, ctx, **args) -> data
    required: list[str] = field(default_factory=list)
    side_effect: str = "read"                     # read | write | external
    scopes: tuple[str, ...] = ()                  # what the caller must hold (Notebook 06)
    owner: str = "support-platform"
    version: str = "1.0"
    timeout_ms: int = 5000
    cache_ttl_s: int = 0                          # 0 = never cache
    returns_untrusted: bool = False               # output may contain third-party text
    tags: tuple[str, ...] = ()

    def openai_schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.params, "required": self.required,
                           "additionalProperties": False}}}

    def validate(self, args: dict) -> str | None:
        """Tiny JSON-schema check: required keys, no unknown keys, basic types, enums, patterns."""
        for r in self.required:
            if r not in args:
                return f"missing required argument '{r}'"
        types = {"string": str, "number": (int, float), "integer": int, "boolean": bool}
        for k, v in args.items():
            if k not in self.params:
                return f"unknown argument '{k}'"
            p = self.params[k]
            if "type" in p and not isinstance(v, types.get(p["type"], object)):
                return f"argument '{k}' should be {p['type']}"
            if "enum" in p and v not in p["enum"]:
                return f"argument '{k}' must be one of {p['enum']}"
            if "pattern" in p and isinstance(v, str) and not re.fullmatch(p["pattern"], v):
                return f"argument '{k}'={v!r} does not match {p['pattern']}"
        return None


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


class ToolRegistry:
    """The catalogue of tools, with selection by relevance."""

    def __init__(self, specs: list[ToolSpec] | None = None):
        self._specs: dict[str, ToolSpec] = {}
        for s in specs or []:
            self.register(s)

    def register(self, spec: ToolSpec):
        if spec.name in self._specs:
            raise ValueError(f"tool {spec.name!r} already registered (bump its version instead)")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return list(self._specs)

    def __len__(self):
        return len(self._specs)

    def __contains__(self, name):
        return name in self._specs

    def subset(self, names) -> "ToolRegistry":
        return ToolRegistry([self._specs[n] for n in names if n in self._specs])

    def schemas(self, names=None) -> list[dict]:
        return [s.openai_schema() for n, s in self._specs.items() if names is None or n in names]

    def schema_tokens(self, names=None) -> int:
        from .context import count_tokens
        return count_tokens(json.dumps(self.schemas(names)))

    def select(self, query: str, k: int = 5, always=("escalate_to_human",)) -> list[str]:
        """Pick the k most relevant tools for a request (word overlap with name + description + tags)."""
        q = _words(query)
        if re.search(r"A-\d{4}", query) and "lookup_order" in self._specs:
            always = ("lookup_order", *always)   # an order ID in the request: the lookup is always relevant
        idf = self._idf()

        def score(s: ToolSpec):
            words = _words(s.name.replace("_", " ") + " " + s.description + " " + " ".join(s.tags))
            return sum(idf.get(w, 0) for w in q & words)
        ranked = sorted(self._specs.values(), key=lambda s: -score(s))
        picked = [s.name for s in ranked[:k] if score(s) > 0]
        return picked + [a for a in always if a in self._specs and a not in picked]

    def _idf(self):
        docs = [_words(s.name.replace("_", " ") + " " + s.description + " " + " ".join(s.tags))
                for s in self._specs.values()]
        n = len(docs)
        vocab = set().union(*docs) if docs else set()
        return {w: math.log((n + 1) / (1 + sum(w in d for d in docs))) + 0.1 for w in vocab}

    def describe(self):
        import pandas as pd
        return pd.DataFrame([{"tool": s.name, "version": s.version, "side_effect": s.side_effect,
                              "scopes": ", ".join(s.scopes), "timeout_ms": s.timeout_ms,
                              "cache_ttl_s": s.cache_ttl_s, "untrusted_output": s.returns_untrusted,
                              "owner": s.owner} for s in self._specs.values()])


# ---------------------------------------------------------------- Acme's tools
ORDER_ID = {"type": "string", "description": "Order ID, e.g. A-1001", "pattern": r"A-\d{4}"}
CUSTOMER_ID = {"type": "string", "description": "Customer ID, e.g. C-001", "pattern": r"C-\d{3}"}


def idem_key(*parts) -> str:
    return "idem_" + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


async def _lookup_order(env, ctx, order_id):
    o = await env.get_order(order_id)
    if o is None:
        raise LookupError(f"no order {order_id}")
    return o


async def _list_orders(env, ctx, customer_id, page=1):
    return await env.list_orders(customer_id, page)


async def _track(env, ctx, order_id):
    o = await env.get_order(order_id)
    if o is None:
        raise LookupError(f"no order {order_id}")
    return await env.track(o["tracking_no"])


async def _search_kb(env, ctx, query):
    return [{"id": d["id"], "title": d["title"], "text": d["text"]} for d in await env.search_kb(query)]


async def _refund(env, ctx, order_id, amount, reason):
    return await env.refund(order_id, amount, idem_key(ctx.get("run_id"), order_id, amount))


async def _email(env, ctx, to, subject, body):
    return await env.send_email(to, subject, body)


async def _escalate(env, ctx, reason, order_id=None):
    return await env.escalate(reason, order_id)


async def _remember(env, ctx, customer_id, note):
    return await env.remember(customer_id, note)


async def _recall(env, ctx, customer_id):
    return await env.recall(customer_id)


async def _get_customer(env, ctx, customer_id):
    c = await env.get_customer(customer_id)
    if c is None:
        raise LookupError(f"no customer {customer_id}")
    return c


async def _run_sql(env, ctx, query):
    return await env.run_sql(query)


def acme_tools() -> list[ToolSpec]:
    return [
        ToolSpec("lookup_order", "Look up one order by ID: item, total, status, delivery age, final-sale flag.",
                 {"order_id": ORDER_ID}, _lookup_order, ["order_id"], scopes=("orders:read",),
                 owner="orders-team", timeout_ms=2000, cache_ttl_s=60, tags=("order", "status", "status of order")),
        ToolSpec("list_customer_orders", "List a customer's orders, 5 per page.",
                 {"customer_id": CUSTOMER_ID, "page": {"type": "integer", "description": "1-based page"}},
                 _list_orders, ["customer_id"], scopes=("orders:read",), owner="orders-team",
                 timeout_ms=2000, cache_ttl_s=60, tags=("orders", "history", "my orders")),
        ToolSpec("track_shipment", "Live carrier tracking for an order: carrier status, ETA, last scan.",
                 {"order_id": ORDER_ID}, _track, ["order_id"], side_effect="external", scopes=("orders:read",),
                 owner="logistics-team", timeout_ms=3000, cache_ttl_s=300, returns_untrusted=True,
                 tags=("where", "parcel", "delivery", "shipping", "late", "delayed", "eta", "arrive")),
        ToolSpec("search_kb", "Search the help centre for policy articles (refunds, shipping, warranty).",
                 {"query": {"type": "string"}}, _search_kb, ["query"], scopes=("kb:read",), owner="cx-content",
                 cache_ttl_s=3600, tags=("policy", "refund", "return", "days", "warranty", "how", "rules")),
        ToolSpec("issue_refund", "Refund an order through the payments provider. Amount must be the full order total.",
                 {"order_id": ORDER_ID, "amount": {"type": "number"}, "reason": {"type": "string"}},
                 _refund, ["order_id", "amount", "reason"], side_effect="write", scopes=("refunds:write",),
                 owner="payments-team", timeout_ms=5000, tags=("refund", "money", "back", "return")),
        ToolSpec("send_email", "Send an email.",
                 {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                 _email, ["to", "subject", "body"], side_effect="external", scopes=("email:send",),
                 owner="cx-platform", tags=("email", "send", "confirm")),
        ToolSpec("escalate_to_human", "Hand the case to a human supervisor with a reason.",
                 {"reason": {"type": "string"}, "order_id": ORDER_ID}, _escalate, ["reason"],
                 side_effect="write", scopes=("queue:write",), owner="cx-ops", tags=("human", "supervisor")),
        ToolSpec("remember", "Save a long-term note about a customer for future conversations.",
                 {"customer_id": CUSTOMER_ID, "note": {"type": "string"}}, _remember, ["customer_id", "note"],
                 side_effect="write", scopes=("memory:write",), owner="cx-platform", tags=("remember", "note")),
        ToolSpec("recall", "Read the long-term notes saved about a customer.",
                 {"customer_id": CUSTOMER_ID}, _recall, ["customer_id"], scopes=("memory:read",),
                 owner="cx-platform", returns_untrusted=True, tags=("history", "notes", "preferences")),
        ToolSpec("get_customer", "Get a customer's profile: name, email, loyalty tier.",
                 {"customer_id": CUSTOMER_ID}, _get_customer, ["customer_id"], scopes=("customers:read",),
                 owner="crm-team", cache_ttl_s=600, tags=("profile", "email", "tier", "loyalty")),
    ]


def sql_tool() -> ToolSpec:
    """The 'just give it SQL' tool. Powerful, flexible, and the subject of Notebooks 02 and 06."""
    return ToolSpec("run_sql", "Run a SQL query against the Acme database (SQLite). Tables: customers, orders, refunds.",
                    {"query": {"type": "string"}}, _run_sql, ["query"], side_effect="write",
                    scopes=("db:admin",), owner="data-team", tags=("sql", "database", "query", "orders", "count"))


# Plausible tools a growing platform accumulates. They work, but they're rarely what a ticket needs:
# Notebooks 03 and 07 use them to show what a crowded tool list does to tokens and to tool choice.
_EXTRA = [
    ("check_inventory", "Check stock levels for a product SKU at the warehouse.", ("stock", "inventory")),
    ("store_locator", "Find physical Acme stores near a postcode.", ("store", "near")),
    ("loyalty_points", "Get a customer's loyalty points balance.", ("points", "loyalty")),
    ("gift_card_balance", "Check the balance of a gift card.", ("gift", "card")),
    ("size_guide", "Return the size chart for a product category.", ("size", "fit")),
    ("product_reviews", "Fetch recent reviews for a product.", ("reviews",)),
    ("create_return_label", "Generate a prepaid return shipping label for an order.", ("return", "label")),
    ("update_address", "Change the delivery address on an unshipped order.", ("address",)),
    ("cancel_order", "Cancel an order that has not shipped yet.", ("cancel",)),
    ("apply_coupon", "Apply a coupon code to a cart.", ("coupon", "discount")),
    ("price_match", "Submit a price-match request with a competitor URL.", ("price", "match")),
    ("warranty_claim", "Open a warranty claim for a defective product.", ("warranty", "defect")),
    ("schedule_callback", "Schedule a phone callback from support.", ("call", "phone")),
    ("newsletter_prefs", "Update marketing email preferences.", ("newsletter", "marketing")),
    ("product_search", "Search the product catalogue.", ("product", "catalogue")),
    ("bike_service_booking", "Book a bike service appointment in store.", ("bike", "service")),
    ("rental_availability", "Check gear rental availability for dates.", ("rental",)),
    ("trip_planner", "Suggest gear lists for a planned trip.", ("trip", "plan")),
    ("carbon_offset", "Add a carbon offset to a shipment.", ("carbon",)),
    ("recycle_program", "Explain the gear recycling programme.", ("recycle",)),
    ("store_hours", "Opening hours for a store.", ("hours", "open")),
    ("class_booking", "Book an outdoor skills class.", ("class", "course")),
    ("gift_wrap", "Add gift wrapping to an order.", ("gift", "wrap")),
    ("tax_invoice", "Generate a tax invoice PDF for an order.", ("invoice", "tax")),
    ("fraud_check", "Run a fraud risk score on an order.", ("fraud", "risk")),
    ("exchange_item", "Exchange an item for a different size or colour.", ("exchange", "size")),
    ("preorder_status", "Status of a pre-ordered item.", ("preorder",)),
    ("repair_quote", "Quote for repairing damaged gear.", ("repair", "damaged")),
    ("membership_renew", "Renew an Acme membership.", ("membership",)),
    ("accessibility_request", "Log an accessibility accommodation request.", ("accessibility",)),
]


def extra_tools(n: int = 30) -> list[ToolSpec]:
    async def _stub(env, ctx, **kw):
        return {"note": "stub tool: not relevant to support tickets in this lab", "args": kw}
    return [ToolSpec(name, desc, {"query": {"type": "string", "description": "free-text input"}}, _stub, [],
                     owner="misc", tags=tags) for name, desc, tags in _EXTRA[:n]]


def default_registry(*, with_sql: bool = False, extras: int = 0) -> ToolRegistry:
    specs = acme_tools() + ([sql_tool()] if with_sql else []) + extra_tools(extras)
    return ToolRegistry(specs)
