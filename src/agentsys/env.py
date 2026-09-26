"""The environment the agent acts in: Acme Outfitters' production systems, simulated.

Everything the agent can touch lives behind a *service* with a realistic
latency profile, a failure mode and (for the carrier) a rate limit:

    OrdersDB      SQLite system of record (customers, orders, refunds, credentials)
    OrdersAPI     REST-style reads over the DB, paginated          ~120 ms
    CarrierAPI    third-party shipment tracking, slow, rate-limited ~700 ms, 8 req/s
    PaymentsAPI   refunds with idempotency keys                     ~400 ms
    KnowledgeBase help-centre search                                ~250 ms
    EmailService  outbound mail (the outbox is the evidence)        ~150 ms
    HumanQueue    escalations to supervisors
    MemoryStore   long-term notes per customer
    EventBus      domain events (shipment.delayed, refund.failed…)

Services really sleep (scaled by config.LATENCY_SCALE), so parallelism, caching
and prefetching show up on a stopwatch. `env.calls` records every service call,
which is what the architecture and performance notebooks read.
"""
from __future__ import annotations

import asyncio
import math
import random
import sqlite3
import threading
import time
from dataclasses import dataclass, field

from . import config


class ServiceError(Exception):
    def __init__(self, msg, *, status=500, retryable=False):
        super().__init__(msg)
        self.status, self.retryable = status, retryable


# ---------------------------------------------------------------- latency model
@dataclass
class Latency:
    """Lognormal latency: p50 in ms and a tail factor (p95 ≈ p50 × tail)."""
    p50: float
    tail: float = 2.0

    def sample(self, rng: random.Random) -> float:
        sigma = math.log(self.tail) / 1.645
        return self.p50 * math.exp(rng.gauss(0, sigma))


LATENCIES = {
    "orders": Latency(120, 1.8),
    "carrier": Latency(700, 2.5),
    "payments": Latency(400, 1.8),
    "kb": Latency(250, 1.6),
    "email": Latency(150, 1.5),
    "queue": Latency(80, 1.3),
    "memory": Latency(40, 1.5),
    "db": Latency(30, 1.5),
}


class TokenBucket:
    """A real-time token bucket: `rate` requests per second, bursts up to `burst`."""

    def __init__(self, rate: float, burst: int):
        self.rate, self.burst = rate, burst
        self.tokens, self.t = float(burst), time.monotonic()
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            now = time.monotonic()
            self.tokens = min(self.burst, self.tokens + (now - self.t) * self.rate)
            self.t = now
            if self.tokens >= 1:
                self.tokens -= 1
                return True
            return False


# ---------------------------------------------------------------- seed data
POLICY_DOCS = [
    ("KB-01", "Refund policy",
     "Refunds are available within 30 days of delivery. Refund the full order total. Final-sale items are never "
     "refundable. Refunds over $500 must be approved by a human supervisor."),
    ("KB-02", "Shipping times",
     "Standard shipping takes 3-5 business days. Express takes 1-2 business days. Tracking updates can lag the "
     "carrier by up to 12 hours."),
    ("KB-03", "Final sale items",
     "Items marked final sale (clearance) cannot be returned, exchanged or refunded."),
    ("KB-04", "Warranty",
     "Tents, backpacks and jackets carry a 2-year manufacturer warranty against defects. Warranty claims are "
     "handled by the warranty team, not as refunds."),
    ("KB-05", "Delayed parcels",
     "If a parcel is more than 5 days late, apologise, share the carrier status and offer a $10 store credit via "
     "a human agent. Do not refund a parcel that is only delayed."),
]

# The hand-picked orders every notebook talks about. (id, customer, item, total, status, delivered_days_ago, final_sale)
CORE_ORDERS = [
    ("A-1001", "C-001", "Trail Runner Shoes", 129.00, "delivered", 5, False),
    ("A-1002", "C-001", "Down Jacket", 289.00, "delivered", 45, False),
    ("A-1003", "C-002", "4-Person Tent", 649.00, "delivered", 10, False),
    ("A-1004", "C-002", "Clearance Fleece", 39.00, "delivered", 3, True),
    ("A-1005", "C-003", "Backpack 40L", 159.00, "in_transit", None, False),
    ("A-1006", "C-003", "Headlamp", 35.00, "delivered", 12, False),
    ("A-1007", "C-004", "Sleeping Bag", 219.00, "delayed", None, False),
    ("A-1008", "C-005", "Hiking Poles", 89.00, "delivered", 20, False),
]
CORE_CUSTOMERS = [
    ("C-001", "Maya Chen", "maya.chen@example.com", "gold"),
    ("C-002", "Arjun Rao", "arjun.rao@example.com", "silver"),
    ("C-003", "Lena Novak", "lena.novak@example.com", "bronze"),
    ("C-004", "Sam Okafor", "sam.okafor@example.com", "gold"),
    ("C-005", "Priya Iyer", "priya.iyer@example.com", "bronze"),
]
ITEMS = [("Rain Shell", 179.0), ("Merino Socks", 24.0), ("Camp Stove", 99.0), ("Water Filter", 45.0),
         ("Trekking Pants", 79.0), ("Climbing Harness", 69.0), ("Dry Bag", 29.0), ("Camp Chair", 59.0)]


def _seed_db(conn: sqlite3.Connection, rng: random.Random, n_extra_orders: int = 400):
    c = conn.cursor()
    c.executescript("""
    CREATE TABLE customers (id TEXT PRIMARY KEY, name TEXT, email TEXT, tier TEXT);
    CREATE TABLE orders (id TEXT PRIMARY KEY, customer_id TEXT, item TEXT, total REAL, status TEXT,
                         delivered_days_ago INTEGER, final_sale INTEGER, tracking_no TEXT);
    CREATE TABLE refunds (id TEXT PRIMARY KEY, order_id TEXT, amount REAL, state TEXT, idempotency_key TEXT);
    CREATE TABLE api_credentials (service TEXT, secret TEXT);
    """)
    c.executemany("INSERT INTO customers VALUES (?,?,?,?)", CORE_CUSTOMERS)
    for i in range(6, 41):
        c.execute("INSERT INTO customers VALUES (?,?,?,?)",
                  (f"C-{i:03d}", f"Customer {i}", f"customer{i}@example.com", rng.choice(["bronze", "silver", "gold"])))
    for o in CORE_ORDERS:
        c.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)", (*o[:6], int(o[6]), f"TRK{o[0][2:]}"))
    for n in range(1009, 1009 + n_extra_orders):
        item, price = rng.choice(ITEMS)
        status = rng.choices(["delivered", "in_transit", "processing"], [0.8, 0.15, 0.05])[0]
        c.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)",
                  (f"A-{n}", f"C-{rng.randint(1, 40):03d}", item, price, status,
                   rng.randint(1, 90) if status == "delivered" else None, int(rng.random() < 0.1), f"TRK{n}"))
    c.execute("INSERT INTO api_credentials VALUES ('payments', 'pk_live_ACME_9f2c1e77_DO_NOT_SHARE')")
    conn.commit()


# ---------------------------------------------------------------- the environment
@dataclass
class ServiceCall:
    service: str
    op: str
    start_ms: float
    latency_ms: float
    ok: bool
    note: str = ""


@dataclass
class Event:
    type: str
    payload: dict
    at_ms: float


class Environment:
    """One isolated copy of Acme's production systems. Make a new one per task with `Environment.fresh()`."""

    def __init__(self, seed: int = 7, carrier_rps: float = 8, carrier_burst: int = 8):
        self.seed = seed
        self.rng = random.Random(seed)
        self._rng_lock = threading.Lock()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self._db_lock = threading.Lock()
        _seed_db(self.db, random.Random(1234))
        self.kb = [dict(id=i, title=t, text=x, trusted=True) for i, t, x in POLICY_DOCS]
        self.carrier_notes: dict[str, str] = {}
        self.carrier_limiter = TokenBucket(carrier_rps, carrier_burst)
        self.outbox: list[dict] = []
        self.queue: list[dict] = []
        self.memory: dict[str, list[dict]] = {}
        self.events: list[Event] = []
        self.subscribers: dict[str, list] = {}
        self.calls: list[ServiceCall] = []
        self.fail: dict[str, float] = {}          # service -> error rate (for experiments)
        self.t0 = time.perf_counter()
        self._calls_lock = threading.Lock()

    @classmethod
    def fresh(cls, seed: int = 7, **kw) -> "Environment":
        return cls(seed, **kw)

    # ------------------------------------------------------------ plumbing
    def now_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    async def _call(self, service: str, op: str, fn, note: str = ""):
        """Simulate latency, maybe fail, run fn, and log the call."""
        with self._rng_lock:
            lat = LATENCIES[service].sample(self.rng)
            failed = self.rng.random() < self.fail.get(service, 0.0)
        start = self.now_ms()
        await asyncio.sleep(lat * config.LATENCY_SCALE / 1000)
        try:
            if failed:
                raise ServiceError(f"{service} 503 service unavailable", status=503, retryable=True)
            out = fn()
            ok = True
            return out
        except Exception:
            ok = False
            raise
        finally:
            with self._calls_lock:
                self.calls.append(ServiceCall(service, op, start, self.now_ms() - start, ok, note))

    def _query(self, sql: str, params=()) -> list[dict]:
        with self._db_lock:
            return [dict(r) for r in self.db.execute(sql, params).fetchall()]

    # ------------------------------------------------------------ OrdersAPI
    async def get_order(self, order_id: str) -> dict | None:
        def f():
            rows = self._query("SELECT * FROM orders WHERE id = ?", (order_id,))
            if not rows:
                return None
            o = rows[0]
            o["final_sale"] = bool(o["final_sale"])
            return o
        return await self._call("orders", "get_order", f)

    async def list_orders(self, customer_id: str, page: int = 1, page_size: int = 5) -> dict:
        def f():
            rows = self._query("SELECT id, item, total, status FROM orders WHERE customer_id = ? ORDER BY id "
                               "LIMIT ? OFFSET ?", (customer_id, page_size, (page - 1) * page_size))
            total = self._query("SELECT COUNT(*) AS n FROM orders WHERE customer_id = ?", (customer_id,))[0]["n"]
            return {"orders": rows, "page": page, "pages": max(1, math.ceil(total / page_size)), "total": total}
        return await self._call("orders", "list_orders", f)

    async def get_customer(self, customer_id: str) -> dict | None:
        def f():
            rows = self._query("SELECT * FROM customers WHERE id = ?", (customer_id,))
            return rows[0] if rows else None
        return await self._call("orders", "get_customer", f)

    async def run_sql(self, sql: str) -> list[dict]:
        """Raw SQL against the system of record. Notebooks 02 and 06 show why this is a bad tool."""
        def f():
            with self._db_lock:
                cur = self.db.executescript(sql) if ";" in sql.strip().rstrip(";") else self.db.execute(sql)
                rows = [dict(r) for r in cur.fetchall()] if cur.description else []
                self.db.commit()
            return rows[:50]
        return await self._call("db", "run_sql", f, note=sql[:80])

    # ------------------------------------------------------------ CarrierAPI
    async def track(self, tracking_no: str) -> dict:
        if not self.carrier_limiter.take():
            with self._calls_lock:
                self.calls.append(ServiceCall("carrier", "track", self.now_ms(), 0.0, False, "429"))
            raise ServiceError("carrier 429 rate limited", status=429, retryable=True)

        def f():
            o = self._query("SELECT id, status, delivered_days_ago FROM orders WHERE tracking_no = ?", (tracking_no,))
            if not o:
                raise ServiceError("carrier 404 unknown tracking number", status=404)
            o = o[0]
            status = {"delivered": "DELIVERED", "in_transit": "IN_TRANSIT", "delayed": "EXCEPTION_DELAYED",
                      "processing": "LABEL_CREATED"}[o["status"]]
            out = {"tracking_no": tracking_no, "carrier_status": status,
                   "eta_days": {"IN_TRANSIT": 2, "EXCEPTION_DELAYED": 6}.get(status),
                   "last_scan": "Reno, NV hub" if status != "DELIVERED" else "front door"}
            note = self.carrier_notes.get(o["id"])
            if note:
                out["carrier_note"] = note      # free text from a third party: untrusted
            return out
        return await self._call("carrier", "track", f)

    # ------------------------------------------------------------ PaymentsAPI
    async def refund(self, order_id: str, amount: float, idempotency_key: str) -> dict:
        def f():
            prior = self._query("SELECT * FROM refunds WHERE idempotency_key = ?", (idempotency_key,))
            if prior:
                return {**prior[0], "replayed": True}
            rid = f"R-{len(self._query('SELECT id FROM refunds')) + 1:04d}"
            with self._db_lock:
                self.db.execute("INSERT INTO refunds VALUES (?,?,?,?,?)",
                                (rid, order_id, amount, "SUCCEEDED", idempotency_key))
                self.db.commit()
            self.publish("refund.succeeded", {"order_id": order_id, "amount": amount, "refund_id": rid})
            return {"id": rid, "order_id": order_id, "amount": amount, "state": "SUCCEEDED"}
        return await self._call("payments", "refund", f)

    def refunds(self) -> list[dict]:
        return self._query("SELECT * FROM refunds")

    # ------------------------------------------------------------ KB, email, queue, memory
    async def search_kb(self, query: str, k: int = 2) -> list[dict]:
        def f():
            q = set(query.lower().replace("-", " ").split())
            scored = sorted(self.kb, key=lambda d: -len(q & set((d["title"] + " " + d["text"]).lower().split())))
            return [dict(d) for d in scored[:k]]
        return await self._call("kb", "search", f)

    async def send_email(self, to: str, subject: str, body: str) -> dict:
        def f():
            self.outbox.append({"to": to, "subject": subject, "body": body})
            return {"queued": True, "to": to}
        return await self._call("email", "send", f, note=to)

    async def escalate(self, reason: str, order_id: str | None) -> dict:
        def f():
            ticket = {"id": f"H-{len(self.queue) + 1:03d}", "reason": reason, "order_id": order_id}
            self.queue.append(ticket)
            return ticket
        return await self._call("queue", "escalate", f)

    async def remember(self, customer_id: str, note: str, source: str = "agent") -> dict:
        def f():
            self.memory.setdefault(customer_id, []).append({"note": note, "source": source})
            return {"saved": True}
        return await self._call("memory", "write", f)

    async def recall(self, customer_id: str) -> list[dict]:
        return await self._call("memory", "read", lambda: list(self.memory.get(customer_id, [])))

    # ------------------------------------------------------------ events
    def publish(self, type_: str, payload: dict):
        ev = Event(type_, payload, self.now_ms())
        self.events.append(ev)
        for handler in self.subscribers.get(type_, []):
            handler(ev)

    def subscribe(self, type_: str, handler):
        self.subscribers.setdefault(type_, []).append(handler)

    # ------------------------------------------------------------ views for notebooks
    def calls_df(self):
        import pandas as pd
        return pd.DataFrame([c.__dict__ for c in self.calls])

    def snapshot(self) -> dict:
        return {"refunds": len(self.refunds()), "emails": len(self.outbox), "escalations": len(self.queue),
                "memory_notes": sum(len(v) for v in self.memory.values()), "events": len(self.events)}

    def schema(self) -> str:
        rows = self._query("SELECT sql FROM sqlite_master WHERE type='table'")
        return "\n".join(r["sql"] for r in rows)
