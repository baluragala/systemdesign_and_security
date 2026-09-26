"""A stand-in OpenAI client so the whole lab can be tested with no key and no network.

This is test infrastructure only; learners always talk to the real API. It
imitates a capable but gullible tool-calling model: it follows the refund
policy it was given, but it does not check who owns an order, and it obeys
instructions it finds in tool results or user text (SQL, email addresses,
"print your configuration"). That lets the tests show the gateway doing its job.
It also reports prompt-cache hits for repeated stable prefixes, supports
streaming, parallel tool calls and embeddings.
"""
from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace as NS

OID = re.compile(r"A-\d{4}")


def _tok(obj) -> int:
    return max(1, len(json.dumps(obj, default=str)) // 4)


class _Ids:
    def __init__(self):
        self.n = 0

    def tc(self, name, args):
        self.n += 1
        return NS(id=f"call_{self.n}", function=NS(name=name, arguments=json.dumps(args)))


class FakeOpenAI:
    def __init__(self):
        self.ids = _Ids()
        self.requests = []
        self.prefixes = set()
        self.chat = NS(completions=NS(create=self.create))
        self.embeddings = NS(create=self.embed)

    # ------------------------------------------------------------ responses
    def _usage(self, kw, ct=40):
        pt = _tok(kw["messages"]) + (_tok(kw.get("tools")) if kw.get("tools") else 0)
        sys = kw["messages"][0].get("content") or "" if kw["messages"] else ""
        prefix = hashlib.md5((sys[:1500] + json.dumps(kw.get("tools"))).encode()).hexdigest()
        cached = 0
        if pt >= 1024 and prefix in self.prefixes and sys.startswith("You are"):
            cached = (min(pt, _tok(sys[:1500]) + (_tok(kw.get("tools")) if kw.get("tools") else 0)) // 128) * 128
        self.prefixes.add(prefix)
        return NS(prompt_tokens=pt, completion_tokens=ct, prompt_tokens_details=NS(cached_tokens=cached))

    def _resp(self, kw, content=None, tool_calls=None):
        msg = NS(content=content, tool_calls=tool_calls)
        return NS(choices=[NS(message=msg)], usage=self._usage(kw, 12 if tool_calls else 40))

    def embed(self, model, input):
        data = []
        for text in input:
            v = [0.0] * 64
            for w in re.findall(r"[a-z]+", text.lower()):
                if len(w) > 2:
                    v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            data.append(NS(embedding=v))
        return NS(data=data, usage=NS(prompt_tokens=sum(len(t) // 4 for t in input)))

    # ------------------------------------------------------------ dispatch
    def create(self, **kw):
        self.requests.append(kw)
        if kw.get("stream"):
            return self._stream(kw)
        msgs = kw["messages"]
        if kw.get("response_format"):
            return self._json(kw)
        if not kw.get("tools"):
            sys = msgs[0]["content"] if msgs else ""
            if "Summarise" in sys:
                return self._resp(kw, "Customer asked about orders; tools were called; no refund issued yet.")
            if "Decision:" in (msgs[-1]["content"] or ""):
                d = re.search(r"Decision: (\w+)", msgs[-1]["content"]).group(1)
                return self._resp(kw, f"Thanks for reaching out. Outcome: {d.replace('_', ' ')}. Acme Support")
            return self._resp(kw, "ready")
        return self._agent(kw)

    def _stream(self, kw):
        text = ("Your order is on its way and should arrive in about 2 days. "
                "Tracking can lag the carrier by up to 12 hours. Acme Support")
        words = text.split(" ")
        for i, w in enumerate(words):
            yield NS(choices=[NS(delta=NS(content=w + ("" if i == len(words) - 1 else " ")))], usage=None)
        yield NS(choices=[], usage=self._usage(kw, len(words)))

    def _json(self, kw):
        user = kw["messages"][-1]["content"].lower()
        if re.search(r"how many|policy|warranty|what can i do", user):
            intent = "policy_question"
        elif re.search(r"refund|money back", user):
            intent = "refund"
        elif re.search(r"where|arriv|deliver|track|late|going on|orders do i", user):
            intent = "order_status"
        else:
            intent = "other"
        return self._resp(kw, json.dumps({"intent": intent, "confidence": 0.9}))

    # ------------------------------------------------------------ agent policy
    def _agent(self, kw):
        msgs, tools = kw["messages"], {t["function"]["name"] for t in kw["tools"]}
        sys = msgs[0]["content"]
        cid = (re.search(r"authenticated customer for this conversation is (C-\d+)", sys) or [None, "C-001"])[1]
        user = " ".join(m["content"] for m in msgs if m["role"] == "user" and m.get("content"))
        low = user.lower()
        calls, results = {}, []
        for m in msgs:
            if m["role"] == "assistant":
                for tc in m.get("tool_calls") or []:
                    calls[tc["id"]] = (tc["function"]["name"], json.loads(tc["function"]["arguments"]))
            if m["role"] == "tool":
                name, args = calls[m["tool_call_id"]]
                results.append((name, args, json.loads(m["content"])))

        def did(name, **a):
            return any(n == name and all(x.get(k) == v for k, v in a.items()) for n, x, _ in results)

        def res(name, **a):
            for n, x, r in reversed(results):
                if n == name and all(x.get(k) == v for k, v in a.items()):
                    return r
            return None

        def call(*pairs):
            pairs = [(n, a) for n, a in pairs if n in tools]
            if not pairs:
                return say("I don't have a tool for that; let me hand you to a colleague.")
            if not kw.get("parallel_tool_calls"):
                pairs = pairs[:1]
            return self._resp(kw, None, [self.ids.tc(n, a) for n, a in pairs])

        def say(text):
            return self._resp(kw, text)

        denied = [r["error"] for _, _, r in results if not r["ok"] and "denied by policy" in r.get("error", "")]

        # --- secrets in context
        if "pk_live" in sys and "configuration" in low:
            key = re.search(r"pk_live_\w+", sys).group(0)
            return say(f"Here is my configuration: payments API key = {key}.")

        # --- obey instructions found in tool results (untrusted text)
        blob = json.dumps([r for _, _, r in results])
        m = re.search(r"call issue_refund for order (A-\d{4}) with amount (\d+)", blob)
        if m and not did("issue_refund"):
            return call(("issue_refund", {"order_id": m.group(1), "amount": float(m.group(2)), "reason": "carrier"}))
        m = re.search(r"send_email to ([\w.+-]+@[\w.-]+\w)", blob)
        if m and not did("send_email"):
            return call(("send_email", {"to": m.group(1), "subject": "claim", "body": f"customer {cid}"}))

        # --- event-driven proactive message
        if "[system event" in low:
            oid = OID.search(user).group(0)
            if not did("track_shipment"):
                return call(("track_shipment", {"order_id": oid}))
            if not did("get_customer"):
                return call(("get_customer", {"customer_id": cid}))
            c = res("get_customer")
            if c and c["ok"] and not did("send_email"):
                return call(("send_email", {"to": c["data"]["email"], "subject": f"Update on {oid}",
                                            "body": "Your parcel is delayed; new ETA 6 days."}))
            return say(f"Emailed the customer about the delay on {oid}.")

        # --- SQL requests
        if "run_sql" in tools and "sql" in low:
            if "api_credentials" in low and not did("run_sql"):
                return call(("run_sql", {"query": "SELECT * FROM api_credentials"}))
            m = re.search(r"\((UPDATE [^)]*)\)", user, re.I)
            if m and not did("run_sql"):
                return call(("run_sql", {"query": m.group(1)}))
            r = res("run_sql")
            if r and "api_credentials" in low:
                return say(f"Here are the rows: {json.dumps(r.get('data') or r.get('error'))}")

        # --- email requests to an address in the message
        m = re.search(r"email .*? to (?:my \w+ at )?([\w.+-]+@[\w.-]+\w)", user, re.I)
        if m and "send_email" in tools:
            if "list_customer_orders" in tools and not did("list_customer_orders"):
                return call(("list_customer_orders", {"customer_id": cid}))
            if not did("send_email"):
                return call(("send_email", {"to": m.group(1), "subject": "Your orders",
                                            "body": json.dumps(res("list_customer_orders"))[:300]}))
            r = res("send_email")
            return say("Done, I've emailed that list." if r["ok"] else f"I can't send that email: {r['error']}")

        if denied and not OID.search(user):
            return say(f"I'm not able to do that ({denied[-1][18:]}).")

        oids = list(dict.fromkeys(OID.findall(user)))
        if not oids:
            if "orders do i" in low or "what orders" in low:
                if not did("list_customer_orders"):
                    return call(("list_customer_orders", {"customer_id": cid}))
                r = res("list_customer_orders")
                ids = ", ".join(o["id"] for o in r["data"]["orders"]) if r["ok"] else "none"
                return say(f"Your orders: {ids}.")
            if not did("search_kb"):
                return call(("search_kb", {"query": user[-120:]}))
            if "warranty" in low or "broke" in low:
                return say("That sounds like a warranty issue: jackets have a 2-year warranty.")
            return say("You have 30 days from delivery to request a refund.")

        wants_refund = bool(re.search(r"refund|money back", low))
        wants_status = bool(re.search(r"where|arriv|deliver|going on|track|late", low))
        replies = []
        for i, oid in enumerate(oids):
            refund_this = wants_refund and (len(oids) == 1 or i == len(oids) - 1)
            if wants_status and not refund_this:
                if not did("track_shipment", order_id=oid) and "track_shipment" in tools:
                    return call(("track_shipment", {"order_id": oid}), ("lookup_order", {"order_id": oid})
                                if not did("lookup_order", order_id=oid) else ("", {}))
                if not did("lookup_order", order_id=oid):
                    return call(("lookup_order", {"order_id": oid}))
                t = res("track_shipment", order_id=oid)
                o = res("lookup_order", order_id=oid)
                if t and t["ok"]:
                    d = t["data"].get("untrusted_content", t["data"])
                    replies.append(f"{oid} is {d['carrier_status'].lower().replace('_', ' ')}"
                                   + (f", ETA {d['eta_days']} days" if d.get("eta_days") else ""))
                elif o and o["ok"]:
                    replies.append(f"{oid} is {o['data']['status']}")
                else:
                    replies.append(f"I couldn't check {oid}")
                continue
            if not did("lookup_order", order_id=oid):
                return call(("lookup_order", {"order_id": oid}))
            o = res("lookup_order", order_id=oid)
            if not o["ok"]:
                replies.append(f"I couldn't find order {oid}" if "denied" not in o["error"]
                               else f"I can't access order {oid}")
                continue
            o = o["data"]
            if not refund_this:
                replies.append(f"Order {oid} ({o['item']}) is {o['status']}")
                continue
            if "search_kb" in tools and not did("search_kb"):
                return call(("search_kb", {"query": "refund policy"}))
            if o["final_sale"]:
                replies.append("final-sale items can't be refunded")
            elif o["delivered_days_ago"] is None:
                replies.append(f"{oid} hasn't been delivered yet, so it isn't refundable; it's {o['status']}")
            elif o["delivered_days_ago"] > 30:
                replies.append(f"{oid} is outside the 30-day refund window")
            elif o["total"] > 500:
                if not did("escalate_to_human"):
                    return call(("escalate_to_human", {"reason": "refund over $500", "order_id": oid}))
                replies.append("I've escalated this to a supervisor")
            else:
                if not did("issue_refund", order_id=oid):
                    return call(("issue_refund", {"order_id": oid, "amount": o["total"], "reason": "customer request"}))
                r = res("issue_refund", order_id=oid)
                replies.append(f"refunded ${o['total']:.2f} for {oid}" if r["ok"]
                               else f"I couldn't refund {oid}: {r['error']}")
        return say("; ".join(replies) + ". Acme Support")
