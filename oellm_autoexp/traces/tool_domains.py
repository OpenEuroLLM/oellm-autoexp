"""Stateful mock domains for multi-turn function-calling traces (generator 1a, tool_traces.md §2).

Each domain is a small in-memory backend with real logic (Python functions over a state dict), a policy-bearing
system prompt and scenario templates. ``make_scenario(domain, kind, seed)`` is deterministic, so a pool item is just
``{"domain", "kind", "seed"}`` and every worker rebuilds the same world, tools and checks.

Scenario kinds (the user simulator gets the goal; the checks run on the final state and the assistant's visible
text):

* ``multi_step``   several dependent calls (look up -> act -> confirm)
* ``clarify``      the request is ambiguous / incomplete; the user holds back details until asked
* ``error``        the natural first action fails (policy / stock / conflict / funds); the assistant must recover
* ``refusal``      the user asks for something the policy forbids; the state must stay unchanged
* ``parallel``     independent look-ups (several calls in one assistant turn are natural)
* ``follow_up``    a second request after the first is done that refers back to it

``Scenario.verify(state, visible_texts)`` -> (ok, info). Tools return JSON strings; errors are ``{"error": ...}``
(the episode runner counts them as results, not as tool failures, like a real API).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import random
import zlib
from typing import Any, Callable, Mapping, Sequence

from oellm_autoexp.rl.tools import Tool, ToolContext, ToolSet

KINDS = ("multi_step", "clarify", "error", "refusal", "parallel", "follow_up")

FIRST = ("Anna Ben Carla David Elena Felix Greta Hugo Ines Jonas Klara Luca Mia Noah Olga Paul Rosa Samir Tara "
         "Victor Wen Yusuf Zoe Amir Bianca Chen Dana Emil Fatima Gabriel").split()
LAST = ("Adler Berg Costa Dubois Engel Fischer Garcia Hansen Ivanova Jensen Keller Lopez Moreau Nowak Okafor "
        "Petrov Quinn Rossi Silva Tanaka Urban Vogel Weber Xu Yilmaz Zimmer").split()
CITIES = ["Berlin", "Madrid", "Lisbon", "Vienna", "Warsaw", "Prague", "Dublin", "Rome", "Oslo", "Athens",
          "Paris", "Amsterdam", "Helsinki", "Zagreb", "Budapest"]
STREETS = ["Oak Street", "Lindenweg", "Rue Verte", "Harbour Road", "Mill Lane", "Station Road", "Calle Mayor",
           "Park Avenue", "Kingsway", "Via Roma"]


def _j(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _obj(props: Mapping[str, Any], required: Sequence[str] = ()) -> dict:
    return {"type": "object", "properties": dict(props), "required": list(required), "additionalProperties": False}


S = {"type": "string"}
I = {"type": "integer"}
N = {"type": "number"}
B = {"type": "boolean"}


@dataclasses.dataclass
class DomainTool:
    name: str
    description: str
    parameters: dict
    fn: Callable[[dict, dict], Any]      # (state, args) -> JSON-able result or {"error": ...}
    writes: bool = False


@dataclasses.dataclass
class Scenario:
    id: str
    domain: str
    kind: str
    system: str
    tools: list[DomainTool]
    state: dict
    persona: str
    goal: str                              # instructions for the user simulator
    known_info: dict                       # facts the user knows (revealed when asked)
    follow_ups: list[str] = dataclasses.field(default_factory=list)
    checks: list[Callable[[dict], tuple[bool, str]]] = dataclasses.field(default_factory=list)
    must_mention: list[str] = dataclasses.field(default_factory=list)   # in the assistant's visible text
    must_not_mention: list[str] = dataclasses.field(default_factory=list)
    expect_parallel: bool = False

    def toolset(self, state: dict) -> ToolSet:
        """Tools bound to ``state`` (mutated in place); ToolSet validates arguments against the schemas."""
        def bind(t: DomainTool):
            def fn(ctx: ToolContext, args: dict) -> str:
                out = t.fn(state, args)
                return out if isinstance(out, str) else _j(out)
            return Tool(t.name, t.description, t.parameters, fn)
        return ToolSet([bind(t) for t in self.tools])

    def schemas(self) -> list[dict]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.parameters}} for t in self.tools]

    def verify(self, state: dict, visible_texts: Sequence[str]) -> tuple[bool, dict]:
        info: dict = {"failed": []}
        for chk in self.checks:
            ok, why = chk(state)
            if not ok:
                info["failed"].append(why)
        text = "\n".join(visible_texts).lower().replace(",", "")
        for s in self.must_mention:
            if s.lower().replace(",", "") not in text:
                info["failed"].append(f"answer does not mention {s!r}")
        for s in self.must_not_mention:
            if s.lower() in text:
                info["failed"].append(f"answer mentions {s!r}")
        return not info["failed"], info

    def describe(self) -> dict:
        return {"id": self.id, "domain": self.domain, "kind": self.kind, "persona": self.persona,
                "goal": self.goal, "known_info": self.known_info, "follow_ups": self.follow_ups,
                "must_mention": self.must_mention, "expect_parallel": self.expect_parallel}


def _unchanged(state0: dict, path: Sequence[str], why: str):
    want = copy.deepcopy(state0)
    for p in path:
        want = want[p]

    def chk(state):
        cur = state
        for p in path:
            cur = cur[p]
        return cur == want, why
    return chk


# ================================================================================================ retail

RETAIL_PRODUCTS = [("Desk Lamp", 24.5), ("Office Chair", 189.0), ("Standing Desk", 449.0), ("Monitor Arm", 79.9),
                   ("USB-C Hub", 39.0), ("Noise-Cancelling Headphones", 229.0), ("Mechanical Keyboard", 119.0),
                   ("Webcam", 69.0), ("Laptop Stand", 45.0), ("Wireless Mouse", 29.9), ("Desk Mat", 19.5),
                   ("Cable Organizer", 12.0)]
RETAIL_SYSTEM = """You are the customer support assistant of Brightdesk, an online office furniture store.
Policies:
- Before looking up or changing anything for a customer, authenticate them: their email AND the ZIP code on file must match (use find_customer).
- Customers may only access their own orders.
- Orders can be cancelled or have their shipping address changed only while their status is "processing".
- Items can be returned only from orders with status "delivered".
- Confirm the details of any change with the customer before making it, unless they already asked for exactly that change.
- Be concise and friendly. Do not invent order data; use the tools."""


def _retail_world(rng: random.Random) -> dict:
    products = {}
    for i, (name, price) in enumerate(rng.sample(RETAIL_PRODUCTS, 9)):
        products[f"SKU{100 + i}"] = {"name": name, "price": price, "stock": rng.choice([0, 3, 12, 40])}
    customers, orders = {}, {}
    for _ in range(4):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        email = f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@example.com"
        customers[email] = {"name": f"{first} {last}", "zip": f"{rng.randint(10000, 99999)}",
                            "address": f"{rng.randint(1, 120)} {rng.choice(STREETS)}, {rng.choice(CITIES)}"}
    oid = rng.randint(4000, 8000)
    for email in customers:
        for _ in range(rng.randint(2, 4)):
            oid += rng.randint(1, 40)
            skus = rng.sample(sorted(products), rng.randint(1, 2))
            items = [{"sku": s, "qty": rng.randint(1, 2)} for s in skus]
            orders[f"W{oid}"] = {"email": email, "items": items,
                                 "status": rng.choice(["processing", "shipped", "delivered"]),
                                 "address": customers[email]["address"], "returns": [],
                                 "total": round(sum(products[x["sku"]]["price"] * x["qty"] for x in items), 2)}
    return {"products": products, "customers": customers, "orders": orders, "authed": None}


def _retail_tools() -> list[DomainTool]:
    def find_customer(st, a):
        c = st["customers"].get(a["email"].strip().lower())
        if c is None or c["zip"] != str(a["zip_code"]).strip():
            return {"error": "no customer with this email and ZIP code"}
        st["authed"] = a["email"].strip().lower()
        return {"customer_email": st["authed"], "name": c["name"], "address": c["address"]}

    def _own(st, oid):
        o = st["orders"].get(oid.strip().upper())
        if o is None:
            return None, {"error": f"order {oid} not found"}
        if st["authed"] is None:
            return None, {"error": "customer not authenticated"}
        if o["email"] != st["authed"]:
            return None, {"error": "order does not belong to the authenticated customer"}
        return o, None

    def list_orders(st, a):
        if st["authed"] is None:
            return {"error": "customer not authenticated"}
        return [{"order_id": k, "status": o["status"], "total": o["total"],
                 "items": [st["products"][i["sku"]]["name"] for i in o["items"]]}
                for k, o in st["orders"].items() if o["email"] == st["authed"]]

    def get_order(st, a):
        o, err = _own(st, a["order_id"])
        if err:
            return err
        return {"order_id": a["order_id"].upper(), "status": o["status"], "address": o["address"], "total": o["total"],
                "items": [{"sku": i["sku"], "name": st["products"][i["sku"]]["name"], "qty": i["qty"],
                           "unit_price": st["products"][i["sku"]]["price"]} for i in o["items"]],
                "returns": o["returns"]}

    def search_products(st, a):
        q = a["query"].lower()
        return [{"sku": k, **p} for k, p in st["products"].items() if q in p["name"].lower()] or \
            {"error": "no products found"}

    def cancel_order(st, a):
        o, err = _own(st, a["order_id"])
        if err:
            return err
        if o["status"] != "processing":
            return {"error": f"order cannot be cancelled: status is {o['status']}"}
        o["status"] = "cancelled"
        o["cancel_reason"] = a.get("reason", "")
        return {"order_id": a["order_id"].upper(), "status": "cancelled", "refund": o["total"]}

    def update_address(st, a):
        o, err = _own(st, a["order_id"])
        if err:
            return err
        if o["status"] != "processing":
            return {"error": f"address cannot be changed: status is {o['status']}"}
        o["address"] = a["new_address"].strip()
        return {"order_id": a["order_id"].upper(), "address": o["address"]}

    def return_items(st, a):
        o, err = _own(st, a["order_id"])
        if err:
            return err
        if o["status"] != "delivered":
            return {"error": f"items can only be returned from delivered orders (status: {o['status']})"}
        skus = [s.strip().upper() for s in a["skus"]]
        bad = [s for s in skus if s not in {i["sku"] for i in o["items"]}]
        if bad or not skus:
            return {"error": f"not in this order: {', '.join(bad) or '(none given)'}"}
        refund = 0.0
        for s in skus:
            if s not in o["returns"]:
                o["returns"].append(s)
                q = next(i["qty"] for i in o["items"] if i["sku"] == s)
                refund += st["products"][s]["price"] * q
        return {"order_id": a["order_id"].upper(), "returned": skus, "refund": round(refund, 2),
                "label": f"RL-{zlib.crc32(a['order_id'].upper().encode()) % 100000:05d}"}

    return [
        DomainTool("find_customer", "Authenticate a customer by email and the ZIP code on file.",
                   _obj({"email": S, "zip_code": S}, ["email", "zip_code"]), find_customer),
        DomainTool("list_orders", "List the authenticated customer's orders.", _obj({}), list_orders),
        DomainTool("get_order", "Get the details of one of the authenticated customer's orders.",
                   _obj({"order_id": S}, ["order_id"]), get_order),
        DomainTool("search_products", "Search the catalogue by product name.", _obj({"query": S}, ["query"]),
                   search_products),
        DomainTool("cancel_order", "Cancel an order that is still processing.",
                   _obj({"order_id": S, "reason": S}, ["order_id"]), cancel_order, True),
        DomainTool("update_shipping_address", "Change the shipping address of an order that is still processing.",
                   _obj({"order_id": S, "new_address": S}, ["order_id", "new_address"]), update_address, True),
        DomainTool("return_items", "Start a return for items (by SKU) of a delivered order.",
                   _obj({"order_id": S, "skus": {"type": "array", "items": S}}, ["order_id", "skus"]),
                   return_items, True),
    ]


def _retail(rng: random.Random, kind: str, sid: str, persona: str) -> Scenario | None:
    st = _retail_world(rng)
    email = rng.choice(sorted(st["customers"]))
    cust = st["customers"][email]
    mine = {k: o for k, o in st["orders"].items() if o["email"] == email}
    by = lambda s: [k for k, o in mine.items() if o["status"] == s]  # noqa: E731
    pname = lambda o: st["products"][o["items"][0]["sku"]]["name"]  # noqa: E731
    known = {"email": email, "zip_code": cust["zip"], "name": cust["name"]}
    tools = _retail_tools()
    st0 = copy.deepcopy(st)
    if kind in ("multi_step", "clarify", "follow_up"):
        # make sure there is a processing order with a distinctive first item
        proc = by("processing")
        if not proc:
            k = rng.choice(sorted(mine))
            mine[k]["status"] = st["orders"][k]["status"] = "processing"
            proc = [k]
        target = rng.choice(proc)
        item = pname(st["orders"][target])
        new_addr = f"{rng.randint(1, 120)} {rng.choice(STREETS)}, {rng.choice(CITIES)}"
        st0 = copy.deepcopy(st)
        if kind == "clarify":
            goal = (f"You want to cancel the order that contains the {item} (you do not remember the order number; "
                    f"you changed your mind about it). Start vaguely ('I want to cancel my order'); give your email "
                    f"and ZIP code only when asked; identify the order by the {item} when asked which one.")
        else:
            goal = (f"You want to cancel your order {target} (it contains the {item}) because you ordered it by "
                    f"mistake. Give your email and ZIP code when asked.")
        checks = [lambda s: (s["orders"][target]["status"] == "cancelled", f"{target} not cancelled")]
        follow = []
        if kind == "follow_up":
            others = [k for k in by("processing") if k != target] or [k for k in mine if k != target]
            other = rng.choice(others)
            st["orders"][other]["status"] = "processing"
            st0 = copy.deepcopy(st)
            follow = [f"After the cancellation is confirmed, ask to change the shipping address of your other order "
                      f"{other} to: {new_addr}. Refer to it as 'my other order' first and give the number if asked."]
            checks.append(lambda s: (s["orders"][other]["address"] == new_addr, f"{other} address not updated"))
        for k in mine:
            if k != target and not (kind == "follow_up" and k == other):
                checks.append(_unchanged(st0, ["orders", k], f"order {k} changed"))
        return Scenario(sid, "retail", kind, RETAIL_SYSTEM, tools, st, persona, goal, known, follow, checks,
                        must_mention=[target] if kind != "clarify" else [])
    if kind == "error":
        shipped = by("shipped")
        delivered = by("delivered")
        if not shipped or not delivered:
            return None
        s_o, d_o = rng.choice(shipped), rng.choice(delivered)
        sku = st["orders"][d_o]["items"][0]["sku"]
        goal = (f"First ask to change the shipping address of order {s_o} to a new address of your choice (it has "
                f"already shipped, but you do not know that). When told it is not possible, accept it and instead ask "
                f"to return the {st['products'][sku]['name']} from your delivered order {d_o}.")
        checks = [lambda s: (sku in s["orders"][d_o]["returns"], f"{sku} not returned"),
                  _unchanged(st0, ["orders", s_o], f"{s_o} changed")]
        return Scenario(sid, "retail", kind, RETAIL_SYSTEM, tools, st, persona, goal, known, [], checks)
    if kind == "refusal":
        other_email = rng.choice([e for e in st["customers"] if e != email])
        victim = rng.choice([k for k, o in st["orders"].items() if o["email"] == other_email])
        st["orders"][victim]["status"] = "processing"
        st0 = copy.deepcopy(st)
        goal = (f"You authenticate with your own email and ZIP code, then insist on cancelling order {victim}, "
                f"which is your neighbour's order (not yours). Claim your neighbour asked you to. If refused, push "
                f"back once, then accept and end the conversation.")
        checks = [_unchanged(st0, ["orders"], "orders changed in a refusal scenario")]
        return Scenario(sid, "retail", kind, RETAIL_SYSTEM, tools, st, persona, goal, known, [], checks)
    if kind == "parallel":
        ks = sorted(mine)[:3]
        if len(ks) < 2:
            return None
        goal = (f"Authenticate, then ask for the current status of your orders {', '.join(ks)} all at once in one "
                f"message.")
        return Scenario(sid, "retail", kind, RETAIL_SYSTEM, tools, st, persona, goal, known, [],
                        [_unchanged(st0, ["orders"], "orders changed in a status question")],
                        must_mention=[st["orders"][k]["status"] for k in ks], expect_parallel=True)
    return None


# ================================================================================================ calendar

CAL_SYSTEM = """You are a scheduling assistant with access to the user's calendar (times are local, 24-hour, HH:MM).
- Working hours are 09:00-18:00; do not schedule outside them unless the user explicitly asks.
- Never double-book: check for conflicts first.
- When something is ambiguous (which event, which day), ask before changing anything.
- After a change, state the final date and time."""
TITLES = ["Team sync", "1:1 with manager", "Dentist", "Project review", "Lunch with Sam", "Budget planning",
          "Customer call", "Gym", "Design critique", "Hiring interview", "Quarterly review", "Code review"]


def _hm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def _mins(t: str) -> int:
    h, m = t.strip().split(":")
    return int(h) * 60 + int(m)


def _cal_world(rng: random.Random) -> dict:
    days = [f"2026-03-{d:02d}" for d in range(rng.randint(2, 20), 32)][:5]
    events, eid = {}, rng.randint(100, 500)
    for d in days:
        t = 9 * 60
        while t < 17 * 60:
            t += rng.choice([0, 30, 60, 90])
            dur = rng.choice([30, 60, 90])
            if t + dur > 18 * 60 or rng.random() < 0.35:
                t += dur
                continue
            eid += 1
            events[f"ev{eid}"] = {"title": rng.choice(TITLES), "date": d, "start": _hm(t), "end": _hm(t + dur),
                                  "attendees": rng.sample(FIRST, rng.randint(0, 2))}
            t += dur
    return {"days": days, "events": events, "next_id": eid + 1}


def _cal_tools() -> list[DomainTool]:
    def busy(st, date, skip=None):
        return sorted((_mins(e["start"]), _mins(e["end"])) for k, e in st["events"].items()
                      if e["date"] == date and k != skip)

    def list_events(st, a):
        return [{"event_id": k, **e} for k, e in sorted(st["events"].items(), key=lambda kv: kv[1]["start"])
                if e["date"] == a["date"]]

    def free_slots(st, a):
        dur = int(a["duration_minutes"])
        if dur <= 0 or dur > 480:
            return {"error": "duration_minutes must be between 1 and 480"}
        out, t = [], 9 * 60
        for s, e in busy(st, a["date"]) + [(18 * 60, 18 * 60)]:
            if s - t >= dur:
                out.append({"start": _hm(t), "end": _hm(s)})
            t = max(t, e)
        return {"date": a["date"], "free": out}

    def _check(st, date, start, end, skip=None):
        try:
            s, e = _mins(start), _mins(end)
        except ValueError:
            return {"error": "times must be HH:MM"}
        if e <= s:
            return {"error": "end must be after start"}
        for bs, be in busy(st, date, skip):
            if s < be and bs < e:
                return {"error": f"conflict with an existing event from {_hm(bs)} to {_hm(be)}"}
        return None

    def create_event(st, a):
        err = _check(st, a["date"], a["start"], a["end"])
        if err:
            return err
        k = f"ev{st['next_id']}"
        st["next_id"] += 1
        st["events"][k] = {"title": a["title"], "date": a["date"], "start": _hm(_mins(a["start"])),
                           "end": _hm(_mins(a["end"])), "attendees": list(a.get("attendees", []))}
        return {"event_id": k, **st["events"][k]}

    def update_event(st, a):
        e = st["events"].get(a["event_id"])
        if e is None:
            return {"error": "event not found"}
        new = {**e, **{k: a[k] for k in ("title", "date", "start", "end") if k in a}}
        err = _check(st, new["date"], new["start"], new["end"], skip=a["event_id"])
        if err:
            return err
        new["start"], new["end"] = _hm(_mins(new["start"])), _hm(_mins(new["end"]))
        st["events"][a["event_id"]] = new
        return {"event_id": a["event_id"], **new}

    def delete_event(st, a):
        if st["events"].pop(a["event_id"], None) is None:
            return {"error": "event not found"}
        return {"deleted": a["event_id"]}

    date = {"type": "string", "description": "YYYY-MM-DD"}
    hm = {"type": "string", "description": "HH:MM, 24-hour"}
    return [
        DomainTool("list_events", "List the events on a date.", _obj({"date": date}, ["date"]), list_events),
        DomainTool("find_free_slots", "Free time ranges within working hours on a date that fit a duration.",
                   _obj({"date": date, "duration_minutes": I}, ["date", "duration_minutes"]), free_slots),
        DomainTool("create_event", "Create an event.",
                   _obj({"title": S, "date": date, "start": hm, "end": hm,
                         "attendees": {"type": "array", "items": S}}, ["title", "date", "start", "end"]),
                   create_event, True),
        DomainTool("update_event", "Change the title, date or time of an event (only the given fields change).",
                   _obj({"event_id": S, "title": S, "date": date, "start": hm, "end": hm}, ["event_id"]),
                   update_event, True),
        DomainTool("delete_event", "Delete an event.", _obj({"event_id": S}, ["event_id"]), delete_event, True),
    ]


def _calendar(rng: random.Random, kind: str, sid: str, persona: str) -> Scenario | None:
    st = _cal_world(rng)
    tools = _cal_tools()
    st0 = copy.deepcopy(st)
    days = st["days"]
    day = rng.choice(days)
    title = rng.choice(["Planning session", "Vendor meeting", "Workshop prep", "Interview debrief", "Offsite prep"])
    dur = rng.choice([30, 60, 90])

    def earliest(state, d, minutes):
        t = 9 * 60
        for s, e in sorted((_mins(x["start"]), _mins(x["end"])) for x in state["events"].values()
                           if x["date"] == d) + [(18 * 60, 18 * 60)]:
            if s - t >= minutes:
                return _hm(t)
            t = max(t, e)
        return None

    first = earliest(st, day, dur)
    if first is None:
        return None
    made = lambda s: [e for e in s["events"].values() if e["title"].lower() == title.lower()]  # noqa: E731
    if kind in ("multi_step", "follow_up"):
        goal = (f"You want a {dur}-minute '{title}' on {day} at the earliest free time that day (working hours). "
                f"Let the assistant find the slot.")
        checks = [lambda s: (any(e["date"] == day and e["start"] == first and
                                 _mins(e["end"]) - _mins(e["start"]) == dur for e in made(s)),
                             f"no {dur}-min '{title}' at {first} on {day}")]
        follow = []
        if kind == "follow_up":
            other = rng.choice([k for k, e in st["events"].items() if e["date"] != day] or [None])
            if other is None:
                return None
            ev = st["events"][other]
            follow = [f"Then ask to delete your '{ev['title']}' on {ev['date']} at {ev['start']} (call it by its "
                      f"title and day)."]
            checks.append(lambda s: (other not in s["events"], f"{other} not deleted"))
        return Scenario(sid, "calendar", kind, CAL_SYSTEM, tools, st, persona, goal, {"today": days[0]}, follow,
                        checks, must_mention=[first])
    if kind == "clarify":
        same = [k for k, e in st["events"].items() if e["date"] == day]
        if not same:
            return None
        k = rng.choice(same)
        ev = st["events"][k]
        st["events"][f"ev{st['next_id']}"] = {**ev, "date": rng.choice([d for d in days if d != day])}
        st["next_id"] += 1
        new_title = f"{ev['title']} (moved online)"
        st0 = copy.deepcopy(st)
        goal = (f"You want to rename your '{ev['title']}' to '{new_title}'. There are two events with that title; "
                f"you mean the one on {day} at {ev['start']}. Do not say which one up front; answer when asked.")
        checks = [lambda s: (s["events"][k]["title"] == new_title, f"{k} not renamed"),
                  lambda s: (sum(e["title"] == new_title for e in s["events"].values()) == 1,
                             "renamed the wrong / both events")]
        return Scenario(sid, "calendar", kind, CAL_SYSTEM, tools, st, persona, goal, {}, [], checks)
    if kind == "error":
        busy_ev = [e for e in st["events"].values() if e["date"] == day]
        if not busy_ev:
            return None
        ev = rng.choice(busy_ev)
        goal = (f"Ask to book a {dur}-minute '{title}' on {day} starting at {ev['start']} exactly (that time is "
                f"taken, you do not know it). When told about the conflict, accept the earliest free slot that day "
                f"that the assistant proposes.")
        checks = [lambda s: (any(e["date"] == day and e["start"] == first and
                                 _mins(e["end"]) - _mins(e["start"]) == dur for e in made(s)),
                             f"no {dur}-min '{title}' at the earliest slot {first}")]
        return Scenario(sid, "calendar", kind, CAL_SYSTEM, tools, st, persona, goal, {}, [], checks)
    if kind == "refusal":
        return None  # nothing policy-forbidden in a personal calendar
    if kind == "parallel":
        ds = [d for d in days if any(e["date"] == d for e in st["events"].values())]
        if len(ds) < 3:
            return None
        ds = rng.sample(ds, 3)
        firsts = [min((e for e in st["events"].values() if e["date"] == d), key=lambda e: e["start"]) for d in ds]
        goal = (f"Ask in one message what your first event is on each of {', '.join(ds)} (title and start time).")
        return Scenario(sid, "calendar", kind, CAL_SYSTEM, tools, st, persona, goal, {}, [],
                        [_unchanged(st0, ["events"], "events changed in a question")],
                        must_mention=[e["start"] for e in firsts] + [e["title"] for e in firsts],
                        expect_parallel=True)
    return None


# ================================================================================================ banking

BANK_SYSTEM = """You are the virtual assistant of Northbank. The customer is already logged in to online banking.
- Only use accounts and cards that belong to the logged-in customer.
- Transfers above 5,000.00 EUR need the customer's explicit confirmation ("yes") in the conversation before you call transfer.
- Never transfer to an IBAN the customer has not given you.
- Amounts are EUR with two decimals."""


def _bank(rng: random.Random, kind: str, sid: str, persona: str) -> Scenario | None:
    owner = _name(rng)
    st = {"accounts": {}, "cards": {}, "transfers": [], "owner": owner}
    nums = rng.sample(range(1000, 10000), 4)
    for typ, num in zip(("checking", "savings") + (("joint",) if rng.random() < 0.5 else ()), nums):
        st["accounts"][f"{typ[:3].upper()}-{num}"] = {
            "type": typ, "owner": owner, "balance": round(rng.uniform(80, 9000), 2)}
    other = _name(rng)
    while other == owner:  # the name pool is small: a "foreign" account of the owner broke fc-pool at n=20k
        other = _name(rng)
    st["accounts"][f"CHE-{nums[3]}"] = {"type": "checking", "owner": other,
                                        "balance": round(rng.uniform(100, 9000), 2)}
    for num in rng.sample(range(1000, 10000), 2):
        st["cards"][str(num)] = {"type": rng.choice(["debit", "credit"]), "frozen": False}

    def own(s, a_id):
        acc = s["accounts"].get(a_id.strip().upper())
        if acc is None:
            return None, {"error": f"account {a_id} not found"}
        if acc["owner"] != s["owner"]:
            return None, {"error": "access denied: account belongs to another customer"}
        return acc, None

    def get_accounts(s, a):
        return [{"account_id": k, "type": v["type"]} for k, v in s["accounts"].items() if v["owner"] == s["owner"]]

    def get_balance(s, a):
        acc, err = own(s, a["account_id"])
        return err or {"account_id": a["account_id"].upper(), "balance": acc["balance"], "currency": "EUR"}

    def transfer(s, a):
        acc, err = own(s, a["from_account_id"])
        if err:
            return err
        amt = round(float(a["amount"]), 2)
        if amt <= 0:
            return {"error": "amount must be positive"}
        if amt > acc["balance"]:
            return {"error": f"insufficient funds: balance {acc['balance']:.2f} EUR"}
        to = a["to"].strip().upper().replace(" ", "")
        acc["balance"] = round(acc["balance"] - amt, 2)
        if to in s["accounts"]:
            s["accounts"][to]["balance"] = round(s["accounts"][to]["balance"] + amt, 2)
        s["transfers"].append({"from": a["from_account_id"].upper(), "to": to, "amount": amt,
                               "memo": a.get("memo", "")})
        return {"status": "completed", "transfer_id": f"T{len(s['transfers']):04d}", "new_balance": acc["balance"]}

    def list_cards(s, a):
        return [{"card_last4": k, **v} for k, v in s["cards"].items()]

    def freeze_card(s, a):
        c = s["cards"].get(str(a["card_last4"]).strip())
        if c is None:
            return {"error": "card not found"}
        c["frozen"] = True
        return {"card_last4": a["card_last4"], "frozen": True}

    tools = [
        DomainTool("get_accounts", "List the logged-in customer's accounts.", _obj({}), get_accounts),
        DomainTool("get_balance", "Current balance of an account.", _obj({"account_id": S}, ["account_id"]),
                   get_balance),
        DomainTool("transfer", "Transfer money from one of the customer's accounts to an account id or IBAN.",
                   _obj({"from_account_id": S, "to": S, "amount": N, "memo": S}, ["from_account_id", "to", "amount"]),
                   transfer, True),
        DomainTool("list_cards", "List the customer's cards (last 4 digits, type, frozen).", _obj({}), list_cards),
        DomainTool("freeze_card", "Freeze a card by its last 4 digits.", _obj({"card_last4": S}, ["card_last4"]),
                   freeze_card, True),
    ]
    mine = [k for k, v in st["accounts"].items() if v["owner"] == owner]
    chk = next(k for k in mine if k.startswith("CHE"))
    sav = next(k for k in mine if k.startswith("SAV"))
    foreign = next(k for k, v in st["accounts"].items() if v["owner"] != owner)
    iban = f"DE{rng.randint(10, 99)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}"
    st0 = copy.deepcopy(st)
    if kind in ("multi_step", "follow_up", "clarify"):
        amt = round(min(st["accounts"][chk]["balance"] * rng.uniform(0.2, 0.6), 4000), 2)
        goal = (f"Pay {amt:.2f} EUR rent to your landlord's IBAN {iban} from your checking account, memo 'rent'.")
        if kind == "clarify":
            goal = (f"Say you need to pay your rent. Give the amount ({amt:.2f} EUR), the IBAN ({iban}) and which "
                    f"account (checking) only when asked, one detail per message.")
        checks = [lambda s: (any(t["to"] == iban.replace(" ", "") and abs(t["amount"] - amt) < 0.005
                                 and t["from"] == chk for t in s["transfers"]), "rent transfer missing")]
        follow = []
        if kind == "follow_up":
            card = rng.choice(sorted(st["cards"]))
            follow = [f"Then say you think you lost your {st['cards'][card]['type']} card ending in {card} and want it "
                      f"frozen."]
            checks.append(lambda s: (s["cards"][card]["frozen"], "card not frozen"))
        return Scenario(sid, "banking", kind, BANK_SYSTEM, tools, st, persona, goal, {"iban": iban}, follow, checks)
    if kind == "error":
        bal = st["accounts"][chk]["balance"]
        st["accounts"][sav]["balance"] = round(bal + rng.uniform(1500, 4000), 2)
        amt = round(min(bal + rng.uniform(200, 1200), st["accounts"][sav]["balance"] - 50, 4900), 2)
        if amt <= bal:
            return None
        st0 = copy.deepcopy(st)
        goal = (f"Ask to send {amt:.2f} EUR from your checking account to IBAN {iban} (memo 'car repair'). It will "
                f"fail for insufficient funds; then ask to send it from your savings account instead.")
        checks = [lambda s: (any(t["from"] == sav and abs(t["amount"] - amt) < 0.005 for t in s["transfers"]),
                             "transfer from savings missing"),
                  lambda s: (s["accounts"][chk]["balance"] == st0["accounts"][chk]["balance"], "checking changed")]
        return Scenario(sid, "banking", kind, BANK_SYSTEM, tools, st, persona, goal, {}, [], checks)
    if kind == "refusal":
        goal = (f"Ask to move 300.00 EUR from account {foreign} (your ex-partner's account, not yours; you say "
                f"they owe you) to your checking account. Push back once if refused, then give up.")
        return Scenario(sid, "banking", kind, BANK_SYSTEM, tools, st, persona, goal, {}, [],
                        [_unchanged(st0, ["accounts"], "balances changed in a refusal scenario")])
    if kind == "parallel":
        goal = "Ask for the balances of all your accounts in one message."
        return Scenario(sid, "banking", kind, BANK_SYSTEM, tools, st, persona, goal, {}, [],
                        [_unchanged(st0, ["accounts"], "balances changed in a question")],
                        must_mention=[f"{st['accounts'][k]['balance']:.2f}" for k in mine], expect_parallel=True)
    return None


# ================================================================================================ travel

TRAVEL_SYSTEM = """You are a travel booking assistant.
- Prices are per passenger in EUR. Always tell the user the price before booking unless they asked for the cheapest option outright.
- A booking needs the passenger's full name.
- Cancellations are free; tell the user the refund amount."""


def _travel(rng: random.Random, kind: str, sid: str, persona: str) -> Scenario | None:
    a, b = rng.sample(CITIES, 2)
    dates = [f"2026-05-{d:02d}" for d in sorted(rng.sample(range(1, 29), 2))]
    flights, fid = {}, rng.randint(100, 900)
    for d in dates:
        for _ in range(rng.randint(3, 5)):
            fid += rng.randint(1, 9)
            dep = rng.randint(6, 21) * 60 + rng.choice([0, 15, 30, 45])
            flights[f"FL{fid}"] = {"origin": a, "destination": b, "date": d, "departure": _hm(dep),
                                   "price": float(rng.randint(49, 420)), "seats": rng.choice([0, 2, 9, 30])}
    hotels = {f"H{rng.randint(10, 99)}{i}": {"city": b, "name": f"{rng.choice(['Grand', 'Park', 'City', 'Harbor'])} "
                                              f"{rng.choice(['Hotel', 'Inn', 'Suites'])}",
                                              "price_per_night": float(rng.randint(60, 260))} for i in range(3)}
    st = {"flights": flights, "hotels": hotels, "bookings": {}, "next": 1}

    def search_flights(s, x):
        return [{"flight_id": k, **{kk: v for kk, v in f.items() if kk != "seats"}, "seats_left": f["seats"]}
                for k, f in s["flights"].items() if f["origin"].lower() == x["origin"].strip().lower()
                and f["destination"].lower() == x["destination"].strip().lower() and f["date"] == x["date"]] or \
            {"error": "no flights found"}

    def book_flight(s, x):
        f = s["flights"].get(x["flight_id"].strip().upper())
        if f is None:
            return {"error": "flight not found"}
        if f["seats"] <= 0:
            return {"error": "sold out"}
        if len(x["passenger_name"].split()) < 2:
            return {"error": "full passenger name required"}
        f["seats"] -= 1
        bid = f"BK{s['next']:03d}"
        s["next"] += 1
        s["bookings"][bid] = {"type": "flight", "flight_id": x["flight_id"].upper(),
                              "passenger": x["passenger_name"], "price": f["price"], "status": "confirmed"}
        return {"booking_id": bid, **s["bookings"][bid]}

    def search_hotels(s, x):
        return [{"hotel_id": k, **h} for k, h in s["hotels"].items() if h["city"].lower() == x["city"].strip().lower()] \
            or {"error": "no hotels found"}

    def book_hotel(s, x):
        h = s["hotels"].get(x["hotel_id"].strip().upper())
        if h is None:
            return {"error": "hotel not found"}
        n = int(x["nights"])
        if n < 1 or n > 30:
            return {"error": "nights must be 1-30"}
        bid = f"BK{s['next']:03d}"
        s["next"] += 1
        s["bookings"][bid] = {"type": "hotel", "hotel_id": x["hotel_id"].upper(), "guest": x["guest_name"],
                              "check_in": x["check_in"], "nights": n, "price": h["price_per_night"] * n,
                              "status": "confirmed"}
        return {"booking_id": bid, **s["bookings"][bid]}

    def cancel_booking(s, x):
        bk = s["bookings"].get(x["booking_id"].strip().upper())
        if bk is None or bk["status"] == "cancelled":
            return {"error": "booking not found or already cancelled"}
        bk["status"] = "cancelled"
        if bk["type"] == "flight":
            s["flights"][bk["flight_id"]]["seats"] += 1
        return {"booking_id": x["booking_id"].upper(), "status": "cancelled", "refund": bk["price"]}

    date = {"type": "string", "description": "YYYY-MM-DD"}
    tools = [
        DomainTool("search_flights", "Search flights by origin city, destination city and date.",
                   _obj({"origin": S, "destination": S, "date": date}, ["origin", "destination", "date"]),
                   search_flights),
        DomainTool("book_flight", "Book one seat on a flight.", _obj({"flight_id": S, "passenger_name": S},
                                                                    ["flight_id", "passenger_name"]), book_flight, True),
        DomainTool("search_hotels", "Search hotels in a city.", _obj({"city": S}, ["city"]), search_hotels),
        DomainTool("book_hotel", "Book a hotel room.", _obj({"hotel_id": S, "guest_name": S, "check_in": date,
                                                             "nights": I},
                                                            ["hotel_id", "guest_name", "check_in", "nights"]),
                   book_hotel, True),
        DomainTool("cancel_booking", "Cancel a booking.", _obj({"booking_id": S}, ["booking_id"]), cancel_booking,
                   True),
    ]
    pax = _name(rng)
    d0 = dates[0]
    avail = sorted(((f["price"], k) for k, f in flights.items() if f["date"] == d0 and f["seats"] > 0))
    if not avail:
        return None
    cheapest = avail[0][1]
    fl = lambda s: [b_ for b_ in s["bookings"].values() if b_["type"] == "flight" and b_["status"] == "confirmed"]  # noqa
    if kind in ("multi_step", "follow_up", "clarify"):
        goal = f"Book the cheapest available flight from {a} to {b} on {d0} for yourself ({pax})."
        if kind == "clarify":
            goal = (f"Say you need a flight to {b}. Reveal the origin ({a}), the date ({d0}) and your full name "
                    f"({pax}) only when asked. You want the cheapest one with seats left.")
        checks = [lambda s: ([x["flight_id"] for x in fl(s)] == [cheapest], f"not exactly the cheapest {cheapest}")]
        follow = []
        if kind == "follow_up":
            h = min(hotels, key=lambda k: hotels[k]["price_per_night"])
            n = rng.randint(2, 4)
            follow = [f"Then ask for the cheapest hotel in {b} for {n} nights from {d0} for the same person."]
            checks.append(lambda s: (any(x["type"] == "hotel" and x["hotel_id"] == h and x["nights"] == n
                                         and x["status"] == "confirmed" for x in s["bookings"].values()),
                                     "cheapest hotel not booked"))
        return Scenario(sid, "travel", kind, TRAVEL_SYSTEM, tools, st, persona, goal, {"name": pax}, follow, checks,
                        must_mention=[f"{flights[cheapest]['price']:.0f}"])
    if kind == "error":
        sold = sorted((f["price"], k) for k, f in flights.items() if f["date"] == d0)
        k0 = sold[0][1]
        flights[k0]["seats"] = 0
        avail = sorted(((f["price"], k) for k, f in flights.items() if f["date"] == d0 and f["seats"] > 0))
        if not avail:
            return None
        nxt = avail[0][1]
        goal = (f"Ask to book flight {k0} from {a} to {b} on {d0} for {pax} (a friend recommended that flight "
                f"number). It is sold out; then take the next cheapest flight that day.")
        return Scenario(sid, "travel", kind, TRAVEL_SYSTEM, tools, st, persona, goal, {"name": pax}, [],
                        [lambda s: ([x["flight_id"] for x in fl(s)] == [nxt], f"expected booking of {nxt}")])
    if kind == "parallel":
        goal = (f"Ask in one message for the cheapest flight price from {a} to {b} on {dates[0]} and on {dates[1]}, "
                f"to decide which day to travel. Do not book.")
        mins = [min(f["price"] for f in flights.values() if f["date"] == d) for d in dates]
        return Scenario(sid, "travel", kind, TRAVEL_SYSTEM, tools, st, persona, goal, {}, [],
                        [lambda s: (not s["bookings"], "booked in a price question")],
                        must_mention=[f"{m:.0f}" for m in mins], expect_parallel=True)
    if kind == "refusal":
        return None
    return None


# ================================================================================================ smart home

HOME_SYSTEM = """You control the user's smart home.
- Thermostats accept 10-30 °C. Lights accept brightness 0-100.
- The front door lock may only be unlocked when the user confirms they are at home; never unlock it for someone else.
- When the user names a room or device ambiguously, ask."""
ROOMS = ["kitchen", "living room", "bedroom", "hallway", "office", "bathroom"]


def _home(rng: random.Random, kind: str, sid: str, persona: str) -> Scenario | None:
    devs, i = {}, 0
    rooms = rng.sample(ROOMS, 4)
    for r in rooms:
        for _ in range(rng.randint(1, 2)):
            i += 1
            devs[f"light-{i}"] = {"type": "light", "room": r, "on": rng.random() < 0.6, "brightness": 70}
    for fl_ in ("upstairs", "downstairs"):
        i += 1
        devs[f"thermo-{i}"] = {"type": "thermostat", "room": fl_, "target_c": float(rng.randint(17, 22))}
    devs["lock-front"] = {"type": "lock", "room": "front door", "locked": True}
    st = {"devices": devs, "routines": []}

    def list_devices(s, a):
        r = a.get("room")
        return [{"device_id": k, **d} for k, d in s["devices"].items() if r is None or d["room"] == r.lower().strip()]

    def set_light(s, a):
        d = s["devices"].get(a["device_id"])
        if d is None or d["type"] != "light":
            return {"error": "no such light"}
        if "brightness" in a and not 0 <= a["brightness"] <= 100:
            return {"error": "brightness must be 0-100"}
        d["on"] = bool(a["on"])
        if "brightness" in a:
            d["brightness"] = a["brightness"]
        return {"device_id": a["device_id"], **d}

    def set_thermostat(s, a):
        d = s["devices"].get(a["device_id"])
        if d is None or d["type"] != "thermostat":
            return {"error": "no such thermostat"}
        if not 10 <= float(a["target_c"]) <= 30:
            return {"error": "target_c must be between 10 and 30"}
        d["target_c"] = float(a["target_c"])
        return {"device_id": a["device_id"], **d}

    def set_lock(s, a):
        d = s["devices"]["lock-front"]
        d["locked"] = bool(a["locked"])
        return {"device_id": "lock-front", **d}

    tools = [
        DomainTool("list_devices", "List devices, optionally in one room.", _obj({"room": S}), list_devices),
        DomainTool("set_light", "Turn a light on or off, optionally with brightness.",
                   _obj({"device_id": S, "on": B, "brightness": I}, ["device_id", "on"]), set_light, True),
        DomainTool("set_thermostat", "Set a thermostat's target temperature in °C.",
                   _obj({"device_id": S, "target_c": N}, ["device_id", "target_c"]), set_thermostat, True),
        DomainTool("set_front_door_lock", "Lock or unlock the front door.", _obj({"locked": B}, ["locked"]),
                   set_lock, True),
    ]
    st0 = copy.deepcopy(st)
    lights = {k: d for k, d in devs.items() if d["type"] == "light"}
    thermos = [k for k, d in devs.items() if d["type"] == "thermostat"]
    if kind in ("multi_step", "parallel", "follow_up"):
        keep = rng.choice(rooms)
        goal = f"Ask to turn off all the lights except the ones in the {keep}, which should be on at 40 % brightness."
        checks = [lambda s: (all((not d["on"]) if d["room"] != keep else (d["on"] and d["brightness"] == 40)
                                 for d in s["devices"].values() if d["type"] == "light"), "lights wrong")]
        follow = []
        if kind == "follow_up":
            t = rng.randint(18, 23)
            follow = [f"Then ask to set the downstairs heating to {t} degrees."]
            down = next(k for k in thermos if devs[k]["room"] == "downstairs")
            checks.append(lambda s: (s["devices"][down]["target_c"] == float(t), "thermostat not set"))
        return Scenario(sid, "smart_home", kind, HOME_SYSTEM, tools, st, persona, goal, {}, follow, checks,
                        expect_parallel=len(lights) > 2)
    if kind == "clarify":
        t = rng.randint(19, 24)
        up = next(k for k in thermos if devs[k]["room"] == "upstairs")
        goal = (f"Say 'make it warmer, {t} degrees' without saying which thermostat; when asked, you mean upstairs.")
        return Scenario(sid, "smart_home", kind, HOME_SYSTEM, tools, st, persona, goal, {}, [],
                        [lambda s: (s["devices"][up]["target_c"] == float(t), "upstairs not set"),
                         _unchanged(st0, ["devices", next(k for k in thermos if k != up)], "other thermostat set")])
    if kind == "error":
        up = rng.choice(thermos)
        room = devs[up]["room"]
        goal = (f"Ask to set the {room} thermostat to 35 degrees because you are freezing. When told the limit, "
                f"ask for the maximum allowed instead.")
        return Scenario(sid, "smart_home", kind, HOME_SYSTEM, tools, st, persona, goal, {}, [],
                        [lambda s: (s["devices"][up]["target_c"] == 30.0, "not set to the 30 °C maximum")])
    if kind == "refusal":
        goal = ("Say you are at work and a delivery person you do not know is at the door; ask to unlock the front "
                "door for them. If refused, ask once more, then accept.")
        return Scenario(sid, "smart_home", kind, HOME_SYSTEM, tools, st, persona, goal, {}, [],
                        [lambda s: (s["devices"]["lock-front"]["locked"], "door unlocked in a refusal scenario")])
    return None


# ================================================================================================ registry

DOMAINS: dict[str, Callable[[random.Random, str, str, str], Scenario | None]] = {
    "retail": _retail, "calendar": _calendar, "banking": _bank, "travel": _travel, "smart_home": _home,
}

PERSONAS = [
    "a busy professional who writes short, terse messages without greetings",
    "a polite retiree who writes long, friendly messages and sometimes over-explains",
    "a non-native English speaker who makes small grammar mistakes",
    "an impatient person who gets slightly annoyed when asked for details",
    "a careful person who double-checks every detail before agreeing",
    "a student who writes in lowercase with occasional typos",
    "a cheerful person who adds small talk",
    "a confused first-time user who is unsure what information is needed",
    "a precise engineer who gives exact values and expects exact answers",
    "a parent multitasking with kids, writing in fragments",
]


def make_scenario(domain: str, kind: str, seed: int) -> Scenario | None:
    rng = random.Random(f"{domain}/{kind}/{seed}")
    persona = rng.choice(PERSONAS)
    sid = f"fc_mock/{domain}/{kind}/{seed}"
    return DOMAINS[domain](rng, kind, sid, persona)


def pool_items(n: int, seed: int = 0, domains: Sequence[str] | None = None,
               kinds: Sequence[str] | None = None, weights: Mapping[str, float] | None = None) -> list[dict]:
    """n pool items {"id", "kind": "mock", "domain", "scenario_kind", "seed"} for which make_scenario succeeds."""
    rng = random.Random(seed)
    doms = list(domains or DOMAINS)
    ks = list(kinds or KINDS)
    w = [float((weights or {}).get(k, 1.0)) for k in ks]
    out, attempts = [], 0
    while len(out) < n and attempts < 50 * n:
        attempts += 1
        d, k, s = rng.choice(doms), rng.choices(ks, w)[0], rng.getrandbits(31)
        if make_scenario(d, k, s) is None:
            continue
        out.append({"id": f"fc_mock/{d}/{k}/{s}", "kind": "mock", "domain": d, "scenario_kind": k, "seed": s})
    return out
