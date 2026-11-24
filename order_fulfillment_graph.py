from __future__ import annotations

import math
import os
import re
import sqlite3
import sys
import json
from collections import Counter
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
OLLAMA_MODEL = "qwen2.5:3b"
USE_OLLAMA = os.environ.get("USE_OLLAMA", "1") == "1"
BUSINESS_DB = "orders.db"          # inventory, orders, courier contracts
CHECKPOINT_DB = "checkpoints.db"   # LangGraph checkpoints (graph state per order)
DEFAULT_APPROVAL_THRESHOLD = 5000.0  # only used if the policy clause cannot be parsed


def call_ollama(prompt: str) -> Optional[str]:
    """Phrase a message with the local LLM; None means 'use the template'."""
    if not USE_OLLAMA:
        return None
    try:
        import ollama

        r = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}])
        return r["message"]["content"].strip()
    except Exception:
        return None


def phrase(template: str, trace_tag: str, trace: List[str]) -> str:
    """The template carries every fact. The LLM may only reword it."""
    prompt = (
        "Rewrite this customer message in a polite, friendly tone, under 40 words. "
        "Keep every number and name exactly as given, and add no new facts or numbers:\n"
        + template
    )
    out = call_ollama(prompt)
    if out is None:
        trace.append(f"[{trace_tag}] LLM unavailable/off -> used template message")
        return template
    trace.append(f"[{trace_tag}] message reworded via Ollama ({OLLAMA_MODEL})")
    return out


# ==========================================================================
# UNIT 3a - SQLite persistent store (inventory, orders, courier contracts)
# ==========================================================================
@contextmanager
def connect():
    conn = sqlite3.connect(BUSINESS_DB)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS inventory (
                item TEXT PRIMARY KEY, stock INTEGER NOT NULL, unit_price REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY, item TEXT, quantity INTEGER, requested_qty INTEGER,
                order_value REAL, status TEXT, courier TEXT, shipping_cost REAL, reason TEXT);
            CREATE TABLE IF NOT EXISTS courier_contracts (
                order_id TEXT PRIMARY KEY, courier TEXT, price REAL, status TEXT);
            """
        )
        c.executemany(
            "INSERT OR REPLACE INTO inventory VALUES (?,?,?)",
            [("widget", 50, 500.0), ("gadget", 5, 1200.0), ("gizmo", 0, 800.0),
             ("sprocket", 5, 300.0), ("bracket", 6, 250.0)],
        )


# A stale cache the "buggy" inventory agent reads from (gizmo sold out since).
STALE_INVENTORY_CACHE = {"widget": 50, "gadget": 5, "gizmo": 40}


# ==========================================================================
# UNIT 3c - RAG over a shipping policy (pure-Python TF-IDF retrieval)
# ==========================================================================
SHIPPING_POLICY = [
    "P1: Standard delivery takes 3 to 5 working days within the same state and 5 to 8 working days across states.",
    "P2: Orders with a total value above Rs 5000 are high-value orders and require manual approval before dispatch.",
    "P3: A courier may bid only if the parcel weight and the delivery distance are within the courier's published limits; ineligible couriers must decline the bid.",
    "P4: The cheapest eligible bid wins the shipping contract. If two bids have the same price, the tie is broken alphabetically by courier name.",
    "P5: If stock cannot be reserved at confirmation time, the order must be declined and any shipping contract cancelled.",
    "P6: Shipping charges are not refundable once the parcel has been handed to the courier.",
    "P7: If stock is short but some units are available, the customer is offered the available quantity once; if the customer declines the offer, the order is cancelled.",
]
_STOP = {"a", "an", "the", "is", "are", "of", "to", "in", "at", "if", "be", "by", "and", "or",
         "do", "does", "what", "how", "who", "when", "can", "any", "has", "have", "with"}


def _tok(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in _STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # crude stemming: states -> state, takes -> take
        out.append(w)
    return out


class PolicyIndex:
    def __init__(self, clauses: List[str]):
        self.clauses = clauses
        self.docs = [Counter(_tok(c)) for c in clauses]
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(clauses)
        self.idf = {w: math.log((1 + n) / (1 + k)) + 1 for w, k in df.items()}
        self.vecs = [self._vec(d) for d in self.docs]

    def _vec(self, counts: Counter) -> Dict[str, float]:
        return {w: tf * self.idf.get(w, 0.0) for w, tf in counts.items()}

    @staticmethod
    def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
        dot = sum(v * b.get(w, 0.0) for w, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, k: int = 2):
        q = self._vec(Counter(_tok(query)))
        scored = sorted(((self._cos(q, v), i) for i, v in enumerate(self.vecs)), reverse=True)
        return [(round(s, 3), self.clauses[i]) for s, i in scored[:k] if s > 0]


POLICY = PolicyIndex(SHIPPING_POLICY)


# ==========================================================================
# UNIT 4b - Couriers and contract-net bidding
# ==========================================================================
class Courier:
    def __init__(self, name: str, base: float, rate: float, max_kg: float, max_km: float):
        self.name, self.base, self.rate, self.max_kg, self.max_km = name, base, rate, max_kg, max_km

    def bid(self, task: Dict[str, float]) -> Dict[str, Any]:
        kg, km = task["total_kg"], task["distance_km"]
        if kg > self.max_kg:
            return {"courier": self.name, "eligible": False, "price": None,
                    "note": f"weight {kg:g}kg > limit {self.max_kg:g}kg"}
        if km > self.max_km:
            return {"courier": self.name, "eligible": False, "price": None,
                    "note": f"distance {km:g}km > limit {self.max_km:g}km"}
        price = round(self.base + self.rate * kg * km, 2)
        return {"courier": self.name, "eligible": True, "price": price, "note": "within limits"}


COURIERS = [
    Courier("SpeedEx", base=80, rate=1.0, max_kg=20, max_km=1000),
    Courier("BudgetShip", base=40, rate=0.8, max_kg=5, max_km=400),
    Courier("HeavyHaul", base=200, rate=0.6, max_kg=200, max_km=2000),
]


def run_contract_net(task: Dict[str, float]):
    """Manager announces the task, every courier answers (bid or decline),
    manager awards the contract to the cheapest ELIGIBLE bid (ties: by name)."""
    bids = [c.bid(task) for c in COURIERS]
    eligible = [b for b in bids if b["eligible"]]
    winner = min(eligible, key=lambda b: (b["price"], b["courier"])) if eligible else None
    return bids, winner


def bid_table(bids: List[Dict[str, Any]], winner: Optional[Dict[str, Any]]) -> str:
    lines = [f"  {'Courier':<12}{'Eligible':<10}{'Bid (Rs)':<12}Note", "  " + "-" * 62]
    for b in bids:
        price = f"{b['price']:.2f}" if b["price"] is not None else "-"
        tag = "  <-- WINNER" if winner and b["courier"] == winner["courier"] else ""
        lines.append(f"  {b['courier']:<12}{('yes' if b['eligible'] else 'no'):<10}{price:<12}{b['note']}{tag}")
    return "\n".join(lines)


# ==========================================================================
# State
# ==========================================================================
class OrderState(TypedDict, total=False):
    # inputs
    order_id: str
    item: str
    quantity: int
    weight_kg: float
    distance_km: float
    inventory_source: str      # "db" (correct) | "stale_cache" (simulated bug)
    guard: bool                # True = order agent re-verifies stock atomically (the fix)
    # inventory agent
    requested_quantity: int    # what the customer originally asked for
    available_stock: int
    inventory_ok: bool
    unit_price: float
    order_value: float
    # partial-fulfilment offer loop
    attempt: int               # how many offers have been made (max 1)
    offer_quantity: int
    offer_accepted: bool
    offer_by: str
    # shipping agent
    approval_threshold: float
    needs_approval: bool
    bids: List[Dict[str, Any]]
    winner: Optional[Dict[str, Any]]
    shipping_cost: float
    # approval
    approved: bool
    approver: str
    # order agent
    reserved: bool
    # outputs
    status: str
    decline_reason: str
    final_message: str
    trace: List[str]


def T(state: OrderState, *lines: str) -> List[str]:
    """Return a NEW trace list (nodes return updates; they never mutate state)."""
    return state.get("trace", []) + list(lines)


# ==========================================================================
# INVENTORY AGENT
# ==========================================================================
def inventory_agent(state: OrderState) -> dict:
    item, qty = state["item"], state["quantity"]
    source = state.get("inventory_source", "db")
    attempt = state.get("attempt", 0)

    with connect() as c:
        row = c.execute("SELECT stock, unit_price FROM inventory WHERE item=?", (item,)).fetchone()
    db_stock, price = row if row else (0, 0.0)

    claimed = STALE_INVENTORY_CACHE.get(item, 0) if source == "stale_cache" else db_stock
    ok = claimed >= qty
    value = round(price * qty, 2)

    note = " [re-check after accepted offer]" if attempt > 0 else ""
    update = {
        "requested_quantity": state.get("requested_quantity", qty),
        "available_stock": claimed, "inventory_ok": ok,
        "unit_price": price, "order_value": value,
        "trace": T(state, f"[inventory_agent] source={source} item='{item}' requested={qty} "
                          f"reports_available={claimed} -> {'SUFFICIENT' if ok else 'INSUFFICIENT'} "
                          f"(order value Rs {value}){note}"),
    }
    # Clear any reason left over from an earlier pass; set it only if this pass fails.
    update["decline_reason"] = "" if ok else "insufficient_stock"
    return update


def route_after_inventory(state: OrderState) -> str:
    if state["inventory_ok"]:
        return "shipping_agent"
    # Some stock exists and no offer has been made yet -> offer what we have.
    if state.get("available_stock", 0) > 0 and state.get("attempt", 0) == 0:
        return "offer_partial"
    return "decline_order"


# ==========================================================================
# OFFER AGENT  (replanning loop: offer what is in stock instead of declining)
# ==========================================================================
def offer_partial(state: OrderState) -> dict:
    # NOTE: on resume LangGraph re-runs this node from its first line, so there
    # must be no side effects before interrupt().
    asked = state["requested_quantity"]
    avail = state["available_stock"]
    price = state["unit_price"]
    offer_value = round(price * avail, 2)

    decision = interrupt({
        "kind": "partial_offer", "order_id": state["order_id"], "item": state["item"],
        "requested": asked, "available": avail, "offer_quantity": avail,
        "unit_price": price, "offer_value": offer_value,
    })
    accepted = bool(decision.get("accepted"))
    who = decision.get("by", "customer")

    clause = POLICY.search("stock short customer offered available quantity declines order cancelled", k=1)
    policy_tag = clause[0][1].split(":")[0] if clause else "policy"

    update: dict = {"attempt": state.get("attempt", 0) + 1, "offer_quantity": avail,
                    "offer_accepted": accepted, "offer_by": who}
    if accepted:
        update["quantity"] = avail            # the loop re-runs the order with this quantity
        update["trace"] = T(state, f"[offer_partial] stock short: asked {asked}, available {avail} "
                                   f"(policy {policy_tag}: offer once). {who} ACCEPTED -> "
                                   f"looping back to inventory_agent with quantity {avail}")
    else:
        update["decline_reason"] = "partial_offer_rejected"
        update["trace"] = T(state, f"[offer_partial] stock short: asked {asked}, available {avail} "
                                   f"(policy {policy_tag}: offer once). {who} REJECTED -> decline_order")
    return update


def route_after_offer(state: OrderState) -> str:
    return "inventory_agent" if state["offer_accepted"] else "decline_order"


# ==========================================================================
# SHIPPING AGENT  (RAG for policy + contract-net bidding)
# ==========================================================================
def shipping_agent(state: OrderState) -> dict:
    lines: List[str] = []

    # --- RAG: the approval threshold is READ FROM THE POLICY, not hard-coded
    hit = POLICY.search("high value order manual approval threshold", k=1)
    threshold = DEFAULT_APPROVAL_THRESHOLD
    if hit:
        score, clause = hit[0]
        m = re.search(r"Rs\s?([\d,]+)", clause)
        if m:
            threshold = float(m.group(1).replace(",", ""))
        lines.append(f"[shipping_agent] RAG retrieved (score {score}): \"{clause[:60]}...\" "
                     f"-> approval threshold = Rs {threshold:g}")
    rules = POLICY.search("courier eligibility limits cheapest bid wins", k=2)
    lines.append("[shipping_agent] RAG bidding rules retrieved: " + ", ".join(c.split(":")[0] for _, c in rules))

    # --- Contract-net: announce -> bids -> award
    total_kg = state["weight_kg"] * state["quantity"]
    task = {"total_kg": total_kg, "distance_km": state["distance_km"]}
    lines.append(f"[shipping_agent] call for bids: {total_kg:g}kg over {state['distance_km']:g}km "
                 f"to {len(COURIERS)} couriers")
    bids, winner = run_contract_net(task)

    update: dict = {"approval_threshold": threshold, "bids": bids, "winner": winner}
    if winner is None:
        lines.append("[shipping_agent] no eligible courier -> cannot ship")
        update["decline_reason"] = "no_eligible_courier"
    else:
        lines.append(f"[shipping_agent] contract awarded to {winner['courier']} at Rs {winner['price']}")
        update["shipping_cost"] = winner["price"]
        update["needs_approval"] = state["order_value"] > threshold
        lines.append(f"[shipping_agent] order value Rs {state['order_value']} "
                     f"{'>' if update['needs_approval'] else '<='} Rs {threshold:g} "
                     f"-> {'HUMAN APPROVAL REQUIRED' if update['needs_approval'] else 'auto-approved'}")
        with connect() as c:
            c.execute("INSERT OR REPLACE INTO courier_contracts VALUES (?,?,?,?)",
                      (state["order_id"], winner["courier"], winner["price"], "awarded"))
    update["trace"] = T(state, *lines)
    return update


def route_after_shipping(state: OrderState) -> str:
    if state.get("winner") is None:
        return "decline_order"
    return "human_approval" if state["needs_approval"] else "reserve_stock"


# ==========================================================================
# HUMAN APPROVAL  (interrupt -> state saved by the checkpointer -> resume)
# ==========================================================================
def human_approval(state: OrderState) -> dict:
    # NOTE: on resume LangGraph re-runs this node from its first line, so there
    # must be no side effects before interrupt().
    decision = interrupt({
        "kind": "approval",
        "order_id": state["order_id"], "item": state["item"], "quantity": state["quantity"],
        "order_value": state["order_value"], "threshold": state["approval_threshold"],
        "courier": state["winner"]["courier"], "shipping_cost": state["shipping_cost"],
    })
    approved = bool(decision.get("approved"))
    who = decision.get("approver", "unknown")
    update = {"approved": approved, "approver": who,
              "trace": T(state, f"[human_approval] decision by {who}: "
                                f"{'APPROVED' if approved else 'REJECTED'}")}
    if not approved:
        update["decline_reason"] = "rejected_by_approver"
    return update


def route_after_approval(state: OrderState) -> str:
    return "reserve_stock" if state["approved"] else "decline_order"


# ==========================================================================
# ORDER AGENT  (reserve stock -> confirm | decline)
# ==========================================================================
def reserve_stock(state: OrderState) -> dict:
    item, qty = state["item"], state["quantity"]
    guard = state.get("guard", True)
    with connect() as c:
        if guard:
            # THE FIX: check-and-decrement in ONE atomic statement against the real DB.
            cur = c.execute("UPDATE inventory SET stock = stock - ? WHERE item=? AND stock >= ?",
                            (qty, item, qty))
            ok = cur.rowcount == 1
            msg = ("[reserve_stock] GUARDED reserve against real DB -> "
                   + ("reserved" if ok else "FAILED (real stock < requested)"))
        else:
            # NAIVE: trusts the inventory agent's earlier answer, never re-checks.
            c.execute("UPDATE inventory SET stock = stock - ? WHERE item=?", (qty, item))
            ok = True
            msg = "[reserve_stock] NAIVE reserve (trusts upstream inventory answer, no re-check)"
    update = {"reserved": ok, "trace": T(state, msg)}
    if not ok:
        update["decline_reason"] = "reservation_failed"
    return update


def route_after_reserve(state: OrderState) -> str:
    return "confirm_order" if state["reserved"] else "decline_order"


INSERT_ORDER = ("INSERT OR REPLACE INTO orders (order_id, item, quantity, requested_qty, order_value, "
                "status, courier, shipping_cost, reason) VALUES (?,?,?,?,?,?,?,?,?)")


def confirm_order(state: OrderState) -> dict:
    trace = T(state)
    asked = state.get("requested_quantity", state["quantity"])
    if asked != state["quantity"]:
        template = (f"Order {state['order_id']} confirmed for {state['quantity']} of the {asked} "
                    f"x {state['item']} you asked for (partial order). "
                    f"Courier: {state['winner']['courier']}, shipping Rs {state['shipping_cost']}.")
    else:
        template = (f"Order {state['order_id']} confirmed: {state['quantity']} x {state['item']}. "
                    f"Courier: {state['winner']['courier']}, shipping Rs {state['shipping_cost']}.")
    msg = phrase(template, "confirm_order", trace)
    with connect() as c:
        c.execute(INSERT_ORDER,
                  (state["order_id"], state["item"], state["quantity"], asked, state["order_value"],
                   "fulfilled", state["winner"]["courier"], state["shipping_cost"], None))
        c.execute("UPDATE courier_contracts SET status='confirmed' WHERE order_id=?", (state["order_id"],))
    trace.append("[confirm_order] order row saved, courier contract confirmed, STATUS = FULFILLED")
    return {"status": "fulfilled", "final_message": msg, "trace": trace}


def decline_order(state: OrderState) -> dict:
    trace = T(state)
    reason = state.get("decline_reason") or "unknown"
    asked = state.get("requested_quantity", state["quantity"])
    templates = {
        "insufficient_stock": f"Sorry, order {state['order_id']} could not be placed: only "
                              f"{state.get('available_stock', 0)} unit(s) of {state['item']} in stock, "
                              f"you asked for {asked}.",
        "partial_offer_rejected": f"Order {state['order_id']} is cancelled: you asked for {asked} x "
                                  f"{state['item']}, only {state.get('offer_quantity', 0)} are available "
                                  f"and the partial offer was declined.",
        "no_eligible_courier": f"Sorry, order {state['order_id']} could not be placed: no courier can "
                               f"carry this parcel.",
        "rejected_by_approver": f"Sorry, order {state['order_id']} was not approved by our team.",
        "reservation_failed": f"Sorry, order {state['order_id']} could not be placed: the stock was "
                              f"no longer available when we tried to reserve it.",
    }
    msg = phrase(templates.get(reason, f"Order {state['order_id']} was declined."), "decline_order", trace)

    # Compensation: if a courier contract was already awarded, cancel it.
    if state.get("winner"):
        with connect() as c:
            c.execute("UPDATE courier_contracts SET status='cancelled' WHERE order_id=?", (state["order_id"],))
        trace.append(f"[decline_order] courier contract with {state['winner']['courier']} CANCELLED (compensation)")
    with connect() as c:
        c.execute(INSERT_ORDER,
                  (state["order_id"], state["item"], state["quantity"], asked, state.get("order_value", 0.0),
                   "declined", None, None, reason))
    trace.append(f"[decline_order] reason={reason}, STATUS = DECLINED")
    return {"status": "declined", "final_message": msg, "trace": trace}


# ==========================================================================
# Graph
# ==========================================================================
def build_graph(checkpointer):
    g = StateGraph(OrderState)
    g.add_node("inventory_agent", inventory_agent)
    g.add_node("offer_partial", offer_partial)
    g.add_node("shipping_agent", shipping_agent)
    g.add_node("human_approval", human_approval)
    g.add_node("reserve_stock", reserve_stock)
    g.add_node("confirm_order", confirm_order)
    g.add_node("decline_order", decline_order)

    g.set_entry_point("inventory_agent")
    g.add_conditional_edges("inventory_agent", route_after_inventory,
                            {"shipping_agent": "shipping_agent", "offer_partial": "offer_partial",
                             "decline_order": "decline_order"})
    # The loop: an accepted offer goes back to the inventory check with the new quantity.
    g.add_conditional_edges("offer_partial", route_after_offer,
                            {"inventory_agent": "inventory_agent", "decline_order": "decline_order"})
    g.add_conditional_edges("shipping_agent", route_after_shipping,
                            {"human_approval": "human_approval", "reserve_stock": "reserve_stock",
                             "decline_order": "decline_order"})
    g.add_conditional_edges("human_approval", route_after_approval,
                            {"reserve_stock": "reserve_stock", "decline_order": "decline_order"})
    g.add_conditional_edges("reserve_stock", route_after_reserve,
                            {"confirm_order": "confirm_order", "decline_order": "decline_order"})
    g.add_edge("confirm_order", END)
    g.add_edge("decline_order", END)
    return g.compile(checkpointer=checkpointer)


def open_app():
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    return build_graph(SqliteSaver(conn)), conn


# ==========================================================================
# Test harness: short terminal output + a readable HTML report
# ==========================================================================
import html as _html
import time
import webbrowser
from pathlib import Path

INTERACTIVE = "--interactive" in sys.argv   # you answer the approval / offer prompts
VERBOSE = "--verbose" in sys.argv           # also dump full traces in the terminal
NO_OPEN = "--no-open" in sys.argv           # do not open the browser at the end
JSON_REPORT = "--json-report" in sys.argv   # also write a machine-readable run summary
REPORT_FILE = "report.html"
JSON_REPORT_FILE = "report.json"

NODE_ORDER = ["inventory_agent", "offer_partial", "shipping_agent", "human_approval",
              "reserve_stock", "confirm_order", "decline_order"]
CASES: List[Dict[str, Any]] = []   # one record per order, used by the report
EXTRA: Dict[str, Any] = {}         # rag answers, damage report, etc.


def db_rows(sql: str, args=()):
    with connect() as c:
        return c.execute(sql, args).fetchall()


def visited_nodes(trace: List[str]) -> set:
    out = set()
    for ln in trace:
        m = re.match(r"\[(\w+)\]", ln)
        if m:
            out.add(m.group(1))
    return out


def rag_demo() -> None:
    EXTRA["rag"] = []
    for q in ["How long does delivery take across states?",
              "What happens if stock runs out at confirmation?",
              "Who wins when two couriers bid the same price?",
              "What if only some of the ordered units are in stock?"]:
        score, clause = POLICY.search(q, k=1)[0]
        EXTRA["rag"].append((q, score, clause))
    print("RAG: answered 4 policy questions from retrieved clauses (see report)")


def run_order(label: str, order: dict, auto_decision: Optional[dict] = None,
              auto_offer: Optional[dict] = None):
    no = len(CASES) + 1
    print(f"\n[{no}] {label}")
    app, conn = open_app()
    cfg = {"configurable": {"thread_id": order["order_id"]}}   # one thread per order
    app.invoke({**order, "trace": []}, cfg)

    pauses: List[Dict[str, Any]] = []
    snap = app.get_state(cfg)
    while snap.next:            # an order can pause more than once (offer, then approval)
        req = snap.tasks[0].interrupts[0].value
        kind = req.get("kind", "approval")
        if kind == "partial_offer":
            print(f"    PAUSED at '{snap.next[0]}': asked {req['requested']}, only {req['available']} in stock "
                  f"-> offering {req['offer_quantity']} (Rs {req['offer_value']:,.0f})")
        else:
            print(f"    PAUSED at '{snap.next[0]}': Rs {req['order_value']:,.0f} is above the "
                  f"Rs {req['threshold']:,.0f} threshold, waiting for a human")
        conn.close()
        del app
        print("    crash simulated -> new graph + new SQLite connection, same thread_id")
        app, conn = open_app()
        snap = app.get_state(cfg)
        recovered_next = list(snap.next)
        print(f"    recovered from checkpoint, next node = {recovered_next[0]}")

        if kind == "partial_offer":
            if INTERACTIVE:
                ans = input(f"    Accept {req['offer_quantity']} of {req['requested']}? [y/n]: ").strip().lower() == "y"
                decision = {"accepted": ans, "by": "you"}
            else:
                decision = auto_offer or {"accepted": True, "by": "customer"}
            print(f"    customer decision: {'ACCEPTED' if decision['accepted'] else 'REJECTED'} the offer")
        else:
            if INTERACTIVE:
                ans = input("    Approve this order? [y/n]: ").strip().lower() == "y"
                decision = {"approved": ans, "approver": "you"}
            else:
                decision = auto_decision or {"approved": True, "approver": "manager"}
            print(f"    human decision: {'APPROVED' if decision['approved'] else 'REJECTED'} by {decision['approver']}")

        app.invoke(Command(resume=decision), cfg)
        pauses.append({"kind": kind, "req": req, "recovered_next": recovered_next, "decision": decision})
        snap = app.get_state(cfg)

    r = app.get_state(cfg).values
    conn.close()

    rec = {
        "no": no, "label": label, "order": order, "pauses": pauses,
        "status": r["status"], "reason": r.get("decline_reason") or None,
        "requested_quantity": r.get("requested_quantity", order["quantity"]),
        "quantity": r.get("quantity", order["quantity"]),
        "order_value": r.get("order_value", 0.0), "bids": r.get("bids"),
        "winner": r.get("winner"), "shipping_cost": r.get("shipping_cost"),
        "threshold": r.get("approval_threshold"),
        "message": r["final_message"], "trace": r["trace"],
        "visited": visited_nodes(r["trace"]),
    }
    CASES.append(rec)

    qty_txt = f"x{rec['quantity']}"
    if rec["requested_quantity"] != rec["quantity"]:
        qty_txt += f" (asked {rec['requested_quantity']})"
    head = f"    {order['order_id']}  {order['item']} {qty_txt}  Rs {rec['order_value']:,.0f}"
    if rec["status"] == "fulfilled":
        print(f"{head}  ->  FULFILLED  (courier {rec['winner']['courier']}, shipping Rs {rec['shipping_cost']:g})")
    else:
        print(f"{head}  ->  DECLINED   (reason: {rec['reason']})")

    if VERBOSE:
        if r.get("bids"):
            print(bid_table(r["bids"], r["winner"]))
        for ln in r["trace"]:
            print("      ", ln)
    return r, bool(pauses)


def snapshot_item(order_id: str, item: str) -> dict:
    return {
        "stock": db_rows("SELECT stock FROM inventory WHERE item=?", (item,))[0][0],
        "order": db_rows("SELECT status, courier, shipping_cost, reason FROM orders WHERE order_id=?", (order_id,))[0],
        "contract": db_rows("SELECT courier, price, status FROM courier_contracts WHERE order_id=?", (order_id,))[0],
    }


def _detail(c: Dict[str, Any]) -> str:
    if c["status"] != "fulfilled":
        return c["reason"]
    txt = "%s, Rs %g" % (c["winner"]["courier"], c["shipping_cost"])
    if c["requested_quantity"] != c["quantity"]:
        txt += " (partial %d/%d)" % (c["quantity"], c["requested_quantity"])
    return txt


def print_summary() -> None:
    print("\n" + "=" * 74 + "\nSUMMARY\n" + "=" * 74)
    print(f"{'Order':<9}{'Case':<46}{'Status':<11}Detail")
    print("-" * 74)
    for c in CASES:
        print(f"{c['order']['order_id']:<9}{c['label'][:44]:<46}{c['status'].upper():<11}{_detail(c)}")


# ==========================================================================
# HTML report
# ==========================================================================
CSS = """
:root{
  --bg:#f4f6f8;--surface:#fff;--surface-soft:#f8fafb;--text:#172033;--muted:#697386;
  --line:#dde3ea;--ok:#16794a;--ok-bg:#eaf7ef;--bad:#b23a48;--bad-bg:#fcecef;
  --warn:#946200;--warn-bg:#fff6dc;--accent:#315ea8;--accent-bg:#edf3fd
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 Inter,system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:0 auto;padding:32px 24px 72px}
.hero{background:linear-gradient(135deg,#172033,#253a5c);color:#fff;border-radius:16px;padding:28px 30px;margin-bottom:22px}
.hero h1{font-size:30px;line-height:1.2;margin:0 0 8px;font-weight:700;letter-spacing:-.02em}
.hero .sub{color:#ccd5e5;margin:0;max-width:760px}
.hero-row{display:flex;align-items:flex-start;justify-content:space-between;gap:16px}
.actions{display:flex;gap:8px;flex:none}
.action{border:1px solid rgba(255,255,255,.22);background:rgba(255,255,255,.08);color:#fff;border-radius:8px;padding:7px 11px;font:600 12px inherit;cursor:pointer}
.action:hover{background:rgba(255,255,255,.16)}
.toolbar{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:6px 0 10px}
.filters{display:flex;gap:6px;flex-wrap:wrap}
.filter{border:1px solid var(--line);background:var(--surface);color:var(--muted);border-radius:999px;padding:5px 10px;font:650 12px inherit;cursor:pointer}
.filter.active{background:var(--accent-bg);color:var(--accent);border-color:#cbdafa}
.table-wrap{overflow-x:auto}
.summary-hidden{display:none}
.sub,.muted{color:var(--muted)}
h2{font-size:21px;margin:38px 0 12px;font-weight:700;letter-spacing:-.01em}
h3{font-size:16px;margin:0;font-weight:700}
.stats{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin:18px 0 30px}
.stat{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px}
.stat b{display:block;font-size:27px;line-height:1.15;font-weight:750;color:var(--accent)}
.stat span{display:block;color:var(--muted);font-size:12px;margin-top:5px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:20px;margin:14px 0}
.cardhead{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:14px}
.cardhead .no{background:var(--accent-bg);color:var(--accent);border-radius:7px;padding:3px 9px;font-weight:700;font-size:12px}
.badge{border-radius:999px;padding:4px 10px;font-size:12px;font-weight:700;margin-left:auto}
.badge.ok{background:var(--ok-bg);color:var(--ok)}
.badge.bad{background:var(--bad-bg);color:var(--bad)}
.meta{display:flex;flex-wrap:wrap;gap:8px 22px;font-size:13px;margin:6px 0 14px;padding:10px 12px;background:var(--surface-soft);border-radius:8px}
.meta span{color:var(--muted)}
.meta b{font-weight:650;color:var(--text)}
.path{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 16px}
.chip{border:1px solid var(--line);border-radius:6px;padding:2px 8px;font-size:11.5px;font-family:ui-monospace,Consolas,monospace}
.chip.on{background:var(--accent-bg);color:var(--accent);border-color:#cbdafa}
.chip.off{color:var(--muted);opacity:.48;text-decoration:line-through}
table.t{width:100%;border-collapse:separate;border-spacing:0;font-size:13.5px;margin:8px 0 14px;border:1px solid var(--line);border-radius:9px;overflow:hidden}
.t th,.t td{text-align:left;padding:9px 11px;border-bottom:1px solid var(--line)}
.t th{background:var(--surface-soft);color:var(--muted);font-weight:650;font-size:12px}
.t tr:last-child td{border-bottom:0}
.t .num{text-align:right;font-variant-numeric:tabular-nums}
.t tr.win td{background:var(--ok-bg);color:var(--ok);font-weight:650}
.t tr.inel td{color:var(--muted);text-decoration:line-through}
.steps{margin:8px 0 12px;padding-left:20px}
.steps li{margin:5px 0}
.callout{background:var(--warn-bg);color:var(--warn);border:1px solid #ecd995;border-radius:9px;padding:10px 12px;margin:10px 0;font-size:13.5px}
.msg{border-left:3px solid var(--accent);background:var(--surface-soft);padding:9px 13px;margin:12px 0;border-radius:0 8px 8px 0}
details{margin-top:10px}
summary{cursor:pointer;color:var(--accent);font-size:13px;font-weight:650}
pre{background:#111827;border:0;border-radius:9px;color:#e5edf7;padding:14px;overflow-x:auto;font:12px/1.55 ui-monospace,Consolas,monospace;white-space:pre-wrap}
code{font-family:ui-monospace,Consolas,monospace;font-size:.9em;background:var(--accent-bg);color:var(--accent);padding:2px 5px;border-radius:4px}
.cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.cols .card{margin:0}
.metric-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:12px 0 18px}
.metric{border:1px solid var(--line);border-radius:10px;background:var(--surface);padding:13px 14px}
.metric b{display:block;font-size:19px;color:var(--text)}
.metric span{color:var(--muted);font-size:12px}
.bad-text{color:var(--bad);font-weight:750}
.ok-text{color:var(--ok);font-weight:750}
.qa{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:4px 18px 18px}
.qa dt{font-weight:700;margin-top:14px}
.qa dd{margin:5px 0 0;color:var(--muted)}
@media(max-width:800px){main{padding:18px 12px 50px}.hero{padding:22px 20px;border-radius:12px}.hero h1{font-size:24px}.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.cols{grid-template-columns:1fr}.stat:last-child{grid-column:1/-1}.card{padding:16px}table.t{display:block;overflow-x:auto}}
@media(max-width:800px){.hero-row{display:block}.actions{margin-top:14px}.metric-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media print{body{background:#fff}.hero{background:#172033!important;color:#fff}.actions,.filters,details>summary{display:none}.card,table.t,.stat,.metric{break-inside:avoid}details{display:block}details>pre{display:block}}
"""


def esc(x: Any) -> str:
    return _html.escape(str(x))


def _bid_table_html(bids, winner) -> str:
    rows = []
    for b in bids:
        is_win = bool(winner) and b["courier"] == winner["courier"]
        cls = "win" if is_win else ("" if b["eligible"] else "inel")
        price = ("Rs " + format(b["price"], ",.2f")) if b["price"] is not None else "&ndash;"
        rows.append('<tr class="%s"><td>%s</td><td>%s</td><td class="num">%s</td><td>%s</td><td>%s</td></tr>'
                    % (cls, esc(b["courier"]), "Yes" if b["eligible"] else "No", price,
                       esc(b["note"]), "Winner" if is_win else ""))
    return ('<table class="t"><thead><tr><th>Courier</th><th>Eligible</th><th class="num">Bid</th>'
            '<th>Why</th><th></th></tr></thead><tbody>%s</tbody></table>' % "".join(rows))


def _rows_table(headers: List[str], rows: List[tuple]) -> str:
    head = "".join("<th>%s</th>" % esc(h) for h in headers)
    body = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % esc("" if v is None else v) for v in r) for r in rows)
    return '<table class="t"><thead><tr>%s</tr></thead><tbody>%s</tbody></table>' % (head, body)


def _pause_block(c: Dict[str, Any], p: Dict[str, Any]) -> str:
    o, req, d = c["order"], p["req"], p["decision"]
    if p["kind"] == "partial_offer":
        accepted = d["accepted"]
        nxt = ("the graph looped back to <code>inventory_agent</code> with quantity %d and continued normally"
               % req["offer_quantity"]) if accepted else "the order went to <code>decline_order</code>"
        return ('<b>Partial-fulfilment offer</b><ol class="steps">'
                "<li>Asked for {} but only {} in stock, so <code>offer_partial</code> offered {} (Rs {:,.0f}).</li>"
                "<li>Paused and saved to the checkpoint; crash simulated, then recovered at <code>{}</code>.</li>"
                "<li>Customer <b>{}</b> the offer; {}.</li></ol>").format(
                    req["requested"], req["available"], req["offer_quantity"], req["offer_value"],
                    esc(p["recovered_next"][0]), "ACCEPTED" if accepted else "REJECTED", nxt)
    return ('<b>Human approval and resume</b><ol class="steps">'
            "<li>Paused at <code>human_approval</code>: order value Rs {:,.0f} is above the Rs {:,.0f} "
            "threshold (courier {}, shipping Rs {:g}).</li>"
            "<li>Crash simulated: the graph object and the SQLite connection were thrown away.</li>"
            "<li>Recovered from the checkpoint (thread <code>{}</code>), next node = <code>{}</code>.</li>"
            "<li>Decision by <b>{}</b>: <b>{}</b>.</li></ol>").format(
                req["order_value"], req["threshold"], esc(req["courier"]), req["shipping_cost"],
                esc(o["order_id"]), esc(p["recovered_next"][0]), esc(d["approver"]),
                "APPROVED" if d["approved"] else "REJECTED")


def _case_card(c: Dict[str, Any]) -> str:
    o = c["order"]
    ok = c["status"] == "fulfilled"
    badge = '<span class="badge %s">%s</span>' % ("ok" if ok else "bad", "Fulfilled" if ok else "Declined")
    meta = [("Item", "%s x %s" % (o["item"], c["quantity"]))]
    if c["requested_quantity"] != c["quantity"]:
        meta.append(("Asked for", c["requested_quantity"]))
    meta += [("Weight", "%g kg each" % o["weight_kg"]),
             ("Distance", "%g km" % o["distance_km"]),
             ("Order value", "Rs {:,.0f}".format(c["order_value"]))]
    if o.get("inventory_source") == "stale_cache":
        meta.append(("Inventory source", "stale cache (simulated bug)"))
        meta.append(("Guard", "ON (fix)" if o.get("guard", True) else "OFF"))
    meta_html = "".join("<div><span>%s</span> <b>%s</b></div>" % (esc(k), esc(v)) for k, v in meta)
    chips = "".join('<span class="chip %s">%s</span>' % ("on" if n in c["visited"] else "off", n)
                    for n in NODE_ORDER)

    parts = ['<div class="card" data-status="%s" data-paused="%d">' % ("fulfilled" if ok else "declined",
                                                                       1 if c["pauses"] else 0),
             '<div class="cardhead"><span class="no">#%d</span><h3>%s</h3>%s</div>'
             % (c["no"], esc(c["label"]), badge),
             '<div class="meta"><div><span>Order</span> <b>%s</b></div>%s</div>' % (esc(o["order_id"]), meta_html),
             '<div class="path">%s</div>' % chips]

    if c["bids"]:
        parts.append("<b>Contract-net bids</b>" + _bid_table_html(c["bids"], c["winner"]))
    for p in c["pauses"]:
        parts.append(_pause_block(c, p))

    if not ok and c["winner"]:
        parts.append('<div class="callout">Courier contract with %s was awarded earlier, so declining '
                     'cancelled it (compensation).</div>' % esc(c["winner"]["courier"]))
    parts.append('<div class="msg">%s</div>' % esc(c["message"]))
    parts.append('<details><summary>Full execution trace (%d steps)</summary><pre>%s</pre></details>'
                 % (len(c["trace"]), esc("\n".join(c["trace"]))))
    parts.append("</div>")
    return "".join(parts)


def _damage_card(title: str, tone: str, snap: dict, trace: List[str], note: str) -> str:
    key_lines = [ln for ln in trace if ln.startswith("[reserve_stock]") or ln.startswith("[inventory_agent]")]
    stock_cls = "bad-text" if snap["stock"] < 0 else "ok-text"
    o, k = snap["order"], snap["contract"]
    return (
        '<div class="card"><div class="cardhead"><h3>%s</h3></div>'
        '<table class="t"><tbody>'
        '<tr><td>Real stock afterwards</td><td class="%s">%s</td></tr>'
        "<tr><td>Order status</td><td>%s</td></tr>"
        "<tr><td>Courier contract</td><td>%s (Rs %g) &ndash; %s</td></tr>"
        "</tbody></table>"
        "<pre>%s</pre><p class=\"muted\">%s</p></div>"
    ) % (esc(title), stock_cls, snap["stock"], esc(o[0] + (" (" + o[3] + ")" if o[3] else "")),
         esc(k[0]), k[1], esc(k[2]), esc("\n".join(key_lines)), esc(note))


def build_json_report() -> dict:
    fulfilled = sum(1 for c in CASES if c["status"] == "fulfilled")
    declined = len(CASES) - fulfilled
    total_value = sum(c["order_value"] for c in CASES)
    shipping_spend = sum(c["shipping_cost"] or 0 for c in CASES if c["status"] == "fulfilled")
    offers = [p for c in CASES for p in c["pauses"] if p["kind"] == "partial_offer"]
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": {
            "processed": len(CASES),
            "fulfilled": fulfilled,
            "declined": declined,
            "paused_and_resumed": sum(1 for c in CASES if c["pauses"]),
            "fulfillment_rate_percent": round(fulfilled / len(CASES) * 100) if CASES else 0,
            "total_order_value": total_value,
            "shipping_spend": shipping_spend,
            "guarded_reservations_blocked": sum(1 for c in CASES if c["reason"] == "reservation_failed"),
            "partial_offers_made": len(offers),
            "partial_offers_accepted": sum(1 for p in offers if p["decision"]["accepted"]),
        },
        "orders": [{
            "order_id": c["order"]["order_id"],
            "label": c["label"],
            "status": c["status"],
            "reason": c["reason"],
            "order_value": c["order_value"],
            "shipping_cost": c["shipping_cost"],
            "courier": c["winner"]["courier"] if c["winner"] else None,
            "requested_quantity": c["requested_quantity"],
            "fulfilled_quantity": c["quantity"] if c["status"] == "fulfilled" else 0,
            "partial": c["status"] == "fulfilled" and c["requested_quantity"] != c["quantity"],
            "pauses": [p["kind"] for p in c["pauses"]],
            "paused_and_resumed": bool(c["pauses"]),
            "visited_nodes": sorted(c["visited"]),
        } for c in CASES],
    }


def build_report() -> str:
    fulfilled = sum(1 for c in CASES if c["status"] == "fulfilled")
    declined = len(CASES) - fulfilled
    resumed = sum(1 for c in CASES if c["pauses"])
    dmg, fixed = EXTRA["damage"], EXTRA["fixed"]
    stats = [(len(CASES), "orders processed"), (fulfilled, "fulfilled"), (declined, "declined"),
             (resumed, "paused and resumed"), (dmg["stock"], "stock after the unfixed bug")]
    stats_html = "".join('<div class="stat"><b>%s</b><span>%s</span></div>' % (esc(n), esc(t)) for n, t in stats)
    summ = build_json_report()["summary"]
    metric_html = (
        '<div class="metric-grid">'
        '<div class="metric"><b>Rs %s</b><span>Total order value</span></div>'
        '<div class="metric"><b>Rs %s</b><span>Fulfilled shipping spend</span></div>'
        '<div class="metric"><b>%d%%</b><span>Fulfillment rate</span></div>'
        '<div class="metric"><b>%d / %d</b><span>Partial offers accepted</span></div>'
        '<div class="metric"><b>%d</b><span>Guarded reservations blocked</span></div>'
        '</div>' % ("{:,.0f}".format(summ["total_order_value"]), "{:,.0f}".format(summ["shipping_spend"]),
                    summ["fulfillment_rate_percent"], summ["partial_offers_accepted"],
                    summ["partial_offers_made"], summ["guarded_reservations_blocked"])
    )

    summary_rows = [(c["order"]["order_id"], c["label"], "Rs {:,.0f}".format(c["order_value"]), c["status"],
                     _detail(c)) for c in CASES]

    by_id = {c["order"]["order_id"]: c for c in CASES}
    e1, e2 = by_id["ORD-005"], by_id["ORD-006"]
    thr = int(e1["threshold"])  # read from policy clause P2 by the shipping agent
    payload = json.dumps(build_json_report()).replace("</", "<\\/")

    body = [
        '<header class="hero"><div class="hero-row"><div><h1>Order fulfillment agent &ndash; run report</h1>',
        '<p class="sub">LangGraph &middot; SQLite store + checkpointer &middot; policy RAG &middot; '
        "contract-net couriers &middot; human approval &middot; partial-offer loop &middot; generated %s</p></div>"
        % esc(time.strftime("%d %b %Y, %H:%M")),
        '<div class="actions"><button class="action" onclick="window.print()">Print / PDF</button>'
        '<button class="action" onclick="downloadJson()">Download JSON</button></div></div></header>',
        '<div class="stats">%s</div>' % stats_html,
        metric_html,

        "<h2>All orders at a glance</h2>",
        '<div class="toolbar"><div class="filters">'
        '<button class="filter active" data-filter="all">All</button>'
        '<button class="filter" data-filter="fulfilled">Fulfilled</button>'
        '<button class="filter" data-filter="declined">Declined</button>'
        '<button class="filter" data-filter="paused">Paused / resumed</button></div></div>',
        '<div class="table-wrap">',
        _rows_table(["Order", "Case", "Value", "Status", "Courier / reason"], summary_rows),
        "</div>",

        "<h2>Order-by-order results</h2>",
        '<p class="muted">Highlighted chips show which graph nodes ran. Struck-through chips were never reached.</p>',
        "".join(_case_card(c) for c in CASES if c["order"]["order_id"] not in ("ORD-005", "ORD-006")),

        "<h2>Error propagation: a wrong inventory answer</h2>",
        '<p>The inventory agent reads a stale cache that says 40 gizmos are in stock. The real stock is 0. '
        "The same wrong answer is sent through the graph twice.</p>",
        '<div class="cols">%s%s</div>' % (
            _damage_card("Without the fix", "bad", dmg, e1["trace"],
                         "Every downstream agent trusted the first answer: a courier was contracted, "
                         "stock went negative and the order was confirmed."),
            _damage_card("With the fix", "ok", fixed, e2["trace"],
                         "The order agent re-checks stock with one atomic UPDATE ... WHERE stock >= qty. "
                         "It fails, the order is declined and the courier contract is cancelled.")),
        '<details><summary>Full traces for both runs</summary><pre>%s\n\n%s</pre></details>'
        % (esc("WITHOUT FIX\n" + "\n".join(e1["trace"])), esc("WITH FIX\n" + "\n".join(e2["trace"]))),

        "<h2>RAG over the shipping policy</h2>",
        _rows_table(["Question", "Score", "Retrieved clause"], EXTRA["rag"]),
        '<p class="muted">The shipping agent also uses retrieval to read the Rs 5000 approval threshold '
        "from clause P2 instead of hard-coding it.</p>",

        "<h2>What is stored in SQLite</h2>",
        "<b>inventory</b>" + _rows_table(["item", "stock"], db_rows("SELECT item, stock FROM inventory ORDER BY item")),
        "<b>orders</b>" + _rows_table(["order", "item", "qty", "asked", "value", "status", "courier", "shipping", "reason"],
                                       db_rows("SELECT order_id, item, quantity, requested_qty, order_value, status, "
                                               "courier, shipping_cost, reason FROM orders ORDER BY order_id")),
        "<b>courier contracts</b>" + _rows_table(["order", "courier", "price", "status"],
                                                  db_rows("SELECT * FROM courier_contracts ORDER BY order_id")),
        '<p class="muted">ORD-005 stays as fulfilled on purpose: it is the record of the damage the bug caused.</p>',

        "<h2>Likely jury questions</h2>",
        '<dl class="qa">'
        "<dt>How does the high-value rule work?</dt>"
        "<dd>The shipping agent retrieves policy clause P2, reads the threshold (Rs %d) and compares it with "
        "unit price &times; quantity. Above it, the graph routes to <code>human_approval</code>, calls "
        "<code>interrupt()</code> and the checkpointer saves the state. After a decision the graph resumes: "
        "approved goes to <code>reserve_stock</code>, rejected goes to <code>decline_order</code>, which cancels "
        "the courier contract.</dd>"
        "<dt>Where did a wrong inventory answer cause damage downstream?</dt>"
        "<dd>In ORD-005 the stale cache said 40 gizmos. Shipping contracted a courier, the order agent decremented "
        "stock without checking (real stock became %d) and the order was confirmed. The fix is the atomic guarded "
        "reserve in <code>reserve_stock</code> plus cancelling the contract on failure (ORD-006).</dd>"
        "<dt>What happens when the customer orders more than is in stock?</dt>"
        "<dd>If some stock exists, <code>offer_partial</code> offers the available quantity once and pauses for the "
        "customer. Accepted: the graph loops back to <code>inventory_agent</code> with the new quantity and the "
        "order runs normally. Rejected: it goes to <code>decline_order</code>. An <code>attempt</code> counter "
        "allows only one offer, so the loop cannot repeat forever. With zero stock there is nothing to offer and "
        "the order is declined directly.</dd></dl>"
        % (thr, dmg["stock"]),
        """
        <script>
        const reportData = %s;
        function downloadJson() {
          const blob = new Blob([JSON.stringify(reportData, null, 2)], {type:"application/json"});
          const link = document.createElement("a");
          link.href = URL.createObjectURL(blob);
          link.download = "report.json";
          link.click();
          URL.revokeObjectURL(link.href);
        }
        const pausedIds = reportData.orders.filter(o => o.paused_and_resumed).map(o => o.order_id);
        document.querySelectorAll(".filter").forEach(button => {
          button.addEventListener("click", () => {
            document.querySelectorAll(".filter").forEach(item => item.classList.remove("active"));
            button.classList.add("active");
            const filter = button.dataset.filter;
            document.querySelectorAll(".table-wrap tbody tr").forEach(row => {
              const id = row.cells[0].textContent.trim();
              const status = row.cells[3] ? row.cells[3].textContent.trim().toLowerCase() : "";
              const show = filter === "all" || (filter === "paused" ? pausedIds.includes(id) : status === filter);
              row.classList.toggle("summary-hidden", !show);
            });
            document.querySelectorAll(".card[data-status]").forEach(card => {
              const visible = filter === "all" || (filter === "paused" ? card.dataset.paused === "1"
                                                                        : card.dataset.status === filter);
              card.classList.toggle("summary-hidden", !visible);
            });
          });
        });
        </script>
        """ % payload
    ]
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            "<title>Order fulfillment - run report</title><style>%s</style></head>"
            "<body><main>%s</main></body></html>" % (CSS, "".join(body)))


def write_report() -> Path:
    path = Path(REPORT_FILE).resolve()
    path.write_text(build_report(), encoding="utf-8")
    return path


def write_json_report() -> Path:
    path = Path(JSON_REPORT_FILE).resolve()
    path.write_text(json.dumps(build_json_report(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    for f in (BUSINESS_DB, CHECKPOINT_DB):
        if os.path.exists(f):
            os.remove(f)
    init_db()
    print("Running 8 orders through the graph (add --verbose for full traces)")
    rag_demo()

    a, _ = run_order("Normal order, low value (auto-approved)",
                     {"order_id": "ORD-001", "item": "widget", "quantity": 3,
                      "weight_kg": 1.2, "distance_km": 150})
    b, _ = run_order("Nothing in stock (no offer possible, decline)",
                     {"order_id": "ORD-002", "item": "gizmo", "quantity": 3,
                      "weight_kg": 0.8, "distance_km": 300})
    c, c_paused = run_order("High-value order: pause, crash, resume, APPROVED",
                            {"order_id": "ORD-003", "item": "gadget", "quantity": 5,
                             "weight_kg": 0.8, "distance_km": 300},
                            auto_decision={"approved": True, "approver": "manager"})
    d, d_paused = run_order("High-value order: pause, resume, REJECTED",
                            {"order_id": "ORD-004", "item": "widget", "quantity": 12,
                             "weight_kg": 1.2, "distance_km": 200},
                            auto_decision={"approved": False, "approver": "manager"})

    print("\n--- Error propagation: inventory agent reads a STALE cache (40 gizmos, real stock 0) ---")
    e1, _ = run_order("Wrong inventory answer, WITHOUT the fix",
                      {"order_id": "ORD-005", "item": "gizmo", "quantity": 2, "weight_kg": 2.0,
                       "distance_km": 100, "inventory_source": "stale_cache", "guard": False})
    EXTRA["damage"] = snapshot_item("ORD-005", "gizmo")
    print(f"    DAMAGE: gizmo stock = {EXTRA['damage']['stock']}, order {EXTRA['damage']['order'][0]}, "
          f"courier contract {EXTRA['damage']['contract'][2]}")

    with connect() as conn:  # undo the damage so the fixed run starts from the same true state
        conn.execute("UPDATE inventory SET stock=0 WHERE item='gizmo'")
    e2, _ = run_order("Wrong inventory answer, WITH the fix",
                      {"order_id": "ORD-006", "item": "gizmo", "quantity": 2, "weight_kg": 2.0,
                       "distance_km": 100, "inventory_source": "stale_cache", "guard": True})
    EXTRA["fixed"] = snapshot_item("ORD-006", "gizmo")
    print(f"    AFTER FIX: gizmo stock = {EXTRA['fixed']['stock']}, order {EXTRA['fixed']['order'][0]}, "
          f"courier contract {EXTRA['fixed']['contract'][2]}")

    print("\n--- Partial-fulfilment offer: ordered more than is in stock ---")
    p1, p1_paused = run_order("Asked 10, only 5 in stock: offer ACCEPTED",
                              {"order_id": "ORD-007", "item": "sprocket", "quantity": 10,
                               "weight_kg": 0.5, "distance_km": 200},
                              auto_offer={"accepted": True, "by": "customer"})
    p2, p2_paused = run_order("Asked 10, only 6 in stock: offer REJECTED",
                              {"order_id": "ORD-008", "item": "bracket", "quantity": 10,
                               "weight_kg": 0.5, "distance_km": 200},
                              auto_offer={"accepted": False, "by": "customer"})

    print_summary()

    eligible_a = [x["price"] for x in a["bids"] if x["eligible"]]
    assert a["status"] == "fulfilled" and a["shipping_cost"] == min(eligible_a)
    assert not a["needs_approval"]
    assert b["status"] == "declined" and "bids" not in b          # shipping never ran
    assert b["decline_reason"] == "insufficient_stock" and "offer_quantity" not in b   # nothing to offer
    assert c_paused and c["status"] == "fulfilled" and c["approver"] == "manager"
    assert d_paused and d["status"] == "declined" and d["decline_reason"] == "rejected_by_approver"
    assert any(not x["eligible"] for x in d["bids"])               # an ineligible courier declined
    assert db_rows("SELECT status FROM courier_contracts WHERE order_id='ORD-004'")[0][0] == "cancelled"
    assert e1["status"] == "fulfilled" and EXTRA["damage"]["stock"] < 0   # the wrong answer got through
    assert e2["status"] == "declined" and e2["decline_reason"] == "reservation_failed"
    assert EXTRA["fixed"]["stock"] == 0
    assert db_rows("SELECT status FROM courier_contracts WHERE order_id='ORD-006'")[0][0] == "cancelled"
    # partial offer, accepted: loop ran, normal flow completed with the smaller quantity
    assert p1_paused and p1["status"] == "fulfilled" and p1["quantity"] == 5 and p1["requested_quantity"] == 10
    assert p1["attempt"] == 1 and "bids" in p1
    assert db_rows("SELECT quantity, requested_qty, status FROM orders WHERE order_id='ORD-007'")[0] == (5, 10, "fulfilled")
    assert db_rows("SELECT stock FROM inventory WHERE item='sprocket'")[0][0] == 0
    # partial offer, rejected: declined, shipping never ran, stock untouched
    assert p2_paused and p2["status"] == "declined" and p2["decline_reason"] == "partial_offer_rejected"
    assert "bids" not in p2
    assert db_rows("SELECT COUNT(*) FROM courier_contracts WHERE order_id='ORD-008'")[0][0] == 0
    assert db_rows("SELECT stock FROM inventory WHERE item='bracket'")[0][0] == 6
    print("\nAll assertions passed.")

    report = write_report()
    print(f"\nReport written: {report}")
    if JSON_REPORT:
        json_report = write_json_report()
        print(f"JSON report written: {json_report}")
    if not NO_OPEN:
        webbrowser.open(report.as_uri())