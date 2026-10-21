"""
Order Fulfillment - extended multi-agent version

UNIT 3  SQLite inventory + order store, SQLite checkpointer (resume an
        interrupted order), RAG over a shipping policy.
UNIT 4  Inventory agent, Shipping agent (contract-net courier bidding),
        Order agent, human approval for high-value orders, and an
        error-propagation test (wrong inventory answer) with a fix.

Run:   python order_fulfillment_extended.py   (short terminal output + opens report.html)
       --interactive (you answer the approval prompt)  --verbose (full traces)  --no-open
Env:   USE_OLLAMA=0 to skip the LLM and always use template messages.
"""
from __future__ import annotations

import math
import os
import re
import sqlite3
import sys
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
                order_id TEXT PRIMARY KEY, item TEXT, quantity INTEGER, order_value REAL,
                status TEXT, courier TEXT, shipping_cost REAL, reason TEXT);
            CREATE TABLE IF NOT EXISTS courier_contracts (
                order_id TEXT PRIMARY KEY, courier TEXT, price REAL, status TEXT);
            """
        )
        c.executemany(
            "INSERT OR REPLACE INTO inventory VALUES (?,?,?)",
            [("widget", 50, 500.0), ("gadget", 5, 1200.0), ("gizmo", 0, 800.0)],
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
    available_stock: int
    inventory_ok: bool
    unit_price: float
    order_value: float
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

    with connect() as c:
        row = c.execute("SELECT stock, unit_price FROM inventory WHERE item=?", (item,)).fetchone()
    db_stock, price = row if row else (0, 0.0)

    claimed = STALE_INVENTORY_CACHE.get(item, 0) if source == "stale_cache" else db_stock
    ok = claimed >= qty
    value = round(price * qty, 2)

    update = {
        "available_stock": claimed, "inventory_ok": ok,
        "unit_price": price, "order_value": value,
        "trace": T(state, f"[inventory_agent] source={source} item='{item}' requested={qty} "
                          f"reports_available={claimed} -> {'SUFFICIENT' if ok else 'INSUFFICIENT'} "
                          f"(order value Rs {value})"),
    }
    if not ok:
        update["decline_reason"] = "insufficient_stock"
    return update


def route_after_inventory(state: OrderState) -> str:
    return "shipping_agent" if state["inventory_ok"] else "decline_order"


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


def confirm_order(state: OrderState) -> dict:
    trace = T(state)
    template = (f"Order {state['order_id']} confirmed: {state['quantity']} x {state['item']}. "
                f"Courier: {state['winner']['courier']}, shipping Rs {state['shipping_cost']}.")
    msg = phrase(template, "confirm_order", trace)
    with connect() as c:
        c.execute("INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?,?)",
                  (state["order_id"], state["item"], state["quantity"], state["order_value"],
                   "fulfilled", state["winner"]["courier"], state["shipping_cost"], None))
        c.execute("UPDATE courier_contracts SET status='confirmed' WHERE order_id=?", (state["order_id"],))
    trace.append("[confirm_order] order row saved, courier contract confirmed, STATUS = FULFILLED")
    return {"status": "fulfilled", "final_message": msg, "trace": trace}


def decline_order(state: OrderState) -> dict:
    trace = T(state)
    reason = state.get("decline_reason", "unknown")
    templates = {
        "insufficient_stock": f"Sorry, order {state['order_id']} could not be placed: only "
                              f"{state.get('available_stock', 0)} unit(s) of {state['item']} in stock, "
                              f"you asked for {state['quantity']}.",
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
        c.execute("INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?,?)",
                  (state["order_id"], state["item"], state["quantity"], state.get("order_value", 0.0),
                   "declined", None, None, reason))
    trace.append(f"[decline_order] reason={reason}, STATUS = DECLINED")
    return {"status": "declined", "final_message": msg, "trace": trace}


# ==========================================================================
# Graph
# ==========================================================================
def build_graph(checkpointer):
    g = StateGraph(OrderState)
    g.add_node("inventory_agent", inventory_agent)
    g.add_node("shipping_agent", shipping_agent)
    g.add_node("human_approval", human_approval)
    g.add_node("reserve_stock", reserve_stock)
    g.add_node("confirm_order", confirm_order)
    g.add_node("decline_order", decline_order)

    g.set_entry_point("inventory_agent")
    g.add_conditional_edges("inventory_agent", route_after_inventory,
                            {"shipping_agent": "shipping_agent", "decline_order": "decline_order"})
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

INTERACTIVE = "--interactive" in sys.argv   # you answer the approval prompt
VERBOSE = "--verbose" in sys.argv           # also dump full traces in the terminal
NO_OPEN = "--no-open" in sys.argv           # do not open the browser at the end
REPORT_FILE = "report.html"

NODE_ORDER = ["inventory_agent", "shipping_agent", "human_approval",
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
              "Who wins when two couriers bid the same price?"]:
        score, clause = POLICY.search(q, k=1)[0]
        EXTRA["rag"].append((q, score, clause))
    print("RAG: answered 3 policy questions from retrieved clauses (see report)")


def run_order(label: str, order: dict, auto_decision: Optional[dict] = None):
    no = len(CASES) + 1
    print(f"\n[{no}] {label}")
    app, conn = open_app()
    cfg = {"configurable": {"thread_id": order["order_id"]}}   # one thread per order
    app.invoke({**order, "trace": []}, cfg)

    paused = None
    snap = app.get_state(cfg)
    if snap.next:
        req = snap.tasks[0].interrupts[0].value
        print(f"    PAUSED at '{snap.next[0]}': Rs {req['order_value']:,.0f} is above the "
              f"Rs {req['threshold']:,.0f} threshold, waiting for a human")
        conn.close()
        del app
        print("    crash simulated -> new graph + new SQLite connection, same thread_id")
        app, conn = open_app()
        snap = app.get_state(cfg)
        recovered_next = list(snap.next)
        print(f"    recovered from checkpoint, next node = {recovered_next[0]}")
        if INTERACTIVE:
            ans = input("    Approve this order? [y/n]: ").strip().lower() == "y"
            decision = {"approved": ans, "approver": "you"}
        else:
            decision = auto_decision or {"approved": True, "approver": "manager"}
        print(f"    human decision: {'APPROVED' if decision['approved'] else 'REJECTED'} by {decision['approver']}")
        app.invoke(Command(resume=decision), cfg)
        paused = {"req": req, "recovered_next": recovered_next, "decision": decision}

    r = app.get_state(cfg).values
    conn.close()

    rec = {
        "no": no, "label": label, "order": order, "paused": paused,
        "status": r["status"], "reason": r.get("decline_reason"),
        "order_value": r.get("order_value", 0.0), "bids": r.get("bids"),
        "winner": r.get("winner"), "shipping_cost": r.get("shipping_cost"),
        "threshold": r.get("approval_threshold"),
        "message": r["final_message"], "trace": r["trace"],
        "visited": visited_nodes(r["trace"]),
    }
    CASES.append(rec)

    head = f"    {order['order_id']}  {order['item']} x{order['quantity']}  Rs {rec['order_value']:,.0f}"
    if rec["status"] == "fulfilled":
        print(f"{head}  ->  FULFILLED  (courier {rec['winner']['courier']}, shipping Rs {rec['shipping_cost']:g})")
    else:
        print(f"{head}  ->  DECLINED   (reason: {rec['reason']})")

    if VERBOSE:
        if r.get("bids"):
            print(bid_table(r["bids"], r["winner"]))
        for ln in r["trace"]:
            print("      ", ln)
    return r, paused is not None


def snapshot_item(order_id: str, item: str) -> dict:
    return {
        "stock": db_rows("SELECT stock FROM inventory WHERE item=?", (item,))[0][0],
        "order": db_rows("SELECT status, courier, shipping_cost, reason FROM orders WHERE order_id=?", (order_id,))[0],
        "contract": db_rows("SELECT courier, price, status FROM courier_contracts WHERE order_id=?", (order_id,))[0],
    }


def print_summary() -> None:
    print("\n" + "=" * 74 + "\nSUMMARY\n" + "=" * 74)
    print(f"{'Order':<9}{'Case':<46}{'Status':<11}Detail")
    print("-" * 74)
    for c in CASES:
        detail = (f"{c['winner']['courier']}, Rs {c['shipping_cost']:g}"
                  if c["status"] == "fulfilled" else c["reason"])
        print(f"{c['order']['order_id']:<9}{c['label'][:44]:<46}{c['status'].upper():<11}{detail}")


# ==========================================================================
# HTML report
# ==========================================================================
CSS = """
:root{--bg:#fff;--card:#f6f6f3;--text:#1e1e1c;--muted:#6a6963;--line:#dcdbd3;
--ok:#1b6e45;--okbg:#e4f3ea;--bad:#9c2e28;--badbg:#fbe8e6;--warn:#7d5200;--warnbg:#fff1cf;
--acc:#27579f;--accbg:#e6eefa}
@media (prefers-color-scheme: dark){:root{--bg:#171719;--card:#212124;--text:#ececea;--muted:#a3a29b;
--line:#38383c;--ok:#74d4a4;--okbg:#16322a;--bad:#f29d97;--badbg:#3b1e1c;--warn:#ebc66f;
--warnbg:#3a2f12;--acc:#8fb6f2;--accbg:#1a2a44}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:26px;margin:0 0 4px;font-weight:600}
h2{font-size:20px;margin:44px 0 6px;font-weight:600}
h3{font-size:16px;margin:0;font-weight:600}
.sub,.muted{color:var(--muted)}
.sub{margin:0 0 24px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.stat b{display:block;font-size:26px;line-height:1.2;font-weight:600}
.stat span{color:var(--muted);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin:16px 0}
.cardhead{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px}
.cardhead .no{background:var(--accbg);color:var(--acc);border-radius:8px;padding:2px 10px;font-weight:600;font-size:13px}
.badge{border-radius:20px;padding:2px 12px;font-size:13px;font-weight:600;margin-left:auto}
.badge.ok{background:var(--okbg);color:var(--ok)}
.badge.bad{background:var(--badbg);color:var(--bad)}
.meta{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:14px;margin:6px 0 12px}
.meta span{color:var(--muted)}
.meta b{font-weight:500;color:var(--text)}
.path{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 14px}
.chip{border:1px solid var(--line);border-radius:6px;padding:1px 9px;font-size:12.5px;font-family:ui-monospace,Consolas,monospace}
.chip.on{background:var(--accbg);color:var(--acc);border-color:var(--acc)}
.chip.off{color:var(--muted);opacity:.55;text-decoration:line-through}
table.t{width:100%;border-collapse:collapse;font-size:14px;margin:6px 0 12px}
.t th,.t td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line)}
.t th{color:var(--muted);font-weight:500;font-size:13px}
.t .num{text-align:right;font-variant-numeric:tabular-nums}
.t tr.win td{background:var(--okbg);color:var(--ok);font-weight:600}
.t tr.inel td{color:var(--muted);text-decoration:line-through}
.steps{margin:8px 0 12px;padding-left:20px}
.steps li{margin:3px 0}
.callout{background:var(--warnbg);color:var(--warn);border-radius:10px;padding:10px 14px;margin:10px 0;font-size:14px}
.msg{border-left:3px solid var(--line);padding:4px 14px;margin:10px 0;color:var(--text)}
details{margin-top:8px}
summary{cursor:pointer;color:var(--acc);font-size:14px}
pre{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto;font:12.5px/1.55 ui-monospace,Consolas,monospace;white-space:pre-wrap}
code{font-family:ui-monospace,Consolas,monospace;font-size:13px;background:var(--bg);padding:1px 5px;border-radius:4px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.cols .card{margin:0}
.bad-text{color:var(--bad);font-weight:600}
.ok-text{color:var(--ok);font-weight:600}
.qa dt{font-weight:600;margin-top:14px}
.qa dd{margin:4px 0 0}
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


def _case_card(c: Dict[str, Any]) -> str:
    o = c["order"]
    ok = c["status"] == "fulfilled"
    badge = '<span class="badge %s">%s</span>' % ("ok" if ok else "bad", "Fulfilled" if ok else "Declined")
    meta = [("Item", "%s x %s" % (o["item"], o["quantity"])),
            ("Weight", "%g kg each" % o["weight_kg"]),
            ("Distance", "%g km" % o["distance_km"]),
            ("Order value", "Rs {:,.0f}".format(c["order_value"]))]
    if o.get("inventory_source") == "stale_cache":
        meta.append(("Inventory source", "stale cache (simulated bug)"))
        meta.append(("Guard", "ON (fix)" if o.get("guard", True) else "OFF"))
    meta_html = "".join("<div><span>%s</span> <b>%s</b></div>" % (esc(k), esc(v)) for k, v in meta)
    chips = "".join('<span class="chip %s">%s</span>' % ("on" if n in c["visited"] else "off", n)
                    for n in NODE_ORDER)

    parts = ['<div class="card">',
             '<div class="cardhead"><span class="no">#%d</span><h3>%s</h3>%s</div>'
             % (c["no"], esc(c["label"]), badge),
             '<div class="meta"><div><span>Order</span> <b>%s</b></div>%s</div>' % (esc(o["order_id"]), meta_html),
             '<div class="path">%s</div>' % chips]

    if c["bids"]:
        parts.append("<b>Contract-net bids</b>" + _bid_table_html(c["bids"], c["winner"]))

    p = c["paused"]
    if p:
        req, d = p["req"], p["decision"]
        parts.append(
            '<b>Human approval and resume</b><ol class="steps">'
            "<li>Paused at <code>human_approval</code>: order value Rs {:,.0f} is above the Rs {:,.0f} "
            "threshold (courier {}, shipping Rs {:g}).</li>"
            "<li>Crash simulated: the graph object and the SQLite connection were thrown away.</li>"
            "<li>Recovered from the checkpoint (thread <code>{}</code>), next node = <code>{}</code>.</li>"
            "<li>Decision by <b>{}</b>: <b>{}</b>.</li></ol>".format(
                req["order_value"], req["threshold"], esc(req["courier"]), req["shipping_cost"],
                esc(o["order_id"]), esc(p["recovered_next"][0]), esc(d["approver"]),
                "APPROVED" if d["approved"] else "REJECTED"))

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


def build_report() -> str:
    fulfilled = sum(1 for c in CASES if c["status"] == "fulfilled")
    declined = len(CASES) - fulfilled
    resumed = sum(1 for c in CASES if c["paused"])
    dmg, fixed = EXTRA["damage"], EXTRA["fixed"]
    stats = [(len(CASES), "orders processed"), (fulfilled, "fulfilled"), (declined, "declined"),
             (resumed, "paused and resumed"), (dmg["stock"], "stock after the unfixed bug")]
    stats_html = "".join('<div class="stat"><b>%s</b><span>%s</span></div>' % (esc(n), esc(t)) for n, t in stats)

    summary_rows = [(c["order"]["order_id"], c["label"], "Rs {:,.0f}".format(c["order_value"]), c["status"],
                     ("%s, Rs %g" % (c["winner"]["courier"], c["shipping_cost"])) if c["status"] == "fulfilled"
                     else c["reason"]) for c in CASES]

    by_id = {c["order"]["order_id"]: c for c in CASES}
    e1, e2 = by_id["ORD-005"], by_id["ORD-006"]
    thr = int(e1["threshold"])  # read from policy clause P2 by the shipping agent

    body = [
        "<h1>Order fulfillment agent &ndash; run report</h1>",
        '<p class="sub">LangGraph &middot; SQLite store + checkpointer &middot; policy RAG &middot; '
        "contract-net couriers &middot; human approval &middot; generated %s</p>" % esc(time.strftime("%d %b %Y, %H:%M")),
        '<div class="stats">%s</div>' % stats_html,

        "<h2>All orders at a glance</h2>",
        _rows_table(["Order", "Case", "Value", "Status", "Courier / reason"], summary_rows),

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
        "<b>orders</b>" + _rows_table(["order", "item", "qty", "value", "status", "courier", "shipping", "reason"],
                                       db_rows("SELECT * FROM orders ORDER BY order_id")),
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
        "reserve in <code>reserve_stock</code> plus cancelling the contract on failure (ORD-006).</dd></dl>"
        % (thr, dmg["stock"]),
    ]
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            "<title>Order fulfillment - run report</title><style>%s</style></head>"
            "<body><main>%s</main></body></html>" % (CSS, "".join(body)))


def write_report() -> Path:
    path = Path(REPORT_FILE).resolve()
    path.write_text(build_report(), encoding="utf-8")
    return path


if __name__ == "__main__":
    for f in (BUSINESS_DB, CHECKPOINT_DB):
        if os.path.exists(f):
            os.remove(f)
    init_db()
    print("Running 6 orders through the graph (add --verbose for full traces)")
    rag_demo()

    a, _ = run_order("Normal order, low value (auto-approved)",
                     {"order_id": "ORD-001", "item": "widget", "quantity": 3,
                      "weight_kg": 1.2, "distance_km": 150})
    b, _ = run_order("Insufficient stock (decline, shipping never runs)",
                     {"order_id": "ORD-002", "item": "gadget", "quantity": 20,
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

    print_summary()

    eligible_a = [x["price"] for x in a["bids"] if x["eligible"]]
    assert a["status"] == "fulfilled" and a["shipping_cost"] == min(eligible_a)
    assert not a["needs_approval"]
    assert b["status"] == "declined" and "bids" not in b          # shipping never ran
    assert c_paused and c["status"] == "fulfilled" and c["approver"] == "manager"
    assert d_paused and d["status"] == "declined" and d["decline_reason"] == "rejected_by_approver"
    assert any(not x["eligible"] for x in d["bids"])               # an ineligible courier declined
    assert db_rows("SELECT status FROM courier_contracts WHERE order_id='ORD-004'")[0][0] == "cancelled"
    assert e1["status"] == "fulfilled" and EXTRA["damage"]["stock"] < 0   # the wrong answer got through
    assert e2["status"] == "declined" and e2["decline_reason"] == "reservation_failed"
    assert EXTRA["fixed"]["stock"] == 0
    assert db_rows("SELECT status FROM courier_contracts WHERE order_id='ORD-006'")[0][0] == "cancelled"
    print("\nAll assertions passed.")

    report = write_report()
    print(f"\nReport written: {report}")
    if not NO_OPEN:
        webbrowser.open(report.as_uri())