# Order Fulfillment Agent (LangGraph)

A multi-agent order processor built with LangGraph. An order is checked against stock, couriers bid for the shipment, high-value orders wait for human approval, and stock is reserved before the order is confirmed or declined. Everything is stored in SQLite, and an interrupted order can be resumed from a checkpoint.

## What it demonstrates

Area | What you will see

SQLite store | Inventory, orders and courier contracts persist in `orders.db`

Checkpointer | A high-value order pauses, the program "crashes", then resumes from `checkpoints.db`

RAG | The Rs 5000 approval threshold is read from a retrieved shipping-policy clause

Contract-net | Three couriers bid, ineligible ones decline, the cheapest eligible bid wins

Human approval | Orders above the threshold pause until approved or rejected

Error propagation | A stale inventory answer causes damage downstream, then a fix stops it

Partial-fulfilment loop | If stock is short, the system offers the available quantity; accept loops back to the normal flow, reject declines

The run processes eight orders and produces a readable `report.html`.

## Files

```
order_fulfillment_extended.py   the whole program
requirements.txt                pinned Python packages
Dockerfile                      builds the image
docker-compose.yml              one-command runs (with or without the LLM)
.dockerignore
README.md
```

## Option A: Docker, no LLM (easiest, nothing else to install)

Needs only Docker Desktop (Windows/Mac) or Docker Engine (Linux).

```
docker compose run --rm app
```

Open `output/report.html` in your browser when it finishes. The terminal shows a short summary only.

Messages use fixed templates in this mode, because no LLM is running.

## Option B: Docker with the local LLM (Ollama, qwen2.5:3b)

```
docker compose --profile llm run --rm app-llm
```

- The first run downloads the model (about 2 GB) and can take several minutes. Later runs reuse it.
- The LLM only rewords the final customer message. It never decides whether an order is accepted.
- Stop the Ollama container afterwards: `docker compose --profile llm down`

## Option C: Run without Docker

Needs Python 3.10 or newer (tested on 3.12).

```
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
python order_fulfillment_extended.py
```

This opens `report.html` in your browser automatically.

For LLM-reworded messages, install [Ollama](https://ollama.com/), run `ollama pull qwen2.5:3b`, and make sure the Ollama app is running. Without it the script falls back to templates.

## Options

Flag | Effect

`--verbose` | Print full traces and bid tables in the terminal

`--interactive` | You answer the approval and partial-offer prompts yourself

`--json-report` | Also write `report.json` with a machine-readable summary

`--no-open` | Do not open the browser at the end

Environment variable | Effect

`USE_OLLAMA=0` | Skip the LLM and always use template messages

`OLLAMA_HOST` | Address of the Ollama server (set automatically in Docker)

Examples:

```
python order_fulfillment_extended.py --verbose
docker compose run --rm app --interactive --no-open     # Docker needs --no-open too
```

PowerShell: set an env var with `$env:USE_OLLAMA="0"` before running.

## Packages

Install these (already pinned in `requirements.txt`):

Package | Why

`langgraph` | The graph engine

`langgraph-checkpoint-sqlite` | The SQLite checkpointer. `langgraph` alone is **not** enough and fails with `ModuleNotFoundError: langgraph.checkpoint.sqlite`

`ollama` | Optional. Only for LLM-reworded messages

Do not install or worry about:

- `sqlite3` is part of Python. Do not `pip install` it.
- `langchain`, `langchain-community`, `chromadb`, `faiss`, `sentence-transformers`: not used. The RAG is plain Python.
- Other `langgraph` versions: stick to the pinned one. Older versions lack `interrupt()` and `Command`.

## Files the program creates

Written to the current folder (to `output/` when using Docker):

File | Content

`report.html` | The readable report. Open this one

`orders.db` | Inventory, orders and courier contracts

`checkpoints.db` | Saved graph state per order

Both databases are deleted and recreated at the start of each run, so results are repeatable.

## The eight test orders

Order | Scenario | Expected result

ORD-001 | Normal low-value order | Fulfilled, cheapest courier wins

ORD-002 | Item with zero stock | Declined, no offer possible, shipping never runs

ORD-003 | High value, approved after a simulated crash | Fulfilled

ORD-004 | High value, rejected | Declined, courier contract cancelled

ORD-005 | Stale inventory answer, no fix | Fulfilled wrongly, stock goes to -2

ORD-006 | Same stale answer, with the fix | Declined, stock stays 0

ORD-007 | Asked 10, only 5 in stock, offer accepted | Loops back, fulfilled with 5

ORD-008 | Asked 10, only 6 in stock, offer rejected | Declined, no courier contract, stock untouched

The script ends with assertions, and prints `All assertions passed.` if every scenario behaved as expected.

## Troubleshooting

Problem | Fix

`ModuleNotFoundError: langgraph.checkpoint.sqlite` | `pip install langgraph-checkpoint-sqlite`

Ollama error `bind: Only one usage of each socket address` | Ollama is already running. Do not run `ollama serve` again

Script seems stuck on the first LLM call | The model is loading. Wait 10 to 30 seconds, or run with `USE_OLLAMA=0`

Output shows templates, not LLM text | Ollama is not running or the model is not pulled. Run `ollama list`

`report.html` did not open (Docker) | Expected. Open `output/report.html` yourself

Linux: files in `output/` owned by root | Run `sudo chown -R $USER output`

Windows: Docker volume errors | Make sure the project folder is in a drive shared with Docker Desktop

## How it works, briefly

```
inventory_agent -> shipping_agent -> [human_approval] -> reserve_stock -> confirm_order
   |    ^                |                  |                  |
   |    | accepted       +------------------+------------------+--> decline_order
   v    |
offer_partial --rejected--------------------------------------------> decline_order
```

- `inventory_agent`: reads stock and computes the order value.
- `offer_partial`: if some stock exists but not enough, offers the available quantity once and pauses for the customer. Accepted loops back to `inventory_agent`; rejected goes to `decline_order`.
- `shipping_agent`: retrieves policy clauses (RAG), runs the courier bidding, awards the contract.
- `human_approval`: pauses the graph when the order value is above the threshold.
- `reserve_stock`: reserves stock with one atomic SQL statement, which is the fix for the wrong-inventory problem.
- `confirm_order` / `decline_order`: write the order row and the customer message. Declining cancels any awarded courier contract.

Known limits: the agents are deterministic graph nodes (not LLM-driven), the couriers are local objects, the RAG is keyword-based TF-IDF, and the stale cache is a simulated fault.
