# E-Commerce Customer Support Agent

A production-grade AI customer support agent for e-commerce, built on the **OpenAI Agents SDK (v0.10.3)**. Demonstrates multi-agent handoffs, security guardrails, structured logging, MCP integration, and enterprise patterns like rate limiting, idempotency, and cost tracking.

---

## Features

- **Multi-agent system** — Triage, Order, Product, and Returns specialists with bidirectional handoffs
- **Input guardrails** — Layered defense: keyword blocklist + LLM-based safety classifier
- **Output guardrail** — PII/internal data leak prevention
- **Audit logging** — Structured logs with trace IDs, latency, cost tracking, and secret scrubbing → `logs/audit.jsonl`
- **MCP integration** — CRM server (customer profiles + shipping status) via `MCPServerStdio`
- **Structured output** — `ReturnDecision` Pydantic model on the Returns agent
- **Streaming mode** — Token-by-token output via `--stream` flag
- **Rate limiting** — 20 messages/minute per session
- **Idempotency** — Duplicate return prevention
- **High-value gating** — Refunds >$200 require human approval
- **Retry + backoff** — 3 attempts with exponential backoff on transient failures
- **Conversation compaction** — Auto-summarizes history at >6000 tokens or >10 turns

---

## Prerequisites

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)** — fast Python package manager

Install `uv` if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## Setup

### 1. Clone / navigate to the project

```bash
cd /path/to/Agents
```

### 2. Install dependencies

```bash
uv sync
```

This reads `pyproject.toml` and installs all dependencies (including `openai-agents`, `mcp`, `fastmcp`, etc.) into a local `.venv`.

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-proj-...
```

> The agent uses `gpt-4o-mini` by default. An `ANTHROPIC_API_KEY` is only needed for other scripts in this repo (e.g. `agent.py`).

---

## Project Structure

```
Agents/
├── customer_support_agent.py   # Main agent — entry point
├── MCP/
│   └── crm_server.py           # FastMCP server: customer profiles + shipping status
├── logs/
│   └── audit.jsonl             # Audit log (auto-created on first run)
├── pyproject.toml
└── .env                        # API keys (not committed)
```

---

## Running the Agent

### Standard mode (full response after completion)

```bash
uv run customer_support_agent.py
```

### Streaming mode (token-by-token output)

```bash
uv run customer_support_agent.py --stream
```

### In-session commands

| Command | Description |
|---------|-------------|
| `quit`  | Exit the session |
| `audit` | Print the full audit summary for the current session |

---

## Sample Run

```
$ uv run customer_support_agent.py

=== E-Commerce Customer Support ===
Type 'quit' to exit | 'audit' for session summary
---

You: Hi, I placed an order recently and want to know the status.

Agent: Hello! I'd be happy to help you check on your order. Could you please
provide me with your order ID? It typically looks like ORD-XXXX.

You: It's ORD-1001

Agent: Your order ORD-1001 is currently **shipped** and on its way!

Here are the details:
- **Items:** Wireless Headphones (x1)
- **Order Total:** $89.99
- **Tracking Number:** 1Z999AA10123456784

Would you like me to look up the live shipping status for that tracking number?

You: Yes please

Agent: Here's the latest from UPS for tracking number 1Z999AA10123456784:

- **Status:** In Transit
- **Last Location:** Chicago, IL
- **Estimated Delivery:** 2024-01-20

Recent events:
1. Departed facility — Chicago, IL
2. Arrived at sort facility — Chicago, IL
3. Package picked up — New York, NY

Is there anything else I can help you with?

You: I'd actually like to return it

Agent: I can help with that. Let me transfer you to our Returns Specialist.

[Handoff → Returns Specialist]

Agent: I've reviewed your order ORD-1001. Here's the return decision:

- **Approved:** Yes
- **Reason:** Item is eligible for return within the 30-day window.
- **Refund Amount:** $89.99
- **Estimated Refund:** 5–7 business days

Your return has been initiated. Is there anything else I can help you with?

You: audit

========== SESSION AUDIT SUMMARY ==========
Session ID  : abc123...
Turns       : 4
Tool calls  : 3  (lookup_order x2, initiate_return x1)
Handoffs    : 2  (Triage → Order Specialist, Triage → Returns Specialist)
Input tokens : 1,842
Output tokens: 610
Errors      : 0
============================================

You: quit
Goodbye! Session ended.
```

---

## Mock Data Reference

Use these IDs when testing:

| Type | IDs |
|------|-----|
| Orders | `ORD-1001`, `ORD-1002`, `ORD-1003` |
| Customers (CRM) | `CUST-001`, `CUST-002` |
| Tracking numbers | `1Z999AA10123456784`, `1Z999AA10123456785` |

---

## Agent Architecture

```
User Input
    │
    ▼
┌─────────────────┐
│  Triage Agent   │  ← entry point; routes based on intent
│  (check_faq,    │
│   escalate)     │
└────────┬────────┘
         │ handoff
    ┌────┴──────────────────────┐
    ▼           ▼               ▼
┌────────┐ ┌─────────┐ ┌──────────┐
│ Order  │ │ Product │ │ Returns  │
│ Agent  │ │  Agent  │ │  Agent   │
│        │ │         │ │(struct.  │
│ + MCP  │ │         │ │ output + │
│  CRM   │ │         │ │  MCP CRM)│
└────────┘ └─────────┘ └──────────┘
    │                        │
    └────────── MCP ─────────┘
                │
         ┌──────────────┐
         │  crm_server  │  ← subprocess (FastMCP over stdio)
         │  .py         │    get_customer_profile
         │              │    get_shipping_status
         └──────────────┘
```

All agents share:
- Input guardrails: abuse keyword filter + LLM safety classifier
- Output guardrail: PII/internal data leak prevention
- `SupportAuditHooks` for structured logging

---

## Audit Logs

Each run appends structured JSON events to `logs/audit.jsonl`:

```json
{"event": "tool_end", "tool": "lookup_order", "latency_ms": 12, "session_id": "abc123", "turn_id": "t-001"}
{"event": "handoff", "from": "triage_agent", "to": "order_agent", "session_id": "abc123"}
```

Secrets (API keys, credit cards, SSNs) are automatically scrubbed before writing.
