"""
CRM MCP Server — Customer profile & shipping status lookup.
Used by customer_support_agent.py as an external MCP tool server.

Demonstrates MCP integration: the agent gets tools from an external
server over stdio, keeping CRM logic decoupled from agent logic.

Run standalone:
    uv run MCP/crm_server.py
"""

import json
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("crm-server")

# ── Mock CRM Data ────────────────────────────────────────────────────────────

CUSTOMERS = {
    "CUST-001": {
        "name": "Alice Johnson",
        "email": "alice@example.com",
        "tier": "gold",
        "lifetime_orders": 23,
        "lifetime_spend": 2450.00,
        "notes": "Prefers email communication. Loyal customer since 2023.",
    },
    "CUST-002": {
        "name": "Bob Smith",
        "email": "bob@example.com",
        "tier": "silver",
        "lifetime_orders": 7,
        "lifetime_spend": 689.50,
        "notes": "Had a return issue in Jan 2026, resolved satisfactorily.",
    },
}

SHIPMENTS = {
    "1Z999AA10123456784": {
        "carrier": "UPS",
        "status": "delivered",
        "last_location": "Customer doorstep",
        "estimated_delivery": "2026-02-20",
        "events": [
            {"date": "2026-02-20 14:23", "event": "Delivered"},
            {"date": "2026-02-20 08:15", "event": "Out for delivery"},
            {"date": "2026-02-19 18:30", "event": "Arrived at local facility"},
        ],
    },
    "1Z999AA10123456785": {
        "carrier": "UPS",
        "status": "in_transit",
        "last_location": "Regional sorting center, Chicago IL",
        "estimated_delivery": "2026-03-11",
        "events": [
            {"date": "2026-03-07 22:10", "event": "Departed facility"},
            {"date": "2026-03-07 09:00", "event": "Arrived at sorting center"},
            {"date": "2026-03-06 16:45", "event": "Picked up by carrier"},
        ],
    },
}


# ── MCP Tools ────────────────────────────────────────────────────────────────

@mcp.tool(
    name="get_customer_profile",
    description=(
        "Look up a customer profile by customer ID (e.g. CUST-001). "
        "Returns tier, lifetime stats, and notes. Use this to personalize support."
    ),
)
def get_customer_profile(customer_id: str) -> str:
    customer_id = customer_id.strip().upper()
    customer = CUSTOMERS.get(customer_id)
    if not customer:
        return json.dumps({"error": f"Customer {customer_id} not found."})
    return json.dumps({"customer_id": customer_id, **customer})


@mcp.tool(
    name="get_shipping_status",
    description=(
        "Get real-time shipping status for a tracking number. "
        "Returns carrier, current status, location, and recent tracking events."
    ),
)
def get_shipping_status(tracking_number: str) -> str:
    tracking_number = tracking_number.strip()
    shipment = SHIPMENTS.get(tracking_number)
    if not shipment:
        return json.dumps({"error": f"Tracking number {tracking_number} not found."})
    # Return slim response: latest 3 events only
    result = {
        "tracking_number": tracking_number,
        "carrier": shipment["carrier"],
        "status": shipment["status"],
        "last_location": shipment["last_location"],
        "estimated_delivery": shipment["estimated_delivery"],
        "recent_events": shipment["events"][:3],
    }
    return json.dumps(result)


if __name__ == "__main__":
    mcp.run()
