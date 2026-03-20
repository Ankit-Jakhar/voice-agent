# ================================
# Voice AI Agent — Tool Definitions + Mock Handlers
# ================================
import json

# --- Tool Definitions (LLM ko yahi pass hoga) ---
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_customer",
            "description": "Look up customer by name, email, or ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "query_type": {
                        "type": "string",
                        "enum": ["name", "email", "account_id"]
                    }
                },
                "required": ["query", "query_type"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_order_status",
            "description": "Get order tracking and status by order ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"}
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "process_refund",
            "description": "Initiate a refund for an order",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"}
                },
                "required": ["order_id", "reason"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Escalate issue to support team",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "subject": {"type": "string"},
                    "description": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high"]
                    }
                },
                "required": ["customer_id", "subject", "description", "priority"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search policy and product FAQs",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_callback",
            "description": "Book a callback time for the customer",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "callback_time": {"type": "string"},
                    "reason": {"type": "string"}
                },
                "required": ["customer_id", "callback_time", "reason"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_to_human",
            "description": "Transfer call to human agent",
            "parameters": {
                "type": "object",
                "properties": {
                    "department": {"type": "string"},
                    "summary": {"type": "string"}
                },
                "required": ["department", "summary"]
            }
        }
    }
]


# --- Mock Execution Handlers ---
def execute_tool(name: str, arguments: str) -> str:
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid arguments"})

    try:
        if name == "lookup_customer":
            return json.dumps({
                "customer_id": "CUST-001",
                "name": "Rahul Sharma",
                "email": "rahul@example.com",
                "account_status": "active",
                "plan": "Premium"
            })

        elif name == "check_order_status":
            return json.dumps({
                "order_id": args.get("order_id"),
                "status": "In Transit",
                "estimated_delivery": "March 18, 2026",
                "tracking_number": "TRK-98765",
                "carrier": "BlueDart"
            })

        elif name == "process_refund":
            return json.dumps({
                "refund_id": "REF-4421",
                "order_id": args.get("order_id"),
                "status": "Initiated",
                "amount": "₹1,299",
                "credited_in": "5-7 business days"
            })

        elif name == "create_ticket":
            return json.dumps({
                "ticket_id": "TKT-8801",
                "status": "Created",
                "priority": args.get("priority"),
                "eta": "24 hours"
            })

        elif name == "search_knowledge_base":
            return json.dumps({
                "answer": "Our return policy allows returns within 30 days of delivery. Items must be unused and in original packaging.",
                "source": "Return Policy v2.1"
            })

        elif name == "schedule_callback":
            return json.dumps({
                "confirmation_id": "CB-2291",
                "scheduled_time": args.get("callback_time"),
                "status": "Confirmed"
            })

        elif name == "transfer_to_human":
            return json.dumps({
                "status": "Transferring",
                "department": args.get("department"),
                "wait_time": "2 minutes"
            })

        else:
            return json.dumps({"error": f"Unknown tool: {name}"})

    except Exception as e:
        return json.dumps({"error": str(e)})