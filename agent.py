"""
Logistics Shipment AI Assistant
--------------------------------
A small LLM-powered agent that answers natural-language questions about
shipment data and drafts delay-notification messages.

Core idea (this is the pattern behind most real AI agents):
  1. The LLM decides WHAT needs to happen based on the user's question
     (which "tool" to call, and with what arguments).
  2. Plain Python code actually DOES it — it queries the real dataset.
     The LLM never invents shipment numbers itself; it only sees data
     that the tool returns. This is what "grounding" means.
  3. The LLM turns the tool's result into a clear natural-language answer.

Run it with: python agent.py
Requires an ANTHROPIC_API_KEY environment variable.
"""

import os
import json
import pandas as pd
from anthropic import Anthropic

client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
MODEL = "claude-sonnet-4-6"

df = pd.read_csv("shipments.csv")

# --------------------------------------------------------------------------
# TOOLS — these are the only actions the agent is allowed to take.
# Each tool is a plain Python function; the LLM cannot bypass them.
# --------------------------------------------------------------------------

def query_shipments(status=None, origin=None, destination=None):
    """Filter the shipment dataset by optional status / origin / destination."""
    result = df.copy()
    if status:
        result = result[result["status"].str.lower() == status.lower()]
    if origin:
        result = result[result["origin"].str.lower() == origin.lower()]
    if destination:
        result = result[result["destination"].str.lower() == destination.lower()]
    return result.to_dict(orient="records")


def draft_delay_notification(shipment_id):
    """Pull the real details of a shipment so the LLM can draft an accurate
    delay notification (instead of guessing carrier/destination/date)."""
    row = df[df["shipment_id"] == shipment_id]
    if row.empty:
        return {"error": f"No shipment found with ID {shipment_id}"}
    row = row.iloc[0]
    return {
        "shipment_id": shipment_id,
        "carrier": row["carrier"],
        "destination": row["destination"],
        "expected_delivery": row["expected_delivery"],
        "status": row["status"],
    }


# Tool definitions Claude uses to decide when/how to call the functions above.
TOOLS = [
    {
        "name": "query_shipments",
        "description": "Search the shipment database by status, origin, or destination.",
        "input_schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "description": "e.g. 'Delayed', 'In Transit', 'Delivered'"},
                "origin": {"type": "string", "description": "Origin city"},
                "destination": {"type": "string", "description": "Destination city"},
            },
        },
    },
    {
        "name": "draft_delay_notification",
        "description": "Get the real details of one shipment (by ID) needed to draft an accurate delay notification.",
        "input_schema": {
            "type": "object",
            "properties": {
                "shipment_id": {"type": "string", "description": "e.g. SHP1002"},
            },
            "required": ["shipment_id"],
        },
    },
]

TOOL_FUNCTIONS = {
    "query_shipments": query_shipments,
    "draft_delay_notification": draft_delay_notification,
}

SYSTEM_PROMPT = (
    "You are a logistics operations assistant. Answer questions about shipments "
    "using the tools provided — never guess shipment data yourself. When asked to "
    "notify someone about a delay, first fetch the real shipment details with "
    "draft_delay_notification, then write a short, professional notification message."
)

# --------------------------------------------------------------------------
# AGENT LOOP — sends the conversation to Claude, executes any tool calls it
# asks for, feeds the results back, and repeats until Claude gives a final
# natural-language answer.
# --------------------------------------------------------------------------

def ask_agent(user_question):
    messages = [{"role": "user", "content": user_question}]

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        if response.stop_reason != "tool_use":
            # Claude produced a final answer — no more tools needed.
            return "".join(block.text for block in response.content if block.type == "text")

        # Claude wants to call one or more tools. Run them for real.
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                func = TOOL_FUNCTIONS[block.name]
                result = func(**block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result),
                })
        messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    print("Logistics AI Assistant — ask a question (type 'quit' to exit)")
    print("Try: 'Which shipments are delayed?' or 'Draft a delay notice for SHP1002'\n")
    while True:
        q = input("You: ")
        if q.lower() in ("quit", "exit"):
            break
        print("\nAssistant:", ask_agent(q), "\n")
