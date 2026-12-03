from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from tools import MENU, llm, save_order


class Order(BaseModel):
    """Structured bakery order extracted from a customer message."""

    name: str = Field(description="Customer's first name")
    item: Literal["plum cake", "chocolate cake", "cupcake"] = Field(description="Menu item")
    qty: int = Field(ge=1, description="How many")
    date: str = Field(description="Pickup date as the customer said it")
    eggless: bool = Field(description="True if the customer asked for eggless")


class BakeryState(TypedDict, total=False):
    message: str
    order: dict
    approved: bool
    reply: str


extractor = llm.with_structured_output(Order)


def sales(state: BakeryState) -> dict:
    """Extract a structured order from the customer's message and compute total."""
    order = extractor.invoke(state["message"])
    return {
        "order": {
            **order.model_dump(),
            "total": MENU[order.item] * order.qty,
        }
    }


def owner_approval(state: BakeryState) -> dict:
    """Pause execution to request owner approval for the extracted order."""
    decision = interrupt({"question": "Approve this order?", "order": state["order"]})
    return {"approved": str(decision).strip().lower() in ("yes", "y")}


def operations(state: BakeryState) -> dict:
    """Persist the approved order and build the confirmation reply."""
    o = state["order"]
    save_order(o)
    return {
        "reply": f"Confirmed, {o['name']}! {o['qty']} x {o['item']} for {o['date']}, Rs {o['total']}."
    }


def decline(state: BakeryState) -> dict:
    """Return a polite decline message when the owner rejects the order."""
    return {
        "reply": "Sorry, we can't confirm this order right now. The owner will contact you shortly."
    }


def after_approval(state: BakeryState) -> str:
    """Route to operations if approved, otherwise to decline."""
    return "operations" if state["approved"] else "decline"


builder = StateGraph(BakeryState)
builder.add_node("sales", sales)
builder.add_node("owner_approval", owner_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)

builder.add_edge(START, "sales")
builder.add_edge("sales", "owner_approval")
builder.add_conditional_edges(
    "owner_approval",
    after_approval,
    {"operations": "operations", "decline": "decline"},
)
builder.add_edge("operations", END)
builder.add_edge("decline", END)

graph = builder.compile(checkpointer=InMemorySaver())
