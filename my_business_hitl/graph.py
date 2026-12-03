from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from tools import calculate_total, llm, save_booking


class ServiceRequest(BaseModel):
    """Structured NovaTech Gadgets & Repair Studio booking or order."""

    customer_name: str = Field(description="Customer's first name")
    service_or_item: Literal[
        "laptop screen replacement",
        "thermal repaste and deep cleaning",
        "mechanical keyboard",
        "wireless gaming mouse",
        "usb-c docking station",
        "1tb nvme ssd",
    ] = Field(description="Requested NovaTech repair service or gadget")
    qty: int = Field(ge=1, description="Quantity of items or devices")
    scheduled_date: str = Field(
        description="Drop-off or pickup date as stated by the customer"
    )
    express: bool = Field(
        description="True if the customer requested express/same-day priority service"
    )


class NovaTechState(TypedDict, total=False):
    message: str
    booking: dict
    approved: bool
    reply: str


extractor = llm.with_structured_output(ServiceRequest)


def intake(state: NovaTechState) -> dict:
    """Extract a structured service/order request and compute the total price."""
    req = extractor.invoke(state["message"])
    total = calculate_total(req.service_or_item, req.qty, req.express)
    return {
        "booking": {
            **req.model_dump(),
            "total": total,
        }
    }


def manager_approval(state: NovaTechState) -> dict:
    """Pause execution for NovaTech manager approval before confirming."""
    decision = interrupt(
        {
            "question": "Approve this NovaTech booking/order?",
            "booking": state["booking"],
        }
    )
    return {"approved": str(decision).strip().lower() in ("yes", "y")}


def dispatch(state: NovaTechState) -> dict:
    """Persist the approved booking/order and return confirmation."""
    b = state["booking"]
    save_booking(b)
    express_note = " (Express)" if b["express"] else ""
    return {
        "reply": (
            f"Confirmed, {b['customer_name']}! {b['qty']} x {b['service_or_item']}"
            f"{express_note} for {b['scheduled_date']}, Rs {b['total']}."
        )
    }


def decline(state: NovaTechState) -> dict:
    """Return a polite decline message when the manager rejects the request."""
    return {
        "reply": "Sorry, we can't confirm this NovaTech request right now. Our technician will contact you shortly."
    }


def after_approval(state: NovaTechState) -> str:
    """Route to dispatch if approved, otherwise to decline."""
    return "dispatch" if state["approved"] else "decline"


builder = StateGraph(NovaTechState)
builder.add_node("intake", intake)
builder.add_node("manager_approval", manager_approval)
builder.add_node("dispatch", dispatch)
builder.add_node("decline", decline)

builder.add_edge(START, "intake")
builder.add_edge("intake", "manager_approval")
builder.add_conditional_edges(
    "manager_approval",
    after_approval,
    {"dispatch": "dispatch", "decline": "decline"},
)
builder.add_edge("dispatch", END)
builder.add_edge("decline", END)

graph = builder.compile(checkpointer=InMemorySaver())
