"""
NovaTech Gadgets & Repair Studio — LangGraph Multi-Agent Router
===============================================================
Duplicates the Day 6 Sweet Crumbs router pattern for NovaTech:
  START -> classify -> {repair_booking, pricing_stock, policy_faq, other} -> END

Reuses the workspace's NovaTech tools (get_store_hours, get_price_and_stock,
book_repair_order, search_store_policies) and supports ChatOpenAI when
OPENAI_API_KEY is set, or a deterministic BaseChatModel fallback offline.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from typing_extensions import TypedDict

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# Ensure src/ is importable so we reuse the workspace's NovaTech tools
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from novatech_agent.config import PRODUCTS, REPAIR_SERVICES, STORE_NAME  # noqa: E402
from novatech_agent.tools import (  # noqa: E402
    book_repair_order,
    get_price_and_stock,
    get_store_hours,
    search_store_policies,
)

# ---------------------------------------------------------------------------
# 1. LLM Setup (ChatOpenAI when OPENAI_API_KEY is set, else MockNovaTechChatModel)
# ---------------------------------------------------------------------------


def _classify_novatech_intent(
    text: str,
) -> Literal["repair_booking", "pricing_stock", "policy_faq", "other"]:
    """Deterministic fallback intent classifier matching NovaTechIntent rules."""
    msg = text.lower().strip()

    if msg in {"hi", "hello", "hey", "good morning", "good morning!", "good evening", "thanks"}:
        return "other"

    booking_keywords = [
        "book", "schedule", "appointment", "reserve", "kavali", "repu",
        "need a repair", "fix my", "replace my",
    ]
    if any(kw in msg for kw in booking_keywords):
        return "repair_booking"

    pricing_keywords = [
        "how much", "price", "cost", "stock", "available", "in stock",
        "turnaround", "how long", "rate",
    ]
    if any(kw in msg for kw in pricing_keywords) and not any(
        w in msg for w in ["warranty", "policy", "diagnostic", "discount", "return"]
    ):
        return "pricing_stock"

    faq_keywords = [
        "warranty", "policy", "return", "diagnostic", "fee", "discount",
        "payment", "upi", "open", "close", "hours", "timing", "sunday",
    ]
    if any(kw in msg for kw in faq_keywords):
        return "policy_faq"

    return "other"


def _extract_item_or_service(text: str) -> Optional[str]:
    msg = text.lower()
    for name in list(REPAIR_SERVICES.keys()) + list(PRODUCTS.keys()):
        if name in msg:
            return name
    # Partial matches for common phrasings
    if "thermal" in msg:
        return "thermal repaste and deep cleaning"
    if "battery" in msg:
        return "smartphone battery replacement"
    if "screen" in msg:
        return "laptop screen replacement"
    if "data recovery" in msg:
        return "data recovery"
    return None


def _parse_booking_fields(text: str) -> Dict[str, Any]:
    msg = text.lower()
    service = _extract_item_or_service(msg)

    name_match = re.search(r"(?:i'm|i am|my name is)\s+([a-zA-Z]+)", text, re.IGNORECASE)
    customer_name = name_match.group(1).capitalize() if name_match else None

    day = None
    for d in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "tomorrow"):
        if d in msg:
            day = d.capitalize()
            break
    if not day and "repu" in msg:
        day = "Tomorrow"

    express_rush = "express" in msg or "rush" in msg or "urgent" in msg
    return {
        "customer_name": customer_name,
        "service_name": service,
        "appointment_day": day,
        "express_rush": express_rush,
    }


class MockNovaTechChatModel(BaseChatModel):
    """Offline LangChain BaseChatModel supporting with_structured_output & create_agent."""

    bound_tools: List[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "mock-novatech-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "MockNovaTechChatModel":
        names = [getattr(t, "name", str(t)) for t in tools]
        return MockNovaTechChatModel(bound_tools=names)

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> RunnableLambda:
        def _run(input_val: Any) -> BaseModel:
            if isinstance(input_val, str):
                text = input_val
            elif isinstance(input_val, list) and input_val:
                text = str(getattr(input_val[-1], "content", input_val[-1]))
            else:
                text = str(input_val)
            return schema(intent=_classify_novatech_intent(text))

        return RunnableLambda(_run)

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        user_msgs = [m for m in messages if isinstance(m, HumanMessage)]
        user_text = str(user_msgs[-1].content) if user_msgs else ""
        msg_lower = user_text.lower()

        if tool_msgs:
            last_tool = tool_msgs[-1]
            if (
                "book_repair_order" in self.bound_tools
                and last_tool.name == "get_price_and_stock"
                and not any(m.name == "book_repair_order" for m in tool_msgs)
            ):
                parsed = _parse_booking_fields(user_text)
                if parsed["customer_name"] and parsed["service_name"] and parsed["appointment_day"]:
                    ai_msg = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "book_repair_order",
                                "args": parsed,
                                "id": "call_book_1",
                                "type": "tool_call",
                            }
                        ],
                    )
                    return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=str(last_tool.content)))])

        # First step in ReAct loop: choose appropriate tool
        if "search_store_policies" in self.bound_tools:
            if any(w in msg_lower for w in ["open", "close", "hours", "timing", "sunday"]):
                tc = {"name": "get_store_hours", "args": {"day": "sunday" if "sunday" in msg_lower else ""}, "id": "call_faq_1", "type": "tool_call"}
            else:
                tc = {"name": "search_store_policies", "args": {"question": user_text}, "id": "call_faq_1", "type": "tool_call"}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[tc]))])

        if "book_repair_order" in self.bound_tools:
            parsed = _parse_booking_fields(user_text)
            missing = [k for k in ("customer_name", "service_name", "appointment_day") if not parsed[k]]
            if not missing:
                tc = {
                    "name": "get_price_and_stock",
                    "args": {"item_name": parsed["service_name"], "quantity": 1},
                    "id": "call_price_1",
                    "type": "tool_call",
                }
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[tc]))])
            ask = f"Please share your {', '.join(missing)} so I can confirm and book your repair."
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=ask))])

        if "get_price_and_stock" in self.bound_tools:
            item = _extract_item_or_service(msg_lower) or user_text
            tc = {"name": "get_price_and_stock", "args": {"item_name": item, "quantity": 1}, "id": "call_price_1", "type": "tool_call"}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[tc]))])

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="I'll check with our lead technician."))])


def get_llm() -> BaseChatModel:
    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return MockNovaTechChatModel()


llm = get_llm()

# ---------------------------------------------------------------------------
# 2. State & Structured Intent Classifier
# ---------------------------------------------------------------------------


class NovaTechState(TypedDict):
    message: str
    intent: str
    reply: str


class NovaTechIntent(BaseModel):
    intent: Literal["repair_booking", "pricing_stock", "policy_faq", "other"] = Field(
        description=(
            "Classify the customer message into exactly one of: "
            "'repair_booking' if the customer wants to book, schedule, or request a repair appointment "
            "or hardware order (including mixed Telugu-English requests like 'repu laptop screen repair kavali'); "
            "'pricing_stock' if the customer asks about prices, cost, stock availability, or turnaround time "
            "for a gadget or repair service; "
            "'policy_faq' if the customer asks about store hours, warranty, diagnostic fees, return policy, "
            "payment options, or student discounts; "
            "'other' for greetings ('hi', 'Good morning!') or anything unrelated to NovaTech."
        )
    )


classifier = llm.with_structured_output(NovaTechIntent)

# ---------------------------------------------------------------------------
# 3. Focused Agents
# ---------------------------------------------------------------------------

FAQ_PROMPT = f"""You answer store policy and hours questions for {STORE_NAME}.
Use search_store_policies for warranty, returns, fees, and discounts, and get_store_hours for timings.
Never guess. If not found, say "I'll check with our lead technician." Stay under 50 words."""

PRICING_PROMPT = f"""You answer product pricing, stock, and repair turnaround questions for {STORE_NAME}.
Always use get_price_and_stock. Never guess numbers. Stay under 50 words."""

BOOKING_PROMPT = f"""You schedule repair appointments for {STORE_NAME}.
Use get_price_and_stock to check base cost. Before calling book_repair_order, ensure customer_name,
service_name, and appointment_day are present; ask for missing info otherwise.
After booking, confirm the details clearly. Stay under 60 words."""

policy_faq_agent = create_agent(
    model=llm,
    tools=[search_store_policies, get_store_hours],
    system_prompt=FAQ_PROMPT,
)

pricing_stock_agent = create_agent(
    model=llm,
    tools=[get_price_and_stock],
    system_prompt=PRICING_PROMPT,
)

repair_booking_agent = create_agent(
    model=llm,
    tools=[get_price_and_stock, book_repair_order],
    system_prompt=BOOKING_PROMPT,
)

# ---------------------------------------------------------------------------
# 4. LangGraph Nodes, Conditional Edges & Visualization
# ---------------------------------------------------------------------------


def classify(state: NovaTechState) -> dict:
    return {"intent": classifier.invoke(state["message"]).intent}


def _ask_agent(agent: Any, message: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": message}]})
    return str(result["messages"][-1].content)


def handle_repair_booking(state: NovaTechState) -> dict:
    return {"reply": _ask_agent(repair_booking_agent, state["message"])}


def handle_pricing_stock(state: NovaTechState) -> dict:
    return {"reply": _ask_agent(pricing_stock_agent, state["message"])}


def handle_policy_faq(state: NovaTechState) -> dict:
    return {"reply": _ask_agent(policy_faq_agent, state["message"])}


def handle_other(state: NovaTechState) -> dict:
    return {
        "reply": (
            f"Hello from {STORE_NAME}! I can help with gadget pricing & stock, "
            "repair bookings, store hours, and warranty/return policies."
        )
    }


def route(state: NovaTechState) -> str:
    return state["intent"]


builder = StateGraph(NovaTechState)
builder.add_node("classify", classify)
builder.add_node("repair_booking", handle_repair_booking)
builder.add_node("pricing_stock", handle_pricing_stock)
builder.add_node("policy_faq", handle_policy_faq)
builder.add_node("other", handle_other)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {
        "repair_booking": "repair_booking",
        "pricing_stock": "pricing_stock",
        "policy_faq": "policy_faq",
        "other": "other",
    },
)
builder.add_edge("repair_booking", END)
builder.add_edge("pricing_stock", END)
builder.add_edge("policy_faq", END)
builder.add_edge("other", END)

graph = builder.compile()


def save_graph_diagram(output_path: str = "novatech_graph.png") -> bool:
    """Render and save the LangGraph Mermaid diagram PNG."""
    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open(output_path, "wb") as f:
            f.write(png_bytes)
        print(f"[Diagram] Saved Mermaid PNG to {output_path} ({len(png_bytes)} bytes)")
        return True
    except Exception as exc:
        print(f"[Diagram] Could not render PNG via mermaid.ink: {exc}")
        return False


# ---------------------------------------------------------------------------
# 5. Branch Verification (One Sample Message per Branch)
# ---------------------------------------------------------------------------

BRANCH_TESTS = [
    ("What is your warranty policy on laptop repairs?", "policy_faq"),
    ("How much is thermal paste and deep cleaning?", "pricing_stock"),
    ("I'm Priya, book smartphone battery replacement for Friday", "repair_booking"),
    ("Good morning!", "other"),
]


def run_tests() -> None:
    print(f"Using LLM: {type(llm).__name__}")
    save_graph_diagram("novatech_graph.png")
    print("=" * 72)

    all_passed = True
    for idx, (msg, expected_branch) in enumerate(BRANCH_TESTS, 1):
        print(f"\nTest {idx}: {msg!r} (expected branch: {expected_branch})")
        routed_branch = None
        final_reply = ""
        for update in graph.stream({"message": msg}, stream_mode="updates"):
            print(f"  step -> {update}")
            if "classify" in update:
                routed_branch = update["classify"]["intent"]
            for branch_name in ("repair_booking", "pricing_stock", "policy_faq", "other"):
                if branch_name in update:
                    final_reply = update[branch_name]["reply"]

        status = "PASS" if routed_branch == expected_branch else "FAIL"
        if status == "FAIL":
            all_passed = False
        print(f"  [{status}] routed={routed_branch}, reply={final_reply}")

    print("\n" + "=" * 72)
    if not all_passed:
        raise SystemExit(1)
    print("All 4 NovaTech branch tests passed!")


if __name__ == "__main__":
    run_tests()
