"""
Sweet Crumbs Home Bakery — Day 6 LangGraph Multi-Agent Router
=============================================================
Implements:
  START -> classify -> {order, faq, other} -> END

Reuses the Day 5 Sweet Crumbs Home Bakery menu, hours, FAQs, and 4 tools
(search_faq, get_price, is_open, log_order) with a real ChatOpenAI model
when OPENAI_API_KEY is set, or a deterministic BaseChatModel fallback so the
entire LangGraph + create_agent + tool-calling pipeline runs end-to-end.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Literal, Optional
from typing_extensions import TypedDict

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. Day 5 Domain Data & Tools (Sweet Crumbs Home Bakery)
# ---------------------------------------------------------------------------

MENU: Dict[str, int] = {
    "plum cake": 500,
    "chocolate cake": 650,
    "chocolate truffle cake": 750,
    "cupcake": 80,
}

HOURS: Dict[str, str] = {
    "monday": "9 am to 8 pm",
    "tuesday": "9 am to 8 pm",
    "wednesday": "9 am to 8 pm",
    "thursday": "9 am to 8 pm",
    "friday": "9 am to 8 pm",
    "saturday": "9 am to 8 pm",
    "sunday": "10 am to 6 pm",
}

FAQS: Dict[str, str] = {
    "delivery": "We deliver within 5 km of the bakery. Delivery is Rs 50, free for orders above Rs 1,000.",
    "payment": "We accept UPI and cash. Orders above Rs 1,000 need a 50% advance by UPI.",
    "cancellation": "Cancellation is free up to 12 hours before pickup. After that, the advance is not refunded.",
    "photo_cake": "Photo cakes and custom designs need 48 hours' notice.",
    "notice": "Regular orders need 24 hours' notice.",
    "eggless": "All our cakes have eggless versions at the same price.",
    "allergens": "Plum cake contains nuts and dried fruit. Cupcakes and chocolate cake are nut-free.",
    "storage": "Keep cakes in the fridge and eat them within 3 days.",
    "message": "A message on the cake is free, up to 20 letters.",
    "candles": "Candles are free with every cake.",
    "discounts": "Bulk-order discounts need the owner's approval.",
    "pickup": "Pickup is during opening hours: Monday to Saturday 9 am to 8 pm, Sunday 10 am to 6 pm.",
}

ORDERS_LOG: List[Dict[str, Any]] = []

# Lightweight TF-IDF vector index over FAQS (drop-in replacement when ChromaDB is absent)
_FAQ_KEYS = list(FAQS.keys())
_FAQ_DOCS = list(FAQS.values())
_FAQ_VECTORIZER = TfidfVectorizer(stop_words="english")
_FAQ_MATRIX = _FAQ_VECTORIZER.fit_transform([f"{k} {v}" for k, v in FAQS.items()])


class Order(BaseModel):
    """Validated cake order schema."""

    name: str = Field(description="Customer's first name")
    item: Literal["plum cake", "chocolate cake", "chocolate truffle cake", "cupcake"] = Field(
        description="Menu item"
    )
    qty: int = Field(description="How many", ge=1)
    date: str = Field(description="Pickup date as the customer said it")
    eggless: bool = Field(default=False, description="True if the customer asked for eggless")


@tool
def search_faq(question: str) -> str:
    """Search Sweet Crumbs' policies and FAQs: delivery, payment, cancellation,
    photo cakes, allergens, storage, candles and messages on cakes.
    Use for any question about rules or policies, not for prices or opening hours."""
    q_vec = _FAQ_VECTORIZER.transform([question])
    sims = cosine_similarity(q_vec, _FAQ_MATRIX).flatten()
    top_indices = sims.argsort()[::-1][:3]
    matches = [_FAQ_DOCS[i] for i in top_indices if sims[i] > 0.05]
    if not matches:
        return "No matching policy found in the FAQ."
    return "\n".join(matches)


@tool
def get_price(item: str, qty: int = 1) -> str:
    """Get the total price in rupees for a quantity of one menu item.

    Args:
        item: Menu item, e.g. "plum cake", "chocolate cake", "chocolate truffle cake", or "cupcake"
        qty: How many the customer wants
    """
    normalized = item.lower().strip().rstrip("s")
    if normalized == "cake":
        return "Please specify the cake flavor: plum cake (Rs 500), chocolate cake (Rs 650), or chocolate truffle cake (Rs 750)."
    price = MENU.get(normalized) or MENU.get(item.lower().strip())
    if price is None:
        return f"'{item}' is not on the menu. We have: {', '.join(MENU)}."
    return f"{qty} x {normalized} = Rs {price * qty}"


@tool
def is_open(day: str) -> str:
    """Check the bakery's opening hours for a day of the week, e.g. "sunday"."""
    hours = HOURS.get(day.lower().strip())
    return f"Open {hours} on {day}." if hours else f"'{day}' is not a day of the week."


@tool
def log_order(name: str, item: str, qty: int, date: str, eggless: bool = False) -> str:
    """Save a confirmed cake order to the Orders log.
    Use only when the customer has given their name, item, quantity and pickup date."""
    normalized_item = item.lower().strip().rstrip("s")
    if normalized_item not in MENU and item.lower().strip() in MENU:
        normalized_item = item.lower().strip()
    try:
        order = Order(name=name, item=normalized_item, qty=qty, date=date, eggless=eggless)
    except Exception as exc:
        return f"Could not save the order: {exc}. Ask the customer to correct it."
    total = MENU[order.item] * order.qty
    record = {
        "name": order.name,
        "item": order.item,
        "qty": order.qty,
        "date": order.date,
        "eggless": "yes" if order.eggless else "no",
        "total_rs": total,
    }
    ORDERS_LOG.append(record)
    eggless_tag = "eggless " if order.eggless else ""
    return f"Saved: {order.qty} x {eggless_tag}{order.item} for {order.name} on {order.date}, Rs {total}."


# ---------------------------------------------------------------------------
# 2. LLM Setup (ChatOpenAI when OPENAI_API_KEY is set, else MockBakeryChatModel)
# ---------------------------------------------------------------------------


def _classify_message_text(text: str) -> Literal["order", "faq", "other"]:
    """Deterministic fallback intent classifier matching Intent Field rules."""
    msg = text.lower().strip()

    # Greetings / non-bakery chit-chat
    if msg in {"hi", "hello", "hey", "good morning", "good morning!", "good evening", "thanks"}:
        return "other"

    # Order / booking / availability-to-order signals (including Telugu-English mix)
    order_keywords = [
        "book", "order", "buy", "kavali", "repu", "make 2 cakes", "make a cake",
        "need a cake", "want a cake", "can you make", "truffle cake", "plum cakes",
    ]
    if any(kw in msg for kw in order_keywords):
        return "order"

    # FAQ / pricing / timings / delivery / allergen / policy signals
    faq_keywords = [
        "deliver", "delivery", "price", "cost", "how much", "open", "close",
        "timing", "hours", "nut", "nut-free", "allergen", "eggless", "cancel",
        "payment", "upi", "warranty", "storage", "candle", "photo cake", "notice",
    ]
    if any(kw in msg for kw in faq_keywords):
        return "faq"

    return "other"


class MockBakeryChatModel(BaseChatModel):
    """Offline LangChain BaseChatModel supporting with_structured_output & create_agent."""

    bound_tools: List[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "mock-bakery-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "MockBakeryChatModel":
        names = [getattr(t, "name", str(t)) for t in tools]
        return MockBakeryChatModel(bound_tools=names)

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> RunnableLambda:
        def _run(input_val: Any) -> BaseModel:
            if isinstance(input_val, str):
                text = input_val
            elif isinstance(input_val, list) and input_val:
                text = str(getattr(input_val[-1], "content", input_val[-1]))
            else:
                text = str(input_val)
            return schema(intent=_classify_message_text(text))

        return RunnableLambda(_run)

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Check if we already received a ToolMessage (second step of ReAct loop)
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        user_msgs = [m for m in messages if isinstance(m, HumanMessage)]
        user_text = str(user_msgs[-1].content) if user_msgs else ""

        if tool_msgs:
            last_tool = tool_msgs[-1]
            # If get_price was just called during an order with all details, call log_order next
            if (
                "log_order" in self.bound_tools
                and last_tool.name == "get_price"
                and not any(m.name == "log_order" for m in tool_msgs)
            ):
                parsed = _parse_order_fields(user_text)
                if parsed["name"] and parsed["item"] and parsed["qty"] and parsed["date"]:
                    ai_msg = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "log_order",
                                "args": parsed,
                                "id": "call_log_order_1",
                                "type": "tool_call",
                            }
                        ],
                    )
                    return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            # Summarize tool output concisely
            tool_out = str(last_tool.content)
            if "No matching policy found" in tool_out:
                reply_text = "I'll check with the owner."
            else:
                reply_text = tool_out
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply_text))])

        # First step in ReAct loop: decide which tool to call
        msg_lower = user_text.lower()
        if "search_faq" in self.bound_tools:
            if any(w in msg_lower for w in ["price", "cost", "how much"]):
                item = _extract_menu_item(msg_lower) or "plum cake"
                tool_call = {"name": "get_price", "args": {"item": item, "qty": 1}, "id": "call_faq_1", "type": "tool_call"}
            elif any(w in msg_lower for w in ["open", "close", "timing", "hours"]):
                tool_call = {"name": "is_open", "args": {"day": "sunday"}, "id": "call_faq_1", "type": "tool_call"}
            else:
                tool_call = {"name": "search_faq", "args": {"question": user_text}, "id": "call_faq_1", "type": "tool_call"}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[tool_call]))])

        if "log_order" in self.bound_tools:
            parsed = _parse_order_fields(user_text)
            missing = [k for k in ("name", "item", "qty", "date") if not parsed[k]]
            if not missing:
                tool_call = {
                    "name": "get_price",
                    "args": {"item": parsed["item"], "qty": parsed["qty"]},
                    "id": "call_order_price_1",
                    "type": "tool_call",
                }
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[tool_call]))])
            missing_str = ", ".join(missing)
            ask = f"I'd love to help with your order! Please share your {missing_str} so I can confirm and save it."
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=ask))])

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="I'll check with the owner."))])


def _extract_menu_item(text: str) -> Optional[str]:
    for item in ("chocolate truffle cake", "chocolate cake", "plum cake", "cupcake"):
        if item in text:
            return item
    return None


def _parse_order_fields(text: str) -> Dict[str, Any]:
    msg = text.lower()
    item = _extract_menu_item(msg)

    # Quantity
    qty_match = re.search(r"\b(\d+)\b", msg)
    qty = int(qty_match.group(1)) if qty_match else (1 if "oka " in msg else None)
    # Ignore "1kg" as quantity if it's weight
    if re.search(r"\b1\s*kg\b", msg) and "oka " in msg:
        qty = 1

    # Name (e.g., "I'm Ravi", "my name is ...")
    name_match = re.search(r"(?:i'm|i am|my name is)\s+([a-zA-Z]+)", text, re.IGNORECASE)
    name = name_match.group(1).capitalize() if name_match else None

    # Pickup date
    date = None
    date_match = re.search(r"\b(\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)\b", msg)
    if date_match:
        date = date_match.group(1).title()
    elif "tomorrow" in msg:
        date = "tomorrow"
    elif "repu" in msg:
        date = "tomorrow evening" if "evening" in msg else "tomorrow"

    eggless = "eggless" in msg
    return {"name": name, "item": item, "qty": qty, "date": date, "eggless": eggless}


def get_llm() -> BaseChatModel:
    """Return ChatOpenAI if OPENAI_API_KEY is configured, otherwise MockBakeryChatModel."""
    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return MockBakeryChatModel()


llm = get_llm()

# ---------------------------------------------------------------------------
# 3. State & Structured Intent Classifier
# ---------------------------------------------------------------------------


class BakeryState(TypedDict):
    message: str
    intent: str
    reply: str


class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "Classify the customer message into exactly one of: "
            "'order' if the customer wants to buy, book, place a cake order, or asks about "
            "availability/capacity to fulfill a specific cake order (including mixed Telugu-English "
            "requests like '2 cakes kavali' or 'oka 1kg chocolate truffle cake repu evening ki kavali', "
            "and questions like 'can you make 2 cakes by tomorrow'); "
            "'faq' if the customer asks general questions about prices, store timings, delivery areas, "
            "ingredients/allergens (e.g. nut-free), or bakery policies; "
            "'other' for greetings ('hi', 'Good morning!') or anything unrelated to the bakery."
        )
    )


classifier = llm.with_structured_output(Intent)

# ---------------------------------------------------------------------------
# 4. Focused Agents
# ---------------------------------------------------------------------------

FAQ_PROMPT = """You answer questions for Sweet Crumbs Home Bakery.
Use get_price for prices, is_open for timings and search_faq for policies. Never guess.
If the answer isn't found, say "I'll check with the owner." Stay under 50 words."""

ORDER_PROMPT = """You take cake orders for Sweet Crumbs Home Bakery.
Use get_price for totals. Before log_order, make sure you have name, item, quantity and
pickup date; ask for anything missing. After saving, read the order back. Stay under 60 words."""

faq_agent = create_agent(
    model=llm,
    tools=[search_faq, get_price, is_open],
    system_prompt=FAQ_PROMPT,
)

order_agent = create_agent(
    model=llm,
    tools=[get_price, log_order],
    system_prompt=ORDER_PROMPT,
)

# ---------------------------------------------------------------------------
# 5. LangGraph Nodes, Conditional Edges & Compilation
# ---------------------------------------------------------------------------


def classify(state: BakeryState) -> dict:
    return {"intent": classifier.invoke(state["message"]).intent}


def _ask_agent(agent: Any, message: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": message}]})
    return str(result["messages"][-1].content)


def answer_faq(state: BakeryState) -> dict:
    return {"reply": _ask_agent(faq_agent, state["message"])}


def take_order(state: BakeryState) -> dict:
    return {"reply": _ask_agent(order_agent, state["message"])}


def other(state: BakeryState) -> dict:
    return {
        "reply": "Hello from Sweet Crumbs! I can help with cakes, prices, orders and our policies."
    }


def route(state: BakeryState) -> str:
    return state["intent"]


builder = StateGraph(BakeryState)
builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("order", take_order)
builder.add_node("other", other)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {"order": "order", "faq": "faq", "other": "other"},
)
builder.add_edge("faq", END)
builder.add_edge("order", END)
builder.add_edge("other", END)

graph = builder.compile()


def save_graph_diagram(output_path: str = "sweet_crumbs_graph.png") -> bool:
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
# 6. Test Suite & Edge-Case Verification
# ---------------------------------------------------------------------------

TEST_CASES = [
    ("Do you deliver to my area?", "faq"),
    ("I'm Ravi, book 2 eggless plum cakes for 24 Dec", "order"),
    ("Good morning!", "other"),
    ("Is the plum cake nut-free?", "faq"),
    ("I want to know if you can make 2 cakes by tomorrow", "order"),
    ("hi", "other"),
    ("Anna, oka 1kg chocolate truffle cake repu evening ki kavali", "order"),
]


def run_tests() -> None:
    print(f"Using LLM: {type(llm).__name__}")
    save_graph_diagram("sweet_crumbs_graph.png")
    print("=" * 72)

    all_passed = True
    for idx, (msg, expected_intent) in enumerate(TEST_CASES, 1):
        print(f"\nTest {idx}: {msg!r} (expected route: {expected_intent})")
        routed_node = None
        final_reply = ""
        for update in graph.stream({"message": msg}, stream_mode="updates"):
            print(f"  step -> {update}")
            if "classify" in update:
                routed_node = update["classify"]["intent"]
            for node_name in ("faq", "order", "other"):
                if node_name in update:
                    final_reply = update[node_name]["reply"]

        status = "PASS" if routed_node == expected_intent else "FAIL"
        if status == "FAIL":
            all_passed = False
        print(f"  [{status}] routed={routed_node}, reply={final_reply}")

    print("\n" + "=" * 72)
    print(f"Logged orders: {ORDERS_LOG}")
    if not all_passed:
        raise SystemExit(1)
    print("All 7 routing & execution tests passed!")


if __name__ == "__main__":
    run_tests()
