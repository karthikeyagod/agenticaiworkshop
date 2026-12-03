import uuid

from langgraph.types import Command
from pydantic import ValidationError

from graph import graph


def main() -> None:
    """Run the Sweet Crumbs Home Bakery HITL order-approval terminal loop."""
    print("Welcome to Sweet Crumbs Home Bakery! Type 'quit' to exit.")
    while True:
        msg = input("\nCustomer: ").strip()
        if not msg:
            continue
        if msg.lower() == "quit":
            print("Goodbye!")
            break

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}

        try:
            result = graph.invoke({"message": msg}, config)
        except ValidationError:
            print(
                "Bot: Sorry, I couldn't process that order. Please include your name, "
                "a valid menu item (plum cake, chocolate cake, or cupcake), quantity (>= 1), "
                "pickup date, and whether you'd like it eggless."
            )
            continue
        except Exception as exc:
            print(f"Bot: Sorry, something went wrong while processing your order ({exc}).")
            continue

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            order = payload["order"]
            print("\n--- Order Summary for Owner Approval ---")
            print(f"Name    : {order['name']}")
            print(f"Qty     : {order['qty']}")
            print(f"Item    : {order['item']}")
            print(f"Date    : {order['date']}")
            print(f"Eggless : {order['eggless']}")
            print(f"Total   : Rs {order['total']}")
            answer = input("yes / no: ").strip()
            result = graph.invoke(Command(resume=answer), config)

        print(f"Bot: {result['reply']}")


if __name__ == "__main__":
    main()
