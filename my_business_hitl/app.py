import uuid

from langgraph.types import Command
from pydantic import ValidationError

from graph import graph


def main() -> None:
    """Run the NovaTech Gadgets & Repair Studio HITL approval terminal loop."""
    print("Welcome to NovaTech Gadgets & Repair Studio! Type 'quit' to exit.")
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
                "Bot: Sorry, I couldn't process that request. Please include your name, "
                "a valid service or gadget (laptop screen replacement, thermal repaste and deep cleaning, "
                "mechanical keyboard, wireless gaming mouse, usb-c docking station, or 1tb nvme ssd), "
                "quantity (>= 1), scheduled date, and whether you need express handling."
            )
            continue
        except Exception as exc:
            print(f"Bot: Sorry, something went wrong while processing your request ({exc}).")
            continue

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            booking = payload["booking"]
            print("\n--- NovaTech Request Summary for Manager Approval ---")
            print(f"Customer : {booking['customer_name']}")
            print(f"Qty      : {booking['qty']}")
            print(f"Item/Svc : {booking['service_or_item']}")
            print(f"Date     : {booking['scheduled_date']}")
            print(f"Express  : {booking['express']}")
            print(f"Total    : Rs {booking['total']}")
            answer = input("yes / no: ").strip()
            result = graph.invoke(Command(resume=answer), config)

        print(f"Bot: {result['reply']}")


if __name__ == "__main__":
    main()
