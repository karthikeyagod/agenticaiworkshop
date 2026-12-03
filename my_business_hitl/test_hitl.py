"""Quick verification script for NovaTech Gadgets & Repair Studio HITL paths."""

import csv
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

from langgraph.types import Command

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import graph as novatech_graph  # noqa: E402
from tools import DEFAULT_CSV_PATH  # noqa: E402


def run_tests() -> None:
    existed_before = DEFAULT_CSV_PATH.exists()
    original_bytes = DEFAULT_CSV_PATH.read_bytes() if existed_before else None

    try:
        if DEFAULT_CSV_PATH.exists():
            DEFAULT_CSV_PATH.unlink()

        # 1. Approval ("yes") path
        approved_req = novatech_graph.ServiceRequest(
            customer_name="Kiran",
            service_or_item="laptop screen replacement",
            qty=1,
            scheduled_date="tomorrow",
            express=True,
        )
        with patch.object(novatech_graph, "extractor") as mock_extractor:
            mock_extractor.invoke.return_value = approved_req
            cfg_yes = {"configurable": {"thread_id": str(uuid.uuid4())}}
            res_interrupt = novatech_graph.graph.invoke(
                {"message": "Hi, I'm Kiran. Need express laptop screen replacement tomorrow."},
                cfg_yes,
            )
            assert "__interrupt__" in res_interrupt, "Expected manager approval interrupt"
            assert res_interrupt["__interrupt__"][0].value["booking"]["total"] == 4500

            res_yes = novatech_graph.graph.invoke(Command(resume="yes"), cfg_yes)
            assert (
                res_yes["reply"]
                == "Confirmed, Kiran! 1 x laptop screen replacement (Express) for tomorrow, Rs 4500."
            ), f"Unexpected confirmation reply: {res_yes['reply']}"

        assert DEFAULT_CSV_PATH.exists(), "Expected bookings.csv to be created"
        with DEFAULT_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows == [
            ["customer_name", "service_or_item", "qty", "scheduled_date", "express", "total"],
            ["Kiran", "laptop screen replacement", "1", "tomorrow", "True", "4500"],
        ], f"Unexpected CSV rows: {rows}"
        print("PASS [yes]: Approved request confirmed and saved to data/bookings.csv")

        # 2. Decline ("no") path
        csv_snapshot = DEFAULT_CSV_PATH.read_text(encoding="utf-8")
        declined_req = novatech_graph.ServiceRequest(
            customer_name="Meera",
            service_or_item="mechanical keyboard",
            qty=2,
            scheduled_date="Saturday",
            express=False,
        )
        with patch.object(novatech_graph, "extractor") as mock_extractor:
            mock_extractor.invoke.return_value = declined_req
            cfg_no = {"configurable": {"thread_id": str(uuid.uuid4())}}
            res_interrupt = novatech_graph.graph.invoke(
                {"message": "Meera here, 2 mechanical keyboards for Saturday."},
                cfg_no,
            )
            assert "__interrupt__" in res_interrupt, "Expected manager approval interrupt"

            res_no = novatech_graph.graph.invoke(Command(resume="no"), cfg_no)
            assert (
                res_no["reply"]
                == "Sorry, we can't confirm this NovaTech request right now. Our technician will contact you shortly."
            ), f"Unexpected decline reply: {res_no['reply']}"

        assert (
            DEFAULT_CSV_PATH.read_text(encoding="utf-8") == csv_snapshot
        ), "bookings.csv should not be modified when declined"
        print("PASS [no]: Declined request returned decline message without modifying data/bookings.csv")
    finally:
        if existed_before and original_bytes is not None:
            DEFAULT_CSV_PATH.write_bytes(original_bytes)
        elif DEFAULT_CSV_PATH.exists():
            DEFAULT_CSV_PATH.unlink()
            if DEFAULT_CSV_PATH.parent.exists() and not any(DEFAULT_CSV_PATH.parent.iterdir()):
                DEFAULT_CSV_PATH.parent.rmdir()


if __name__ == "__main__":
    run_tests()
