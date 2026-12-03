import csv
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2, max_retries=3)

SERVICES_MENU = {
    "laptop screen replacement": 4000,
    "thermal repaste and deep cleaning": 1200,
    "mechanical keyboard": 4500,
    "wireless gaming mouse": 2800,
    "usb-c docking station": 3499,
    "1tb nvme ssd": 6200,
}

EXPRESS_SURCHARGE = 500
CSV_HEADERS = [
    "customer_name",
    "service_or_item",
    "qty",
    "scheduled_date",
    "express",
    "total",
]
DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "data" / "bookings.csv"


def calculate_total(service_or_item: str, qty: int, express: bool = False) -> int:
    """Compute total INR price for a NovaTech gadget order or repair booking."""
    base = SERVICES_MENU[service_or_item] * qty
    return base + (EXPRESS_SURCHARGE * qty if express else 0)


def save_booking(booking: dict, path: str | Path = DEFAULT_CSV_PATH) -> None:
    """Append an approved NovaTech booking/order to CSV, writing headers if new."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not file_path.exists() or file_path.stat().st_size == 0

    with file_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: booking.get(field) for field in CSV_HEADERS})
