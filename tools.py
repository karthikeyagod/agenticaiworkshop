import csv
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2, max_retries=3)

MENU = {
    "plum cake": 500,
    "chocolate cake": 650,
    "cupcake": 80,
}

CSV_HEADERS = ["name", "item", "qty", "date", "eggless", "total"]


def save_order(order: dict, path: str = "data/orders.csv") -> None:
    """Append an approved order row to a CSV file, writing headers if the file is new."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not file_path.exists() or file_path.stat().st_size == 0

    with file_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: order.get(field) for field in CSV_HEADERS})
