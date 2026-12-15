import csv
from datetime import date
from decimal import Decimal
import io
import json
import re
import socket
import sqlite3
from pathlib import Path
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field, field_validator

app = FastAPI(title="Transaction Dataset DB & Exporter")

DB_PATH = Path("transactions.db")

FIELDS = (
    "Transaction_ID",
    "Customer_Name",
    "Customer_Email",
    "Product_Name",
    "Category",
    "Quantity",
    "Unit_Price",
    "Payment_Method",
    "Transaction_Date",
)
CSV_FIELDS = FIELDS + ("Total_Price",)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    Transaction_ID TEXT NOT NULL UNIQUE,
    Customer_Name TEXT NOT NULL,
    Customer_Email TEXT NOT NULL,
    Product_Name TEXT NOT NULL,
    Category TEXT NOT NULL,
    Quantity INTEGER NOT NULL CHECK (Quantity > 0),
    Unit_Price TEXT NOT NULL,
    Payment_Method TEXT NOT NULL,
    Transaction_Date TEXT NOT NULL,
    Total_Price TEXT NOT NULL
);
"""

class TransactionIn(BaseModel):
    Transaction_ID: str = Field(min_length=1)
    Customer_Name: str = Field(min_length=1)
    Customer_Email: str = Field(min_length=1)
    Product_Name: str = Field(min_length=1)
    Category: str = Field(min_length=1)
    Quantity: int = Field(gt=0)
    Unit_Price: Decimal = Field(gt=0)
    Payment_Method: str = Field(min_length=1)
    Transaction_Date: str = Field(min_length=10, max_length=10)

    @field_validator("Transaction_ID", "Customer_Name", "Product_Name", "Category", "Payment_Method")
    @classmethod
    def non_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value cannot be empty.")
        return value

    @field_validator("Customer_Email")
    @classmethod
    def valid_customer_email(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("Customer_Email must be a valid email address.")
        return value

    @field_validator("Unit_Price")
    @classmethod
    def finite_unit_price(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("Unit_Price must be a finite number.")
        return value

    @field_validator("Transaction_Date")
    @classmethod
    def valid_transaction_date(cls, value: str) -> str:
        try:
            parsed_date = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("Transaction_Date must use YYYY-MM-DD format.") from exc
        if parsed_date.isoformat() != value:
            raise ValueError("Transaction_Date must use YYYY-MM-DD format.")
        return value


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA_SQL)


def fetch_all_records(include_id: bool = False) -> list[dict]:
    fields = ("id", *CSV_FIELDS) if include_id else CSV_FIELDS
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT {', '.join(fields)} FROM transactions ORDER BY id DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def records_to_csv(records: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/ui")


@app.get("/ui", include_in_schema=False)
def transaction_frontend():
    return FileResponse(Path(__file__).with_name("ex2.html"))


@app.get("/records")
def get_records():
    return fetch_all_records(include_id=True)


@app.post("/records", status_code=201)
def create_record(transaction: TransactionIn):
    with get_conn() as conn:
        dup = conn.execute(
            "SELECT Transaction_ID FROM transactions WHERE Transaction_ID = ?",
            (transaction.Transaction_ID,),
        ).fetchone()
        if dup:
            return JSONResponse({"error": "Duplicate Transaction_ID already exists."}, status_code=409)

        total_price = transaction.Quantity * transaction.Unit_Price
        values = [
            transaction.Transaction_ID,
            transaction.Customer_Name,
            transaction.Customer_Email,
            transaction.Product_Name,
            transaction.Category,
            transaction.Quantity,
            format(transaction.Unit_Price, "f"),
            transaction.Payment_Method,
            transaction.Transaction_Date,
            format(total_price, "f"),
        ]
        conn.execute(
            f"INSERT INTO transactions ({', '.join(CSV_FIELDS)}) VALUES ({', '.join('?' for _ in CSV_FIELDS)})",
            values,
        )
    return {"status": "created"}


@app.put("/records/{record_id}")
def update_record(record_id: int, transaction: TransactionIn):
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM transactions WHERE id = ?", (record_id,)
        ).fetchone()
        if not existing:
            return JSONResponse({"error": "Record not found."}, status_code=404)

        duplicate = conn.execute(
            "SELECT id FROM transactions WHERE Transaction_ID = ? AND id != ?",
            (transaction.Transaction_ID, record_id),
        ).fetchone()
        if duplicate:
            return JSONResponse(
                {"error": "Duplicate Transaction_ID already exists."}, status_code=409
            )

        total_price = transaction.Quantity * transaction.Unit_Price
        values = [
            transaction.Transaction_ID,
            transaction.Customer_Name,
            transaction.Customer_Email,
            transaction.Product_Name,
            transaction.Category,
            transaction.Quantity,
            format(transaction.Unit_Price, "f"),
            transaction.Payment_Method,
            transaction.Transaction_Date,
            format(total_price, "f"),
            record_id,
        ]
        conn.execute(
            f"UPDATE transactions SET {', '.join(f'{field} = ?' for field in CSV_FIELDS)} WHERE id = ?",
            values,
        )
    return {"status": "updated"}


@app.delete("/records/{record_id}")
def delete_record(record_id: int):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM transactions WHERE id = ?", (record_id,))
        if cur.rowcount == 0:
            return JSONResponse({"error": "Record not found."}, status_code=404)
    return {"status": "deleted"}


@app.get("/export/json")
def export_json():
    return Response(
        json.dumps(fetch_all_records(), indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="transactions.json"'},
    )


@app.get("/export/csv")
def export_csv():
    return Response(
        records_to_csv(fetch_all_records()),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="transactions.csv"'},
    )


if __name__ == "__main__":
    init_db()
    print(f"Transaction app: http://{get_lan_ip()}:8003/ui")
    print(f"Swagger UI:  http://{get_lan_ip()}:8003/docs")
    uvicorn.run(app, host="0.0.0.0", port=8003)
