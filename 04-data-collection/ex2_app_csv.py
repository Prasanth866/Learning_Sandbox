import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

app = FastAPI(title="CSV Creator API")
headers = [
    "Transaction_ID",
    "Customer_Name",
    "Customer_Email",
    "Product_Name",
    "Category",
    "Quantity",
    "Unit_Price",
    "Payment_Method",
    "Transaction_Date",
    "Total_Price",
]
state: dict = {"path": None, "cols": len(headers) - 1, "transaction_ids": set()}


class InitPayload(BaseModel):
    filename: str = "app_dataset.csv"
    headers: list[str]


class RowPayload(BaseModel):
    row: list[str]


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/exp2")


@app.get("/exp1", include_in_schema=False)
def exp1_frontend():
    return FileResponse(Path(__file__).with_name("ex1.html"))


@app.get("/exp2", include_in_schema=False)
def exp2_frontend():
    return FileResponse(Path(__file__).with_name("ex2.html"))


@app.post("/init", status_code=201)
def init_csv(payload: InitPayload):
    if [header.strip() for header in payload.headers] != headers:
        raise HTTPException(status_code=400, detail=f"Headers must be: {', '.join(headers)}.")

    filename = Path(payload.filename or "app_dataset.csv").name
    if not filename.endswith(".csv"):
        filename += ".csv"

    path = Path(filename)
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(headers)

    state["path"] = path
    state["cols"] = len(headers) - 1
    state["transaction_ids"] = set()
    return {"filename": filename, "headers": headers}


@app.get("/records")
def get_records():
    if not state["path"] or not state["path"].exists():
        return []

    with state["path"].open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.post("/add", status_code=201)
def add_row(payload: RowPayload):
    if not state["path"]:
        raise HTTPException(status_code=400, detail="Initialize CSV first.")

    row = [v.strip() for v in payload.row]
    if len(row) != state["cols"]:
        raise HTTPException(status_code=400, detail=f"Expected {state['cols']} values.")
    if any(not value for value in row):
        raise HTTPException(status_code=400, detail="Values cannot be empty.")
    if row[0] in state["transaction_ids"]:
        raise HTTPException(status_code=400, detail="Transaction_ID must be unique.")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", row[2]):
        raise HTTPException(status_code=400, detail="Customer_Email must be a valid email address.")

    try:
        quantity = int(row[5])
    except ValueError:
        raise HTTPException(status_code=400, detail="Quantity must be a whole number greater than 0.") from None
    if quantity <= 0:
        raise HTTPException(status_code=400, detail="Quantity must be a whole number greater than 0.")

    try:
        unit_price = Decimal(row[6])
    except InvalidOperation:
        raise HTTPException(status_code=400, detail="Unit_Price must be a number greater than 0.") from None
    if not unit_price.is_finite() or unit_price <= 0:
        raise HTTPException(status_code=400, detail="Unit_Price must be a number greater than 0.")

    try:
        transaction_date = date.fromisoformat(row[8])
    except ValueError:
        raise HTTPException(status_code=400, detail="Transaction_Date must use YYYY-MM-DD format.") from None
    if transaction_date.isoformat() != row[8]:
        raise HTTPException(status_code=400, detail="Transaction_Date must use YYYY-MM-DD format.")

    row[5] = str(quantity)
    row[6] = format(unit_price, "f")
    total_price = quantity * unit_price

    with state["path"].open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row + [format(total_price, "f")])
    state["transaction_ids"].add(row[0])
    return {"status": "added"}


@app.get("/download")
def download_csv():
    if not state["path"] or not state["path"].exists():
        raise HTTPException(status_code=404, detail="No CSV created yet.")
    return FileResponse(state["path"].resolve(), media_type="text/csv", filename=state["path"].name)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
