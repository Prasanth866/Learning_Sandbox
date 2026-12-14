import csv
import io
import json
import socket
import sqlite3
from pathlib import Path
from typing import Literal
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field, field_validator

app = FastAPI(title="Student Dataset DB & Exporter")

DB_PATH = Path("students.db")
CSV_PATH = Path("students.csv")
JSON_PATH = Path("students.json")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no TEXT NOT NULL UNIQUE CHECK (length(trim(roll_no)) BETWEEN 4 AND 20),
    full_name TEXT NOT NULL CHECK (length(trim(full_name)) >= 2),
    age INTEGER NOT NULL CHECK (age BETWEEN 17 AND 35),
    gender TEXT NOT NULL CHECK (gender IN ('Male', 'Female', 'Other')),
    department TEXT NOT NULL CHECK (department IN ('CSE', 'ECE', 'EEE', 'MECH', 'IT', 'AI&DS')),
    semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 8),
    cgpa REAL NOT NULL CHECK (cgpa >= 0.0 AND cgpa <= 10.0),
    attendance_pct REAL NOT NULL CHECK (attendance_pct >= 0.0 AND attendance_pct <= 100.0),
    backlogs INTEGER NOT NULL DEFAULT 0 CHECK (backlogs BETWEEN 0 AND 20),
    internships INTEGER NOT NULL DEFAULT 0 CHECK (internships BETWEEN 0 AND 10),
    email TEXT NOT NULL UNIQUE CHECK (email LIKE '%@%.%'),
    placed TEXT NOT NULL CHECK (placed IN ('Yes', 'No')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

FIELDS = (
    "roll_no", "full_name", "age", "gender", "department", "semester",
    "cgpa", "attendance_pct", "backlogs", "internships", "email", "placed",
)


class StudentIn(BaseModel):
    roll_no: str = Field(min_length=4, max_length=20)
    full_name: str = Field(min_length=2)
    age: int = Field(ge=17, le=35)
    gender: Literal["Male", "Female", "Other"]
    department: Literal["CSE", "ECE", "EEE", "MECH", "IT", "AI&DS"]
    semester: int = Field(ge=1, le=8)
    cgpa: float = Field(ge=0.0, le=10.0)
    attendance_pct: float = Field(ge=0.0, le=100.0)
    backlogs: int = Field(default=0, ge=0, le=20)
    internships: int = Field(default=0, ge=0, le=10)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    placed: Literal["Yes", "No"]

    @field_validator("roll_no")
    @classmethod
    def norm_roll(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("full_name")
    @classmethod
    def norm_name(cls, v: str) -> str:
        return v.strip()

    @field_validator("email")
    @classmethod
    def norm_email(cls, v: str) -> str:
        return v.strip().lower()


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA_SQL)


def fetch_all_records() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM students ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def records_to_csv(records: list[dict]) -> str:
    if not records:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def sync_exports() -> None:
    records = fetch_all_records()
    CSV_PATH.write_text(records_to_csv(records), encoding="utf-8")
    JSON_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/docs")


@app.get("/records")
def get_records():
    return fetch_all_records()


@app.post("/records", status_code=201)
def create_record(student: StudentIn):
    with get_conn() as conn:
        dup = conn.execute(
            "SELECT roll_no, email FROM students WHERE roll_no = ? OR lower(email) = ?",
            (student.roll_no, student.email),
        ).fetchone()
        if dup:
            field = "Roll No" if dup["roll_no"] == student.roll_no else "Email"
            return JSONResponse({"error": f"Duplicate {field} already exists."}, status_code=409)

        values = [getattr(student, f) for f in FIELDS]
        conn.execute(
            f"INSERT INTO students ({', '.join(FIELDS)}) VALUES ({', '.join('?' for _ in FIELDS)})",
            values,
        )
    sync_exports()
    return {"status": "created"}


@app.delete("/records/{record_id}")
def delete_record(record_id: int):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM students WHERE id = ?", (record_id,))
        if cur.rowcount == 0:
            return JSONResponse({"error": "Record not found."}, status_code=404)
    sync_exports()
    return {"status": "deleted"}


@app.get("/export/json")
def export_json():
    return Response(
        json.dumps(fetch_all_records(), indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="students.json"'},
    )


@app.get("/export/csv")
def export_csv():
    return Response(
        records_to_csv(fetch_all_records()),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="students.csv"'},
    )


if __name__ == "__main__":
    init_db()
    print(f"Network URL: http://{get_lan_ip()}:8000")
    print(f"Swagger UI:  http://{get_lan_ip()}:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
