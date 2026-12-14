import csv
from pathlib import Path
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

app = FastAPI(title="CSV Creator API")
state: dict = {"path": None, "cols": 0}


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
    headers = [h.strip() for h in payload.headers if h.strip()]
    if not headers:
        raise HTTPException(status_code=400, detail="At least one header is required.")

    filename = Path(payload.filename or "app_dataset.csv").name
    if not filename.endswith(".csv"):
        filename += ".csv"

    path = Path(filename)
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(headers)

    state["path"] = path
    state["cols"] = len(headers)
    return {"filename": filename, "headers": headers}


@app.post("/add", status_code=201)
def add_row(payload: RowPayload):
    if not state["path"]:
        raise HTTPException(status_code=400, detail="Initialize CSV first.")

    row = [v.strip() for v in payload.row]
    if len(row) != state["cols"]:
        raise HTTPException(status_code=400, detail=f"Expected {state['cols']} values.")

    with state["path"].open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)
    return {"status": "added"}


@app.get("/download")
def download_csv():
    if not state["path"] or not state["path"].exists():
        raise HTTPException(status_code=404, detail="No CSV created yet.")
    return FileResponse(state["path"].resolve(), media_type="text/csv", filename=state["path"].name)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
