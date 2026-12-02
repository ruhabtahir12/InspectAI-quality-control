import base64, os, tempfile, threading, sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from app import engine

LOCK = threading.Lock()

@asynccontextmanager
async def lifespan(_):
    engine.preload(); yield

app = FastAPI(title="InspectAI", lifespan=lifespan)

@app.get("/health")
def health(): return {"status": "ok", "products": engine.PRODUCTS}

@app.post("/inspect")
def inspect(file: UploadFile = File(...), product: str = Form(...), batch_id: str = Form("API")):
    if product not in engine.PRODUCTS:
        raise HTTPException(400, f"product must be one of {engine.PRODUCTS}")
    suffix = Path(file.filename or "x.png").suffix or ".png"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file.file.read()); path = tmp.name
    try:
        with LOCK:
            r = engine.inspect(path, product, batch_id)
            r["id"] = engine.db_save(r)
    finally:
        os.remove(path)
    hm = r.pop("heatmap", None)
    r["heatmap_b64"] = base64.b64encode(open(hm, "rb").read()).decode() if hm else None
    return r

@app.get("/items")
def items(limit: int = 50):
    engine._init_db(); con = sqlite3.connect(engine.DB); con.row_factory = sqlite3.Row
    rows = [dict(x) for x in con.execute("SELECT * FROM items ORDER BY id DESC LIMIT ?", (limit,))]
    con.close(); return rows
