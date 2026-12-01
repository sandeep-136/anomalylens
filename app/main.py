import json
import os
import re
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import data, detect, evaluate

BASE = os.path.dirname(os.path.abspath(__file__))
COMMIT = (os.environ.get("RENDER_GIT_COMMIT") or "dev")[:7]
MAX_POINTS = 2000

app = FastAPI(title="AnomalyLens", docs_url=None, redoc_url=None)


class DetectIn(BaseModel):
    values: list[float]
    method: str = "seasonal"
    period: int = 24
    threshold: float | None = None


class TextIn(BaseModel):
    text: str


@lru_cache(maxsize=1)
def _bench():
    path = os.path.join(BASE, "bench.json")
    if os.path.exists(path):          # written at build time by `python -m app.evaluate`
        with open(path) as fh:
            return json.load(fh)
    return evaluate.run()


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {"ok": True, "commit": COMMIT}


@app.get("/api/config")
def config():
    return {"scenarios": {k: v["name"] for k, v in data.SCENARIOS.items()},
            "methods": detect.METHODS, "thresholds": detect.THRESHOLDS}


@app.get("/api/series")
def series(scenario: str = "latency", seed: int = 1):
    if scenario not in data.SCENARIOS:
        raise HTTPException(400, "Unknown scenario.")
    return data.generate(scenario, max(1, min(int(seed), 9999)))


@app.post("/api/detect")
def run_detect(b: DetectIn):
    if b.method not in detect.METHODS:
        raise HTTPException(400, "Unknown method.")
    if len(b.values) > MAX_POINTS:
        raise HTTPException(400, f"Use at most {MAX_POINTS} points.")
    if len(b.values) < detect.MIN_POINTS:
        raise HTTPException(400, f"Need at least {detect.MIN_POINTS} numbers.")
    if not 0 <= b.period <= 200:
        raise HTTPException(400, "Period must be between 0 and 200.")
    try:
        return detect.detect(b.values, b.method, b.period, b.threshold)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/parse")
def parse(t: TextIn):
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", t.text or "")
    vals = [float(n) for n in nums][:MAX_POINTS]
    if len(vals) < detect.MIN_POINTS:
        raise HTTPException(400, f"Found {len(vals)} numbers. Need at least {detect.MIN_POINTS}.")
    return {"values": vals}


@app.get("/api/benchmark")
def benchmark():
    return _bench()


app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))
