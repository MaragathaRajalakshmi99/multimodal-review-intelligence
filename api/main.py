"""FastAPI backend for the Multimodal Product Review Intelligence System.

Endpoints:
    GET  /health   - is the service up and are the models loaded?
    POST /analyze  - analyse one review (text + optional photos), with an
                     optional LLM explanation.
    GET  /stats    - aggregated numbers from the review database.
    GET  /reviews  - filtered list of stored reviews (e.g. urgent ones).
    GET  /summary  - the LLM executive summary created in the notebook.
    GET  /examples - a few stored test reviews to try in the app.
    GET  /metrics  - monitoring: requests, errors, latency, confidence.

Every /analyze call is logged (time taken, model version, confidences,
errors) to logs/inference_log.jsonl for monitoring.

Run locally:  uvicorn api.main:app --port 8000
"""

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import analytics as an  # noqa: E402  (needs the src path above)
import llm_reasoning as lr  # noqa: E402
from inference import ReviewAnalyzer  # noqa: E402

MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models"))
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
DB_PATH = DATA_DIR / "review_intel.db"
SUMMARY_PATH = DATA_DIR / "executive_summary.json"
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-flash-lite-latest")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0")
LOG_PATH = Path(os.environ.get("LOG_DIR", ROOT / "logs")) / \
    "inference_log.jsonl"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("review_api")


def log_inference(record):
    """Append one monitoring record (JSON line) and write it to the log."""
    record = {"time": datetime.now(timezone.utc).isoformat(),
              "model_version": MODEL_VERSION, **record}
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    logger.info("analyze %s", json.dumps(record))


state = {"analyzer": None, "client": None, "error": None}


def load_models():
    """Load all models once when the server starts."""
    try:
        state["analyzer"] = ReviewAnalyzer(MODEL_DIR)
    except Exception as error:  # Keep the API up and report the problem.
        state["error"] = f"Model loading failed: {error}"
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        from google import genai
        state["client"] = genai.Client(api_key=key)


@asynccontextmanager
async def lifespan(_app):
    load_models()
    yield


app = FastAPI(title="Multimodal Product Review Intelligence API",
              version="1.0", lifespan=lifespan)


def _clean(records):
    """Make database rows JSON-safe (NaN -> None)."""
    frame = pd.DataFrame(records)
    return json.loads(frame.to_json(orient="records"))


@app.get("/health")
def health():
    return {"status": "ok" if state["analyzer"] else "degraded",
            "models_loaded": state["analyzer"] is not None,
            "llm_available": state["client"] is not None,
            "error": state["error"]}


@app.post("/analyze")
async def analyze(text: str = Form(""),
                  rating: int | None = Form(None),
                  explain: bool = Form(False),
                  customer_image: UploadFile | None = File(None),
                  catalog_image: UploadFile | None = File(None)):
    """Analyse one review; set explain=true for the LLM explanation."""
    if state["analyzer"] is None:
        raise HTTPException(503, state["error"] or "Models are loading.")
    if rating is not None and not 1 <= rating <= 5:
        raise HTTPException(422, "Rating must be between 1 and 5.")
    started = time.perf_counter()
    cust = await customer_image.read() if customer_image else None
    cat = await catalog_image.read() if catalog_image else None
    try:
        result = state["analyzer"].analyse(text, rating, cust, cat)
    except ValueError as error:
        log_inference({"status": "rejected", "error": str(error),
                       "latency_ms": _ms(started)})
        raise HTTPException(422, str(error))
    except Exception as error:  # Unexpected: log it, answer politely.
        log_inference({"status": "error", "error": repr(error),
                       "latency_ms": _ms(started)})
        raise HTTPException(500, "Analysis failed; the error was logged.")
    model_ms = _ms(started)

    result["llm_insight"] = None
    if explain:
        if state["client"] is None:
            result["warnings"].append(
                "LLM explanation unavailable: GEMINI_API_KEY is not set.")
        else:
            row = pd.Series({**result, "review_id": "new_review",
                             "rating": rating if rating else "unknown"})
            try:
                result["llm_insight"] = lr.explain_review(
                    state["client"], LLM_MODEL, row)
            except Exception as error:  # Predictions are still returned.
                result["warnings"].append(
                    f"LLM explanation failed ({type(error).__name__}); "
                    "model predictions are shown without it.")
    result["model_version"] = MODEL_VERSION
    result["latency_ms"] = {"models": model_ms, "total": _ms(started)}
    log_inference({
        "status": "ok", "latency_ms": result["latency_ms"]["total"],
        "model_latency_ms": model_ms, "has_photo": result["has_photo"],
        "explained": result["llm_insight"] is not None,
        "sentiment_conf": result["sentiment_conf"],
        "intent_conf": result["intent_conf"],
        "severity_conf": result["severity_conf"],
        "needs_human_review": result["needs_human_review"],
        "warnings": len(result["warnings"])})
    return result


def _ms(started):
    return round((time.perf_counter() - started) * 1000, 1)


@app.get("/metrics")
def metrics():
    """Monitoring summary of all logged /analyze requests."""
    if not LOG_PATH.exists():
        return {"requests": 0, "model_version": MODEL_VERSION}
    log = pd.read_json(LOG_PATH, lines=True)
    ok = log[log["status"] == "ok"]
    summary = {
        "model_version": MODEL_VERSION,
        "requests": int(len(log)),
        "successful": int(len(ok)),
        "rejected_inputs": int((log["status"] == "rejected").sum()),
        "errors": int((log["status"] == "error").sum()),
    }
    if len(ok):
        summary.update({
            "median_latency_ms": float(ok["latency_ms"].median()),
            "p95_latency_ms": float(ok["latency_ms"].quantile(0.95)),
            "mean_sentiment_confidence": round(
                float(ok["sentiment_conf"].mean()), 3),
            "mean_severity_confidence": round(
                float(ok["severity_conf"].mean()), 3),
            "human_review_rate": round(
                float(ok["needs_human_review"].mean()), 3),
            "photo_rate": round(float(ok["has_photo"].mean()), 3),
        })
    return summary


@app.get("/stats")
def stats():
    if not DB_PATH.exists():
        raise HTTPException(404, "Review database not found.")
    return an.aggregate_stats(an.load_from_sqlite(DB_PATH))


@app.get("/reviews")
def reviews(sentiment: str | None = None, intent: str | None = None,
            severity: str | None = None, needs_review: bool | None = None,
            has_photo: bool | None = None,
            limit: int = Query(50, ge=1, le=500)):
    """Stored reviews filtered by labels (filters are optional)."""
    if not DB_PATH.exists():
        raise HTTPException(404, "Review database not found.")
    df = an.load_from_sqlite(DB_PATH)
    filters = {"sentiment": sentiment, "intent": intent,
               "severity": severity}
    for column, value in filters.items():
        if value:
            df = df[df[column] == value]
    if needs_review is not None:
        df = df[df["needs_human_review"].astype(bool) == needs_review]
    if has_photo is not None:
        df = df[df["has_photo"].astype(bool) == has_photo]
    df = df.sort_values(["severity_conf"], ascending=False).head(limit)
    return {"count": len(df), "reviews": _clean(df)}


@app.get("/summary")
def summary():
    if not SUMMARY_PATH.exists():
        raise HTTPException(404, "Executive summary not found.")
    return json.loads(SUMMARY_PATH.read_text())


@app.get("/examples")
def examples(n: int = Query(6, ge=1, le=20)):
    """Test-set reviews (never seen in training) to try in the app."""
    if not DB_PATH.exists():
        return {"examples": []}
    df = an.load_from_sqlite(DB_PATH, where="split = 'test'")
    picks = pd.concat([df[df["severity"] == "high"].head(n // 2),
                       df[df["sentiment"] == "positive"].head(n - n // 2)])
    return {"examples": _clean(picks[["review_id", "rating",
                                      "clean_text"]])}
