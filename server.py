import asyncio
import csv
import hashlib
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine_v2 import EdgeUnitRRFRetriever, OfflineTutorV2, load_chunks

APP_DIR = Path(__file__).parent
STATIC_DIR = APP_DIR / "static"
TELEMETRY_CSV = APP_DIR / "telemetry_log.csv"

# Load corpus + build in-memory sub-4 GB index once on boot
CHUNKS = load_chunks()
RETRIEVER = EdgeUnitRRFRetriever(CHUNKS)
TUTOR = OfflineTutorV2(
    RETRIEVER,
    llm_url=os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1/chat/completions"),
)

# Bounded 1+9 FIFO Queue (Section 3.6): 1 active LLM worker + max 9 waiting, 1 per session
LLM_SEMAPHORE = asyncio.Semaphore(1)
QUEUE_LOCK = asyncio.Lock()
ACTIVE_SESSIONS: set = set()
WAITING_COUNT = 0
MAX_WAITING = 9

CSV_HEADERS = [
    "timestamp_utc", "session_hash", "delivery_mode", "subject", "routed_group",
    "confidence", "abstained", "numeric_intent", "calc_used", "retrieval_ms", "total_ms",
]


def log_telemetry_row(row: List[Any]) -> None:
    exists = TELEMETRY_CSV.exists()
    with TELEMETRY_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(CSV_HEADERS)
        writer.writerow(row)


def anonymize_session(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12]


app = FastAPI(title="Ethiopia Offline Science Tutor v2")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)
    subject: Optional[str] = "All"
    session_id: str = "anon"
    use_llm: bool = True


class OfflineEvent(BaseModel):
    timestamp_utc: str
    session_id: str
    subject: str
    routed_group: str
    confidence: float
    abstained: bool
    numeric_intent: bool
    calc_used: bool
    retrieval_ms: float


class TelemetrySyncRequest(BaseModel):
    events: List[OfflineEvent]


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "chunks_loaded": len(CHUNKS),
        "subjects": sorted(set(c["subject"] for c in CHUNKS)),
        "queue_waiting": WAITING_COUNT,
        "queue_capacity": MAX_WAITING,
    }


@app.get("/api/offline-bundle")
async def offline_bundle() -> Dict[str, Any]:
    """Exports the geometry-repaired curriculum pack for phone IndexedDB Airplane-Mode caching."""
    return {
        "version": "2.0.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "tau": RETRIEVER.tau if len(CHUNKS) >= 100 else 0.16,
        "count": len(CHUNKS),
        "chunks": CHUNKS,
    }


@app.post("/api/ask")
async def ask(req: AskRequest) -> Dict[str, Any]:
    global WAITING_COUNT

    # Fast retrieval-only mode bypasses the LLM queue completely (<30 ms concurrent)
    if not req.use_llm:
        res = await TUTOR.answer(req.query, subject=req.subject, use_llm=False)
        log_telemetry_row([
            datetime.now(timezone.utc).isoformat(),
            anonymize_session(req.session_id),
            res["mode"],
            req.subject or "All",
            res["metrics"]["routed_group"],
            res["metrics"]["confidence"],
            res["abstained"],
            res["numeric_intent"],
            False,
            res["metrics"]["retrieval_ms"],
            res["metrics"]["total_ms"],
        ])
        return res

    # Admission control for generative LLM queue (1 active + 9 waiting)
    async with QUEUE_LOCK:
        if req.session_id in ACTIVE_SESSIONS:
            raise HTTPException(status_code=429, detail="You already have an active question in queue.")
        if WAITING_COUNT >= MAX_WAITING:
            raise HTTPException(
                status_code=503,
                detail="Classroom AI queue full (10/10). Switch to Instant Textbook mode for sub-30 ms answers.",
            )
        ACTIVE_SESSIONS.add(req.session_id)
        WAITING_COUNT += 1

    try:
        async with LLM_SEMAPHORE:
            async with QUEUE_LOCK:
                WAITING_COUNT = max(0, WAITING_COUNT - 1)
            res = await TUTOR.answer(req.query, subject=req.subject, use_llm=True)
    finally:
        async with QUEUE_LOCK:
            ACTIVE_SESSIONS.discard(req.session_id)

    log_telemetry_row([
        datetime.now(timezone.utc).isoformat(),
        anonymize_session(req.session_id),
        res["mode"],
        req.subject or "All",
        res["metrics"]["routed_group"],
        res["metrics"]["confidence"],
        res["abstained"],
        res["numeric_intent"],
        res["calc_value"] is not None,
        res["metrics"]["retrieval_ms"],
        res["metrics"]["total_ms"],
    ])
    return res


@app.post("/api/sync-telemetry")
async def sync_telemetry(payload: TelemetrySyncRequest) -> Dict[str, Any]:
    """Receives batched anonymous logs from phones that studied in Airplane Mode."""
    for ev in payload.events:
        log_telemetry_row([
            ev.timestamp_utc,
            anonymize_session(ev.session_id),
            "airplane_pwa",
            ev.subject,
            ev.routed_group,
            ev.confidence,
            ev.abstained,
            ev.numeric_intent,
            ev.calc_used,
            ev.retrieval_ms,
            ev.retrieval_ms,
        ])
    return {"synced": len(payload.events)}


@app.get("/api/stats")
async def stats() -> Dict[str, Any]:
    """Auditable field impact metrics for teacher review and application updates."""
    if not TELEMETRY_CSV.exists():
        return {"total_queries": 0, "unique_devices": 0, "airplane_queries": 0, "median_retrieval_ms": 0}
    sessions = set()
    total = 0
    airplane = 0
    latencies = []
    with TELEMETRY_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            sessions.add(row["session_hash"])
            if row["delivery_mode"] == "airplane_pwa":
                airplane += 1
            try:
                latencies.append(float(row["retrieval_ms"]))
            except ValueError:
                pass
    latencies.sort()
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    return {
        "total_queries": total,
        "unique_devices": len(sessions),
        "airplane_queries": airplane,
        "median_retrieval_ms": round(p50, 2),
    }


@app.get("/sw.js")
async def service_worker() -> FileResponse:
    return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")


@app.get("/manifest.json")
async def manifest() -> FileResponse:
    return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
