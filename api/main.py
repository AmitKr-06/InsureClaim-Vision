"""
FastAPI service for the advisory assessment.

  GET  /api/v1/health   the service is up and the models are loaded
  GET  /api/v1/models   model identifiers and thresholds (from the contract)
  POST /api/v1/assess   stateless: upload one image, get the advisory assessment (nothing is stored)
  claims / assessments / decisions routes: see api/routes (they store everything in the database)

Startup loads the models ONCE and opens the database. If the contract or any model hash is wrong, the service refuses to start.
Every response is advisory only. A bad image sent to /assess is a normal 200 result with the outcome
invalid_image_request_new_upload; only a model or server failure returns HTTP 500.
Run it with ONE worker: each worker would load its own copy of every model.

Environment: DATABASE_URL (default: a local SQLite file), UPLOAD_DIR (default: storage/uploads)

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.db.session import init_db, make_engine, make_session_factory
from api.deps import run_pipeline
from api.routes import assessments, claims, decisions
from src.config import get_config
from src.logger import get_logger
from src.pipeline import ClaimPipeline
from src.schemas.assessment import AssessmentResponse, ErrorResponse

logger = get_logger(__name__)


# Startup: load and check every model once, open the database. If this raises, the service does not start.
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = ClaimPipeline()
    app.state.lock = Lock()
    app.state.max_bytes = get_config().policy.max_bytes
    engine = make_engine()
    init_db(engine)
    app.state.session_factory = make_session_factory(engine)
    app.state.upload_dir = Path(os.environ.get("UPLOAD_DIR", "storage/uploads"))
    logger.info("Models loaded, database ready, service ready")
    yield


app = FastAPI(title="InsureClaim Vision", version="1.0.0", lifespan=lifespan)

# --- CORS: allow the browser to call this API from anywhere during development.
#     Tighten allow_origins for production (e.g. ["https://your-domain.com"]).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(claims.router)
app.include_router(assessments.router)
app.include_router(decisions.router)


# --- Serve the frontend under /ui. Any file in frontend/ is reachable at /ui/<name>.
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="ui")


# --- Root page: a small landing page with links.
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root():
    return """
    <!DOCTYPE html><html><head><title>InsureClaim Vision</title>
    <style>body{font-family:system-ui,sans-serif;max-width:760px;margin:48px auto;padding:0 16px;color:#1a1a1a}
    h1{margin-bottom:4px}a{color:#0a66c2}code{background:#f4f4f4;padding:2px 6px;border-radius:4px}
    .card{border:1px solid #e3e3e3;border-radius:10px;padding:20px;margin:16px 0}
    .tag{display:inline-block;background:#eef4ff;color:#0a66c2;padding:2px 8px;border-radius:999px;font-size:12px}</style>
    </head><body>
      <span class="tag">backend v1.0.0</span>
      <h1>🚗 InsureClaim Vision</h1>
      <p>AI-assisted vehicle damage assessment. <b>Advisory only — adjuster review required.</b></p>

      <div class="card">
        <h3>🚀 Quick links</h3>
        <ul>
          <li><a href="/ui/">🎨 Open the web UI (dashboard)</a></li>
          <li><a href="/docs">📘 Swagger — test every endpoint</a></li>
          <li><a href="/redoc">📖 ReDoc — API reference</a></li>
          <li><a href="/api/v1/health">❤️ Health</a> &nbsp;•&nbsp; <a href="/api/v1/models">🧠 Models</a></li>
        </ul>
      </div>

      <div class="card">
        <h3>Typical flow</h3>
        <ol>
          <li><code>POST /api/v1/claims</code> → create claim → get <code>claim_id</code></li>
          <li><code>POST /api/v1/claims/{id}/images</code> → upload photo</li>
          <li><code>POST /api/v1/claims/{id}/assess</code> → run pipeline</li>
          <li><code>POST /api/v1/assessments/{id}/review</code> → adjuster decision</li>
        </ol>
      </div>
    </body></html>
    """


# Gives every request an id (or keeps the one the caller sent), returns it in a header and logs the latency.
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.request_id = (request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12])[:64]
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    logger.info("request_id=%s %s %s -> %s in %.0f ms", request.state.request_id, request.method,
                request.url.path, response.status_code, (time.perf_counter() - started) * 1000)
    return response


# Reads the upload in 1 MB pieces and stops as soon as it is larger than the limit.
async def _read_limited(file: UploadFile, max_bytes: int) -> bytes:
    data = bytearray()
    while chunk := await file.read(1024 * 1024):
        data.extend(chunk)
        if len(data) > max_bytes:
            raise HTTPException(status_code=413, detail=f"File is larger than {max_bytes // 2**20} MB")
    return bytes(data)


@app.get("/api/v1/health")
def health(request: Request):
    return {"status": "ok", "models_loaded": request.app.state.pipeline is not None}


@app.get("/api/v1/models")
def models(request: Request):
    pipeline = request.app.state.pipeline
    return {"model_versions": pipeline.versions, "device": str(pipeline.device), "contract_created": get_config().created}


@app.post("/api/v1/assess", response_model=AssessmentResponse,
          responses={413: {"description": "Upload too large"}, 500: {"model": ErrorResponse}})
async def assess(request: Request, file: UploadFile = File(...)):
    data = await _read_limited(file, request.app.state.max_bytes)
    out = await run_in_threadpool(run_pipeline, request.app, data)
    out["image"] = Path(file.filename or "upload").name[:100]

    if out["status"] == "error":
        logger.error("request_id=%s assessment failed: %s", request.state.request_id, out["message"])
        return JSONResponse(status_code=500, content=ErrorResponse.model_validate(out).model_dump(by_alias=True))

    logger.info("request_id=%s outcome=%s", request.state.request_id, out["gate"]["outcome"])
    return AssessmentResponse.model_validate(out)