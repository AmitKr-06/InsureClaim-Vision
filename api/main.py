"""
FastAPI service for the advisory assessment.

  GET  /api/v1/health   the service is up and the models are loaded
  GET  /api/v1/models   model identifiers and thresholds (from the contract)
  POST /api/v1/assess   upload one image, get the advisory assessment

The models are loaded ONCE at startup. If the contract or any model hash is wrong, the service refuses to start.
Every response is advisory only. A bad image is a normal 200 result with the outcome
invalid_image_request_new_upload; only a model or server failure returns HTTP 500.
Images go through the models one at a time (a lock), so GPU inference never runs twice at once.
Run it with ONE worker: each worker would load its own copy of every model.

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from src.config import get_config
from src.logger import get_logger
from src.pipeline import ClaimPipeline
from src.schemas.assessment import AssessmentResponse, ErrorResponse

logger = get_logger(__name__)


# Startup: load and check every model once. If this raises, the service does not start.
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = ClaimPipeline()
    app.state.lock = Lock()
    app.state.max_bytes = get_config().policy.max_bytes
    logger.info("Models loaded, service ready")
    yield


app = FastAPI(title="InsureClaim Vision", version="1.0.0", lifespan=lifespan)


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


# Runs the pipeline for one image, one at a time.
def _run_pipeline(app: FastAPI, data: bytes) -> dict:
    with app.state.lock:
        return app.state.pipeline.assess(data)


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
    out = await run_in_threadpool(_run_pipeline, request.app, data)
    out["image"] = Path(file.filename or "upload").name[:100]          # report the uploaded file name

    if out["status"] == "error":
        logger.error("request_id=%s assessment failed: %s", request.state.request_id, out["message"])
        return JSONResponse(status_code=500, content=ErrorResponse.model_validate(out).model_dump(by_alias=True))

    logger.info("request_id=%s outcome=%s", request.state.request_id, out["gate"]["outcome"])
    return AssessmentResponse.model_validate(out)