"""
Pieces shared by main.py and the route files: the database session, the actor id, and the guarded pipeline call.
"""
from fastapi import FastAPI, Header, HTTPException, Request, UploadFile


# One database session per request, closed afterwards.
def get_db(request: Request):
    with request.app.state.session_factory() as db:
        yield db


# Who is acting. STAND-IN until real login exists: the header is trusted, so anyone can claim any identity.
# Do not expose the service outside a trusted network before authentication is added.
def get_actor(x_actor_id: str = Header(..., min_length=1, max_length=64)) -> str:
    return x_actor_id.strip()


# Runs the pipeline for one image, one at a time (the models are shared).
def run_pipeline(app: FastAPI, data: bytes) -> dict:
    with app.state.lock:
        return app.state.pipeline.assess(data)


# Reads an upload in 1 MB pieces and stops as soon as it is larger than the limit (for normal "def" routes).
def read_limited(file: UploadFile, max_bytes: int) -> bytes:
    data = bytearray()
    while chunk := file.file.read(1024 * 1024):
        data.extend(chunk)
        if len(data) > max_bytes:
            raise HTTPException(status_code=413, detail=f"File is larger than {max_bytes // 2**20} MB")
    return bytes(data)