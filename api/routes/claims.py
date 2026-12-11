"""
Claim endpoints:
  POST   /api/v1/claims                create a claim
  GET    /api/v1/claims                list claims (newest first)
  GET    /api/v1/claims/{id}           read a claim
  POST   /api/v1/claims/{id}/images    upload an image
An uploaded image is checked with the same validator as the pipeline. A bad image is refused (422) and nothing is stored.
The file is saved under UPLOAD_DIR/<claim_id>/<sha256>.<ext>: the name is built from the hash, never from the upload.
"""
import hashlib
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.db import crud
from api.deps import get_actor, get_db, read_limited
from api.schemas import ClaimCreate, ClaimOut, ImageOut
from src.data_ingestion.image_validator import validate_image

router = APIRouter(prefix="/api/v1/claims", tags=["claims"])

EXTENSIONS = {"JPEG": "jpg", "MPO": "jpg", "PNG": "png", "WEBP": "webp", "BMP": "bmp"}


@router.post("", response_model=ClaimOut, status_code=201)
def create_claim(body: ClaimCreate, db: Session = Depends(get_db), actor: str = Depends(get_actor)):
    try:
        return crud.create_claim(db, actor, body.claim_number, body.customer_reference, body.vehicle_details)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A claim with this claim_number already exists")


@router.get("", response_model=List[ClaimOut])
def list_claims(db: Session = Depends(get_db), limit: int = 100, offset: int = 0):
    """List claims, newest first. (Used by the dashboard.)"""
    return crud.list_claims(db, limit=min(max(limit, 1), 500), offset=max(offset, 0))


@router.get("/{claim_id}", response_model=ClaimOut)
def read_claim(claim_id: str, db: Session = Depends(get_db)):
    claim = crud.get_claim(db, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    return claim


@router.post("/{claim_id}/images", response_model=ImageOut, status_code=201)
def upload_image(claim_id: str, request: Request, file: UploadFile = File(...),
                 db: Session = Depends(get_db), actor: str = Depends(get_actor)):
    if crud.get_claim(db, claim_id) is None:
        raise HTTPException(status_code=404, detail="Claim not found")

    data = read_limited(file, request.app.state.max_bytes)
    check = validate_image(data)
    if not check.valid:
        raise HTTPException(status_code=422, detail={"reason_code": check.reason_code, "message": check.message})

    sha256 = hashlib.sha256(data).hexdigest()
    if crud.find_image(db, claim_id, sha256) is not None:
        raise HTTPException(status_code=409, detail="This image was already uploaded to this claim")

    path = Path(request.app.state.upload_dir) / claim_id / f"{sha256}.{EXTENSIONS[check.format]}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return crud.add_image(db, actor, claim_id, str(path), Path(file.filename or "upload").name[:200],
                          sha256, len(data), check.width, check.height)