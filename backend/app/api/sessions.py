from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models import ReconstructionJob, ScanSession
from backend.app.schemas import (
    AnchorUpdateIn,
    HairstyleUpdateIn,
    SessionCreate,
    SessionOut,
    SessionUploadOut,
)
from pipeline.reconstruct.face_texture import clamp_glb_texture_wrapping
from pipeline.landmarks.ear_anchors import solve_ear_anchors
from pipeline.templates.hair_builder import replace_scene_hairstyle
from backend.app.workers.runner import run_job_in_background
import trimesh

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 250 * 1024 * 1024


@router.post("", response_model=SessionOut, status_code=201)
def create_session(payload: SessionCreate, db: Session = Depends(get_db)):
    session = ScanSession(
        name=payload.name,
        source_type=payload.source_type,
        input_path=payload.input_path,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


@router.post("/upload", response_model=SessionUploadOut, status_code=201)
def upload_session(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    consent: bool = Form(...),
    name: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    if not consent:
        raise HTTPException(
            status_code=400,
            detail="Explicit consent is required before uploading personal media.",
        )

    original_name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    extension = Path(original_name).suffix.lower()
    if extension not in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Upload a supported video (MP4, MOV, AVI, MKV, WebM) or image (JPG, PNG, WebP).",
        )

    safe_name = re.sub(r"[^\w .()-]", "", (name or Path(original_name).stem)).strip(" .")
    session = ScanSession(
        name=(safe_name or "User Scan")[:120],
        source_type="video" if extension in VIDEO_EXTENSIONS else "images",
    )
    db.add(session)
    db.flush()

    sample_dir = settings.storage_dir / "samples" / session.id
    sample_dir.mkdir(parents=True, exist_ok=True)
    upload_path = sample_dir / f"{uuid.uuid4().hex}{extension}"
    total_bytes = 0
    complete = False
    try:
        with upload_path.open("wb") as saved_file:
            while chunk := file.file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded media exceeds the 250 MB limit.",
                    )
                saved_file.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded media is empty.")

        session.input_path = str(upload_path.resolve())
        job = ReconstructionJob(session_id=session.id)
        db.add(job)
        db.commit()
        db.refresh(session)
        db.refresh(job)
        complete = True
    except SQLAlchemyError:
        db.rollback()
        raise
    finally:
        if not complete:
            upload_path.unlink(missing_ok=True)
            if sample_dir.is_dir() and not any(sample_dir.iterdir()):
                sample_dir.rmdir()

    background_tasks.add_task(run_job_in_background, job.id, True)
    return {"session": session, "job": job}


@router.get("", response_model=list[SessionOut])
def list_sessions(db: Session = Depends(get_db)):
    return list(db.scalars(select(ScanSession).order_by(ScanSession.created_at.desc())))


@router.get("/{session_id}", response_model=SessionOut)
def get_session(session_id: str, db: Session = Depends(get_db)):
    session = db.get(ScanSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="ScanSession not found")
    return session


@router.get("/{session_id}/anchors")
def get_session_anchors(session_id: str, db: Session = Depends(get_db)):
    session = db.get(ScanSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="ScanSession not found")
    if not session.anchors_json_path or not Path(session.anchors_json_path).exists():
        raise HTTPException(status_code=404, detail="Anchors not generated yet")
    return json.loads(Path(session.anchors_json_path).read_text(encoding="utf-8"))


@router.get("/{session_id}/appearance")
def get_session_appearance(session_id: str, db: Session = Depends(get_db)):
    session = db.get(ScanSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="ScanSession not found")
    profile_path = settings.storage_dir / "runs" / session.id / "appearance.json"
    if not profile_path.is_file():
        raise HTTPException(status_code=404, detail="Appearance profile not generated yet")
    return json.loads(profile_path.read_text(encoding="utf-8"))


@router.post("/{session_id}/hairstyle")
def update_session_hairstyle(
    session_id: str,
    payload: HairstyleUpdateIn,
    db: Session = Depends(get_db),
):
    session = db.get(ScanSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="ScanSession not found")
    run_dir = settings.storage_dir / "runs" / session.id
    profile_path = run_dir / "appearance.json"
    mesh_path = run_dir / "reconstructed.glb"
    if not profile_path.is_file() or not mesh_path.is_file():
        raise HTTPException(status_code=409, detail="Reconstruct the session before changing hairstyle.")
    appearance = json.loads(profile_path.read_text(encoding="utf-8"))
    scene = trimesh.load(mesh_path, force="scene")
    try:
        applied = replace_scene_hairstyle(scene, payload.hairstyle, appearance)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    appearance["hairstyle_selection"] = payload.hairstyle
    appearance["applied_hair_length"] = applied
    scene.export(mesh_path)
    clamp_glb_texture_wrapping(mesh_path)
    profile_path.write_text(json.dumps(appearance, indent=2), encoding="utf-8")
    return appearance


@router.post("/{session_id}/anchors")
def update_session_anchors(
    session_id: str,
    payload: AnchorUpdateIn,
    db: Session = Depends(get_db),
):
    session = db.get(ScanSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="ScanSession not found")
    run_dir = settings.storage_dir / "runs" / session.id
    run_dir.mkdir(parents=True, exist_ok=True)
    overrides = {}
    if payload.left:
        overrides["left"] = payload.left
    if payload.right:
        overrides["right"] = payload.right
    updated = solve_ear_anchors(run_dir, manual_overrides=overrides)
    session.anchors_json_path = str(run_dir / "ear_anchors.json")
    db.commit()
    return updated
