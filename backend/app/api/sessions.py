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
from backend.app.models import JewelryAsset, ReconstructionJob, ScanSession
from backend.app.schemas import (
    AnchorUpdateIn,
    HairstyleUpdateIn,
    SessionCreate,
    SessionOut,
    SessionUploadOut,
    TryOnRenderIn,
    TryOnRenderOut,
)
from backend.app.services.gemini_tryon import generate_photorealistic_tryon
from pipeline.reconstruct.face_texture import clamp_glb_texture_wrapping
from pipeline.landmarks.ear_anchors import solve_ear_anchors
from pipeline.templates.hair_builder import replace_scene_hairstyle
from backend.app.workers.runner import run_job_in_background
import trimesh

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
LEGACY_GUIDED_VIEW_NAMES = ("front", "left_45", "right_45")
FULL_GUIDED_VIEW_NAMES = (
    "front",
    "left_45",
    "right_45",
    "left_profile",
    "right_profile",
    "left_ear_closeup",
    "right_ear_closeup",
    "nose_closeup",
    "neck_upper_chest",
)
MAX_UPLOAD_BYTES = 250 * 1024 * 1024


def _session_source_image(session: ScanSession) -> Path:
    source = Path(session.input_path or "")
    if source.is_file():
        return source
    if source.is_dir():
        for candidate in (
            source / "front.png",
            source / "front.jpg",
            source / "front.jpeg",
            source / "front.webp",
        ):
            if candidate.is_file():
                return candidate
        images = sorted(
            path
            for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if images:
            return images[0]
    raise HTTPException(
        status_code=409,
        detail="The session source image is missing.",
    )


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
    file: UploadFile | None = File(default=None),
    files: list[UploadFile] | None = File(default=None),
    view_names: list[str] | None = Form(default=None),
    consent: bool = Form(...),
    name: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    if not consent:
        raise HTTPException(
            status_code=400,
            detail="Explicit consent is required before uploading personal media.",
        )

    if file is not None and files:
        raise HTTPException(status_code=400, detail="Provide either `file` or `files`, not both.")
    incoming_files = [file] if file is not None else (files or [])
    if not incoming_files:
        raise HTTPException(status_code=400, detail="Choose a photo, guided image sequence, or video.")
    if len(incoming_files) not in {1, 3, 9}:
        raise HTTPException(
            status_code=400,
            detail="Capture requires one image/video, three legacy views, or nine full views.",
        )

    original_names = [
        (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        for upload in incoming_files
    ]
    extensions = [Path(filename).suffix.lower() for filename in original_names]
    if any(extension not in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS for extension in extensions):
        raise HTTPException(
            status_code=415,
            detail="Upload a supported video (MP4, MOV, AVI, MKV, WebM) or image (JPG, PNG, WebP).",
        )
    is_guided_sequence = len(incoming_files) in {3, 9}
    if is_guided_sequence and any(extension not in IMAGE_EXTENSIONS for extension in extensions):
        raise HTTPException(status_code=415, detail="Guided capture accepts three still images only.")
    expected_view_names = (
        FULL_GUIDED_VIEW_NAMES
        if len(incoming_files) == 9
        else LEGACY_GUIDED_VIEW_NAMES
    )
    selected_view_names = view_names or list(expected_view_names)
    if is_guided_sequence and (
        len(selected_view_names) != len(expected_view_names)
        or set(selected_view_names) != set(expected_view_names)
        or len(set(selected_view_names)) != len(expected_view_names)
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Guided view names must match the selected capture profile."
            ),
        )

    safe_name = re.sub(
        r"[^\w .()-]",
        "",
        (name or Path(original_names[0]).stem),
    ).strip(" .")
    session = ScanSession(
        name=(safe_name or "User Scan")[:120],
        source_type="video" if extensions[0] in VIDEO_EXTENSIONS else "images",
    )
    db.add(session)
    db.flush()

    sample_dir = settings.storage_dir / "samples" / session.id
    sample_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    total_bytes = 0
    complete = False
    try:
        for index, (upload, original_name, extension) in enumerate(
            zip(incoming_files, original_names, extensions, strict=True)
        ):
            if is_guided_sequence:
                target_name = selected_view_names[index]
            else:
                target_name = uuid.uuid4().hex
            upload_path = sample_dir / f"{target_name}{extension}"
            saved_paths.append(upload_path)
            with upload_path.open("wb") as saved_file:
                while chunk := upload.file.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="Uploaded media exceeds the 250 MB limit.",
                        )
                    saved_file.write(chunk)
        if total_bytes == 0 or any(path.stat().st_size == 0 for path in saved_paths):
            raise HTTPException(status_code=400, detail="Uploaded media is empty.")

        if is_guided_sequence:
            (sample_dir / "view_manifest.json").write_text(
                json.dumps(
                    {
                        "capture_mode": "guided_multi_view",
                        "capture_profile": (
                            "full_nine_view"
                            if len(incoming_files) == 9
                            else "legacy_three_view"
                        ),
                        "view_names": selected_view_names,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            session.input_path = str(sample_dir.resolve())
        else:
            session.input_path = str(saved_paths[0].resolve())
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
            for upload_path in saved_paths:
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
    if payload.nose:
        overrides["nose"] = payload.nose
    if payload.neck:
        overrides["neck"] = payload.neck
    updated = solve_ear_anchors(
        run_dir,
        manual_overrides=overrides,
        delete_annotations=payload.delete,
    )
    session.anchors_json_path = str(run_dir / "ear_anchors.json")
    (run_dir / "anchors.json").write_text(
        json.dumps(updated, indent=2),
        encoding="utf-8",
    )
    db.commit()
    return updated


@router.post("/{session_id}/tryon-render", response_model=TryOnRenderOut)
def render_tryon(
    session_id: str,
    payload: TryOnRenderIn,
    db: Session = Depends(get_db),
):
    session = db.get(ScanSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="ScanSession not found")
    asset = db.get(JewelryAsset, payload.jewelry_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="Jewelry asset not found")

    run_dir = settings.storage_dir / "runs" / session.id
    run_dir.mkdir(parents=True, exist_ok=True)
    source_image = _session_source_image(session)
    result = generate_photorealistic_tryon(
        session_id=session.id,
        jewelry_id=asset.id,
        jewelry_name=asset.name,
        slot=payload.slot,
        metal_finish=payload.metal_finish,
        size_scale=payload.size_scale,
        source_image_path=source_image,
        glb_path=Path(asset.glb_path),
        run_dir=run_dir,
        cloud_consent=payload.cloud_consent,
        body_template=payload.body_template,
        gemini_api_key=settings.gemini_api_key,
        gemini_image_model=settings.gemini_image_model,
        mask_center_uv=payload.mask_center_uv,
    )
    return result
