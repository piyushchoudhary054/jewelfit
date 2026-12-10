from __future__ import annotations

import json
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models import ScanSession
from backend.app.schemas import AnchorUpdateIn, SessionCreate, SessionOut
from pipeline.landmarks.ear_anchors import solve_ear_anchors

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])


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
