from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models import ScanSession
from backend.app.schemas import AvatarOut

router = APIRouter(prefix="/api/v1/avatars", tags=["avatars"])
AVATAR_ARTIFACTS = (
    "reconstructed.glb",
    "face_texture.png",
    "landmarks.json",
    "anchors.json",
    "quality_report.json",
    "appearance.json",
)


@router.get("", response_model=list[AvatarOut])
def list_saved_avatars(db: Session = Depends(get_db)) -> list[AvatarOut]:
    sessions = db.scalars(
        select(ScanSession)
        .where(ScanSession.status == "ready")
        .order_by(ScanSession.created_at.desc())
    )
    avatars: list[AvatarOut] = []
    for session in sessions:
        run_dir = settings.storage_dir / "runs" / session.id
        if not all((run_dir / artifact).is_file() for artifact in AVATAR_ARTIFACTS):
            continue
        base_url = f"/storage/runs/{session.id}"
        avatars.append(
            AvatarOut(
                session_id=session.id,
                name=session.name,
                status=session.status,
                created_at=session.created_at,
                head_url=f"{base_url}/reconstructed.glb",
                texture_url=f"{base_url}/face_texture.png",
                landmarks_url=f"{base_url}/landmarks.json",
                anchors_url=f"{base_url}/anchors.json",
                quality_report_url=f"{base_url}/quality_report.json",
                appearance_url=f"{base_url}/appearance.json",
            )
        )
    return avatars
