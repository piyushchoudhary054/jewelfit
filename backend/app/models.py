from __future__ import annotations

import datetime as dt
import uuid
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class ScanSession(Base):
    __tablename__ = "scan_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="created", nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), default="synthetic", nullable=False)
    input_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    mesh_glb_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    anchors_json_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    jobs: Mapped[list["ReconstructionJob"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class ReconstructionJob(Base):
    __tablename__ = "reconstruction_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(ForeignKey("scan_sessions.id"), nullable=False)
    backend_used: Mapped[str] = mapped_column(String(32), default="neural_fallback")
    stage: Mapped[str] = mapped_column(String(32), default="queued")
    progress_pct: Mapped[int] = mapped_column(Integer, default=0)
    metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    session: Mapped["ScanSession"] = relationship(back_populates="jobs")


class JewelryAsset(Base):
    __tablename__ = "jewelry_assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)  # stud, drop, hoop, ear_cuff
    glb_path: Mapped[str] = mapped_column(Text, nullable=False)
    default_scale_mm: Mapped[float] = mapped_column(Float, default=10.0)
    anchor_target: Mapped[str] = mapped_column(String(32), default="lobe")
