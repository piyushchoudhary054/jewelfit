from __future__ import annotations

import datetime as dt
from pydantic import BaseModel, Field


class SessionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    source_type: str = Field(default="synthetic", pattern="^(synthetic|video|images)$")
    input_path: str | None = None


class SessionOut(BaseModel):
    id: str
    name: str
    status: str
    source_type: str
    input_path: str | None
    mesh_glb_path: str | None
    anchors_json_path: str | None
    created_at: dt.datetime

    model_config = {"from_attributes": True}


class JobCreate(BaseModel):
    prefer_colmap: bool = True
    run_sync: bool = True


class JobOut(BaseModel):
    id: str
    session_id: str
    backend_used: str
    stage: str
    progress_pct: int
    metrics_json: str | None
    error_message: str | None
    started_at: dt.datetime
    finished_at: dt.datetime | None

    model_config = {"from_attributes": True}


class SessionUploadOut(BaseModel):
    session: SessionOut
    job: JobOut


class AssetOut(BaseModel):
    id: str
    name: str
    category: str
    glb_path: str
    glb_url: str
    default_scale_mm: float
    anchor_target: str

    model_config = {"from_attributes": True}


class AnchorUpdateIn(BaseModel):
    left: dict | None = None
    right: dict | None = None


class HairstyleUpdateIn(BaseModel):
    hairstyle: str = Field(..., pattern="^(auto|short|long)$")
