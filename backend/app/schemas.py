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


class AvatarOut(BaseModel):
    session_id: str
    name: str
    status: str
    created_at: dt.datetime
    head_url: str
    texture_url: str
    landmarks_url: str
    anchors_url: str
    quality_report_url: str
    appearance_url: str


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
    nose: dict | None = None
    neck: dict | None = None
    delete: dict | None = None


class HairstyleUpdateIn(BaseModel):
    hairstyle: str = Field(..., pattern="^(auto|short|long)$")


class TryOnRenderIn(BaseModel):
    jewelry_id: str = Field(..., min_length=1)
    slot: str = Field(..., min_length=1)
    metal_finish: str = Field(default="yellow_gold", min_length=1)
    size_scale: float = Field(default=1.0, ge=0.55, le=1.85)
    cloud_consent: bool = False
    body_template: str = Field(default="male", pattern="^(male|female)$")
    mask_center_uv: tuple[float, float] | None = None


class TryOnRenderOut(BaseModel):
    status: str
    cache_hit: bool
    image_url: str | None
    fallback: bool
    fallback_reason: str | None
    studio_before_url: str | None = None
    studio_after_url: str | None = None
    body_template: str | None = None
    mask_url: str | None = None
    jewel_ref_url: str | None = None
    head_pose: dict | None = None
    mask_meta: dict | None = None
    model: str | None = None
