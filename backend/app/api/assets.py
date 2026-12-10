from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session
import trimesh

from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models import JewelryAsset
from backend.app.schemas import AssetOut

router = APIRouter(prefix="/api/v1/assets", tags=["assets"])


def ensure_default_assets(db: Session) -> None:
    existing = db.scalar(select(JewelryAsset).limit(1))
    if existing:
        return

    assets_dir = settings.storage_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Procedural Solitaire Stud Earring (.glb, in mm)
    stud_mesh = trimesh.creation.icosphere(subdivisions=2, radius=3.5)
    stud_path = assets_dir / "solitaire_stud.glb"
    stud_mesh.export(stud_path)

    # 2. Procedural Sculpted Ear Cuff (.glb, in mm)
    cuff_mesh = trimesh.creation.torus(major_radius=7.5, minor_radius=1.6, major_sections=24, minor_sections=12)
    cuff_path = assets_dir / "sculpted_ear_cuff.glb"
    cuff_mesh.export(cuff_path)

    db.add_all([
        JewelryAsset(
            name="Solitaire Diamond Stud",
            category="stud",
            glb_path=str(stud_path),
            default_scale_mm=7.0,
            anchor_target="lobe",
        ),
        JewelryAsset(
            name="Sculpted Helix Ear Cuff",
            category="ear_cuff",
            glb_path=str(cuff_path),
            default_scale_mm=15.0,
            anchor_target="helix",
        ),
    ])
    db.commit()


@router.get("", response_model=list[AssetOut])
def list_assets(db: Session = Depends(get_db)):
    ensure_default_assets(db)
    return list(db.scalars(select(JewelryAsset)))
