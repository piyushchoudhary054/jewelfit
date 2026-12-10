from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
import trimesh

from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models import JewelryAsset
from backend.app.schemas import AssetOut

router = APIRouter(prefix="/api/v1/assets", tags=["assets"])

DEFAULT_ASSETS = (
    ("Solitaire Diamond Stud", "stud", "solitaire_stud.glb", 7.0, "lobe"),
    ("Sculpted Helix Ear Cuff", "ear_cuff", "sculpted_ear_cuff.glb", 15.0, "helix"),
    ("Classic Hoop Earring", "hoop", "classic_hoop.glb", 17.0, "lobe"),
)


def ensure_default_assets(db: Session) -> None:
    assets_dir = settings.storage_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    meshes = (
        trimesh.creation.icosphere(subdivisions=2, radius=3.5),
        trimesh.creation.torus(
            major_radius=7.5,
            minor_radius=1.6,
            major_sections=24,
            minor_sections=12,
        ),
        trimesh.creation.torus(
            major_radius=8.5,
            minor_radius=1.0,
            major_sections=32,
            minor_sections=12,
        ),
    )
    for (name, category, filename, scale_mm, target), mesh in zip(DEFAULT_ASSETS, meshes):
        asset_path = assets_dir / filename
        if not asset_path.is_file():
            mesh.export(asset_path)
        asset = db.scalar(select(JewelryAsset).where(JewelryAsset.name == name))
        if asset is None:
            db.add(
                JewelryAsset(
                    name=name,
                    category=category,
                    glb_path=str(asset_path),
                    default_scale_mm=scale_mm,
                    anchor_target=target,
                )
            )
        else:
            asset.glb_path = str(asset_path)
    db.commit()


@router.get("", response_model=list[AssetOut])
def list_assets(db: Session = Depends(get_db)):
    ensure_default_assets(db)
    assets = list(db.scalars(select(JewelryAsset)))
    return [
        AssetOut(
            id=asset.id,
            name=asset.name,
            category=asset.category,
            glb_path=asset.glb_path,
            glb_url=f"/api/v1/assets/{asset.id}/model.glb",
            default_scale_mm=asset.default_scale_mm,
            anchor_target=asset.anchor_target,
        )
        for asset in assets
    ]


@router.get("/{asset_id}/model.glb", response_class=FileResponse)
def get_asset_model(asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(JewelryAsset, asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="Jewelry asset not found.")

    assets_dir = (settings.storage_dir / "assets").resolve()
    asset_path = Path(asset.glb_path).resolve()
    try:
        asset_path.relative_to(assets_dir)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Jewelry asset file not found.") from exc
    if not asset_path.is_file():
        raise HTTPException(status_code=404, detail="Jewelry asset file not found.")
    return FileResponse(asset_path, media_type="model/gltf-binary", filename=asset_path.name)
