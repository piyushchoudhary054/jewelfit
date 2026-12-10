from __future__ import annotations

from pathlib import Path
from shutil import copyfile

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models import JewelryAsset
from backend.app.schemas import AssetOut

router = APIRouter(prefix="/api/v1/assets", tags=["assets"])
BUNDLED_ASSETS_DIR = Path(__file__).resolve().parents[3] / "storage" / "assets"

DEFAULT_ASSETS = (
    ("Royal Jhumka", "jhumka", "royal_jhumka.glb", 24.0, "lobe", None),
    ("Solitaire Halo Stud", "stud", "solitaire_halo_stud.glb", 10.0, "lobe", "Solitaire Diamond Stud"),
    ("Classic Huggie Hoop", "hoop", "classic_huggie_hoop.glb", 16.0, "lobe", "Classic Hoop Earring"),
    ("Sculpted Helix Cuff", "ear_cuff", "sculpted_helix_cuff.glb", 15.0, "helix", "Sculpted Helix Ear Cuff"),
)


def ensure_default_assets(db: Session) -> None:
    assets_dir = settings.storage_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    for name, category, filename, scale_mm, target, legacy_name in DEFAULT_ASSETS:
        asset_path = assets_dir / filename
        if not asset_path.is_file():
            bundled_path = BUNDLED_ASSETS_DIR / filename
            if not bundled_path.is_file():
                raise FileNotFoundError(f"Required jewelry model is missing: {bundled_path}")
            copyfile(bundled_path, asset_path)
        asset = db.scalar(select(JewelryAsset).where(JewelryAsset.name == name))
        if asset is None and legacy_name:
            asset = db.scalar(
                select(JewelryAsset).where(JewelryAsset.name == legacy_name)
            )
        if asset is None:
            asset = JewelryAsset(
                name=name,
                category=category,
                glb_path=str(asset_path),
                default_scale_mm=scale_mm,
                anchor_target=target,
            )
            db.add(asset)
        asset.name = name
        asset.category = category
        asset.glb_path = str(asset_path)
        asset.default_scale_mm = scale_mm
        asset.anchor_target = target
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
            glb_url=f"/storage/assets/{Path(asset.glb_path).name}",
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
