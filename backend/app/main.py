from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.api import assets, avatars, jobs, sessions
from backend.app.config import settings
from backend.app.database import Base, SessionLocal, engine, get_db
from pipeline.reconstruct.colmap_cli import ColmapCudaBackend


def _check_gpu() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        assets.ensure_default_assets(db)
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

settings.storage_dir.mkdir(parents=True, exist_ok=True)
run_storage_dir = settings.storage_dir / "runs"
run_storage_dir.mkdir(parents=True, exist_ok=True)
asset_storage_dir = settings.storage_dir / "assets"
asset_storage_dir.mkdir(parents=True, exist_ok=True)
app.mount("/storage/runs", StaticFiles(directory=str(run_storage_dir)), name="storage-runs")
app.mount(
    "/storage/assets",
    StaticFiles(directory=str(asset_storage_dir)),
    name="storage-assets",
)

app.include_router(sessions.router)
app.include_router(jobs.router)
app.include_router(assets.router)
app.include_router(avatars.router)


@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {
        "status": "ok",
        "db": "connected",
        "gpu_available": _check_gpu(),
        "colmap_cuda": ColmapCudaBackend().is_available(),
    }
