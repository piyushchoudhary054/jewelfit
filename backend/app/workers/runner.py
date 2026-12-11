"""Background / Synchronous End-to-End Reconstruction & Landmarking Orchestrator."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from PIL import Image
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database import SessionLocal
from backend.app.models import ReconstructionJob, ScanSession
from pipeline.ingest import ingest_media
from pipeline.landmarks.ear_anchors import solve_ear_anchors
from pipeline.landmarks.face_pose import estimate_coarse_head_pose
from pipeline.reconstruct.colmap_cli import ColmapCudaBackend
from pipeline.reconstruct.neural_fallback import NeuralFallbackBackend
from scripts.generate_synthetic_data import generate_synthetic_dataset


def run_job_in_background(job_id: str, prefer_colmap: bool = True) -> None:
    db = SessionLocal()
    try:
        execute_reconstruction_job(db, job_id, prefer_colmap=prefer_colmap)
    finally:
        db.close()


def execute_reconstruction_job(db: Session, job_id: str, prefer_colmap: bool = True) -> ReconstructionJob:
    job = db.get(ReconstructionJob, job_id)
    if not job:
        raise ValueError(f"Job not found: {job_id}")
    session = db.get(ScanSession, job.session_id)
    if not session:
        raise ValueError(f"Session not found: {job.session_id}")

    try:
        run_dir = settings.storage_dir / "runs" / session.id
        run_dir.mkdir(parents=True, exist_ok=True)

        # 1. Source preparation (synthetic if no input_path given)
        job.stage = "ingesting"
        job.progress_pct = 15
        session.status = "ingesting"
        db.commit()

        if session.source_type == "synthetic" or not session.input_path:
            synth_dir = run_dir / "synthetic_input"
            generate_synthetic_dataset(synth_dir, num_views=12)
            source_path = synth_dir
        else:
            source_path = Path(session.input_path)

        ingest_metrics = ingest_media(
            input_path=source_path,
            output_dir=run_dir,
            max_frames=32,
            max_dim=settings.max_image_size,
        )

        # 2. Reconstruction backend selection
        job.stage = "reconstructing"
        job.progress_pct = 50
        session.status = "reconstructing"
        db.commit()

        colmap_backend = ColmapCudaBackend()
        if prefer_colmap and colmap_backend.is_available():
            backend = colmap_backend
        else:
            backend = NeuralFallbackBackend()

        job.backend_used = "colmap_cuda" if isinstance(backend, ColmapCudaBackend) else "neural_fallback"
        rec_res = backend.reconstruct(run_dir, max_image_size=settings.max_image_size)

        # 3. Head pose & 6-DoF ear landmarks
        job.stage = "landmarking"
        job.progress_pct = 85
        session.status = "landmarking"
        db.commit()

        pose_info = estimate_coarse_head_pose(run_dir / "selected_views")
        anchors = solve_ear_anchors(run_dir)
        (run_dir / "anchors.json").write_text(
            json.dumps(anchors, indent=2),
            encoding="utf-8",
        )
        if not (run_dir / "face_texture.png").is_file():
            Image.new("RGB", (1024, 1024), (184, 137, 112)).save(
                run_dir / "face_texture.png",
                format="PNG",
            )
        if not (run_dir / "landmarks.json").is_file():
            (run_dir / "landmarks.json").write_text(
                json.dumps(
                    {
                        "capture_mode": ingest_metrics["capture_mode"],
                        "views": [],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        reconstruction_metrics = rec_res.metrics or {}
        capture_mode = reconstruction_metrics.get(
            "capture_mode",
            ingest_metrics["capture_mode"],
        )
        quality_report = {
            "capture_mode": capture_mode,
            "mean_reprojection_error_px": rec_res.mean_reprojection_error_px,
            "per_view_reprojection_error_px": reconstruction_metrics.get(
                "per_view_reprojection_error_px"
            ),
            "landmark_fit_rmse_mm": reconstruction_metrics.get(
                "landmark_fit_rmse_mm"
            ),
            "landmark_count": reconstruction_metrics.get("landmark_count", 0),
            "view_count": reconstruction_metrics.get(
                "view_count",
                ingest_metrics["accepted_count"],
            ),
            "scale_confidence": reconstruction_metrics.get("scale_confidence", 0.0),
            "texture_coverage": reconstruction_metrics.get("texture_coverage"),
            "texture_mode": reconstruction_metrics.get("texture_mode"),
            "fitting_mode": reconstruction_metrics.get("fitting_mode"),
            "identity_norm": reconstruction_metrics.get("identity_norm"),
            "region_visibility_confidence": {
                "face": 1.0 if reconstruction_metrics.get("landmark_count", 0) else 0.0,
                "left_ear": reconstruction_metrics.get(
                    "ear_visibility_confidence", 0.0
                ),
                "right_ear": reconstruction_metrics.get(
                    "ear_visibility_confidence", 0.0
                ),
            },
            "ingestion": ingest_metrics,
            "template_used": anchors["template_used"],
            "capture_quality": reconstruction_metrics.get("capture_quality"),
        }
        (run_dir / "quality_report.json").write_text(
            json.dumps(quality_report, indent=2),
            encoding="utf-8",
        )

        session.mesh_glb_path = rec_res.mesh_glb_path
        session.anchors_json_path = str(run_dir / "ear_anchors.json")
        session.status = "ready"

        job.stage = "completed"
        job.progress_pct = 100
        job.finished_at = dt.datetime.now(dt.timezone.utc)
        job.metrics_json = json.dumps({
            "ingest": ingest_metrics,
            "reconstruction": {
                "backend": rec_res.backend_name,
                "point_count": rec_res.point_count,
                "mean_reprojection_error_px": rec_res.mean_reprojection_error_px,
                "runtime_sec": rec_res.runtime_sec,
                "peak_vram_mb": rec_res.peak_vram_mb,
                **reconstruction_metrics,
            },
            "pose": pose_info,
            "template_used": anchors["template_used"],
        })
        db.commit()
        db.refresh(job)
        return job

    except Exception as exc:
        session.status = "failed"
        job.stage = "failed"
        job.error_message = str(exc)
        job.finished_at = dt.datetime.now(dt.timezone.utc)
        db.commit()
        db.refresh(job)
        return job
