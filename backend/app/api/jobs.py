from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import SessionLocal, get_db
from backend.app.models import ReconstructionJob, ScanSession
from backend.app.schemas import JobCreate, JobOut
from backend.app.workers.runner import execute_reconstruction_job

router = APIRouter(prefix="/api/v1", tags=["jobs"])


def _run_job_bg(job_id: str, prefer_colmap: bool) -> None:
    db = SessionLocal()
    try:
        execute_reconstruction_job(db, job_id, prefer_colmap=prefer_colmap)
    finally:
        db.close()


@router.post("/sessions/{session_id}/jobs", response_model=JobOut, status_code=201)
def start_job(
    session_id: str,
    payload: JobCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    session = db.get(ScanSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="ScanSession not found")

    job = ReconstructionJob(session_id=session_id)
    db.add(job)
    db.commit()
    db.refresh(job)

    if payload.run_sync:
        return execute_reconstruction_job(db, job.id, prefer_colmap=payload.prefer_colmap)

    background_tasks.add_task(_run_job_bg, job.id, payload.prefer_colmap)
    return job


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(ReconstructionJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="ReconstructionJob not found")
    return job
