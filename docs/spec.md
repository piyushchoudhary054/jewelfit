# JewelFit — Technical Specification (`docs/spec.md`)

## Architecture Overview
JewelFit reconstructs a metric-scaled 3D head/ear surface mesh from multi-view images or short smartphone turntable video and renders realistic 3D earrings and ear cuffs onto detected ear attachment anchors in a browser studio.

## Phases & Acceptance Criteria
- **Phase 0 — Environment Audit & Project Scaffold:** `scripts/audit_environment.py` inspects OS, RAM, GPU/VRAM, Python, Node, FFmpeg, and CUDA COLMAP availability, writing `docs/environment_report.md`.
- **Phase 1 — Backend Core, Database & API:** FastAPI + SQLAlchemy 2.x models (`ScanSession`, `ReconstructionJob`, `JewelryAsset`), `/health`, and session/job/asset REST endpoints.
- **Phase 2 — Synthetic Test Data & Video Keyframe Ingestion:** `scripts/generate_synthetic_data.py` produces deterministic multi-view renders + `ground_truth.glb` + `ground_truth_anchors.json`; `pipeline/ingest.py` filters blur/exposure and caps resolution at `1024px`.
- **Phase 3 — Camera Pose & 3D Geometry Reconstruction:** `colmap_cli.py` (when CUDA COLMAP is present) and `neural_fallback.py` (calibrated geometry + pluggable MASt3R/VGGT hook).
- **Phase 4 — Head Alignment, Ear Landmarks & Template-Agnostic Fitting:** `GnmTemplateAdapter` is primary when the local GNM Head model is installed, with the parametric proxy fallback and optional user-provided FLAME adapter; fit face landmarks and generate surface-snapped 6-DoF `ear_anchors.json` with manual overrides.
- **Phase 5 — Next.js 16 + Three.js r187 Personalized Try-On Studio:** Supports consented single-photo/video uploads and guided front/left-45°/right-45° capture, fitting a shared GNM identity to detected face landmarks and preserving photo-derived skin and sampled-hair materials. Stores reusable avatar bundles (`reconstructed.glb`, `face_texture.png`, landmarks, anchors, appearance, and quality report) so jewelry changes do not rerun reconstruction. The studio uses a left capture/reference panel and a full-height interactive 3D viewer with world-space ear, nose, and neck anchors, saved-avatar reuse, manual 3D adjustment, and fullscreen rotation. Includes eight bundled/procedural jewelry models, visual GLB thumbnails, PBR metal finishes, and scale/offset controls; single-view runs explicitly report low ear confidence.
