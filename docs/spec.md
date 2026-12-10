# JewelFit — Technical Specification (`docs/spec.md`)

## Architecture Overview
JewelFit reconstructs a metric-scaled 3D head/ear surface mesh from multi-view images or short smartphone turntable video and renders realistic 3D earrings and ear cuffs onto detected ear attachment anchors in a browser studio.

## Phases & Acceptance Criteria
- **Phase 0 — Environment Audit & Project Scaffold:** `scripts/audit_environment.py` inspects OS, RAM, GPU/VRAM, Python, Node, FFmpeg, and CUDA COLMAP availability, writing `docs/environment_report.md`.
- **Phase 1 — Backend Core, Database & API:** FastAPI + SQLAlchemy 2.x models (`ScanSession`, `ReconstructionJob`, `JewelryAsset`), `/health`, and session/job/asset REST endpoints.
- **Phase 2 — Synthetic Test Data & Video Keyframe Ingestion:** `scripts/generate_synthetic_data.py` produces deterministic multi-view renders + `ground_truth.glb` + `ground_truth_anchors.json`; `pipeline/ingest.py` filters blur/exposure and caps resolution at `1024px`.
- **Phase 3 — Camera Pose & 3D Geometry Reconstruction:** `colmap_cli.py` (when CUDA COLMAP is present) and `neural_fallback.py` (calibrated geometry + pluggable MASt3R/VGGT hook).
- **Phase 4 — Head Alignment, Ear Landmarks & Template-Agnostic Fitting:** `GnmTemplateAdapter` is primary when the local GNM Head model is installed, with the parametric proxy fallback and optional user-provided FLAME adapter; fit face landmarks and generate surface-snapped 6-DoF `ear_anchors.json` with manual overrides.
- **Phase 5 — Next.js 16 + Three.js r187 Try-On Studio:** Before/After comparison of the user's undistorted photo with a transparent WebGL jewelry overlay positioned from normalized 2D ear-anchor proxies and calibrated by face width. Supports click-and-drag photo placement, a draggable comparison divider, and a rotatable 3D bust PiP with fullscreen expansion. Fits the GNM identity shape to detected face landmarks, builds a cohesive ear-clear clay hairstyle, and reports estimated face shape, complexion, and hair length. Includes an image-backed GLB jewelry carousel, four jewelry designs, PBR gold/platinum/rose-gold finishes, camera presets, fine-tune nudges, and 3D raycast landmark picking.
