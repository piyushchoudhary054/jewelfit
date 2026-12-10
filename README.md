# JewelFit — Local-First 3D Ear Reconstruction & Virtual Jewelry Try-On

Complete scaffold and runnable implementation across Phases 0–5, engineered with guardrails for 6 GB VRAM GPUs (e.g., RTX 3050), Windows/Linux COLMAP detection, GNM Head reconstruction with a license-free parametric fallback (and optional FLAME support), and a Next.js 16 + Three.js `r187` virtual try-on studio.

## Quickstart (Local Machine)

### 1. Create Python 3.11 Virtual Environment & Run Phase 0 Audit
```bash
git init
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

python scripts/audit_environment.py
```
Inspect the generated `docs/environment_report.md` to verify your GPU VRAM, Python version, FFmpeg, Node.js, and COLMAP CUDA status.

### 2. Install Backend & Pipeline Dependencies
```bash
pip install -r requirements.txt
# Optional heavy geometry dependency (verify Python 3.11 compatibility first):
# pip install open3d
```

### 3. Generate Synthetic Test Data & Run Tests
```bash
python scripts/generate_synthetic_data.py --out storage/runs/synthetic_demo
pytest -v
```

### 4. Start the FastAPI Backend
```bash
uvicorn backend.app.main:app --reload --port 8000
```
Health check: `http://127.0.0.1:8000/health`

### 5. Start the Next.js + Three.js Try-On Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000` to inspect the 3D ear scan, place or adjust ear landmarks (Option A), and preview 3D earrings and ear cuffs.

### Reconstruct a real face
Choose a clear, front-facing photo or turntable video (up to 250 MB), or use **Start live camera** to capture a photo or record up to 60 seconds while turning your head. Camera access is requested only after clicking the button. Confirm local-processing consent and select **Upload & Reconstruct** to send the captured file to the local backend. The original media stays under `storage/samples/`; generated meshes and anchors are kept under `storage/runs/`. Uploaded samples are not served from the static storage route.

For uncalibrated photos/videos, the backend uses GNM Head when `models/gnm/gnm_head.npz` is present; otherwise it uses the configured template fallback. GNM generates the unified metric `head_skin` mesh; the front photo is projected onto that mesh rather than overlaid as a second face shell. The pipeline also saves a full-head `face_texture.png` and `appearance.json`, fits `eyeballs` and ear-clear `hair_mesh` geometry, and supports changing hairstyles for an existing session.

The main FastAPI environment remains Python 3.11. The official `google-gnm` package requires Python 3.12 or newer (3.13 is supported), so install it in an isolated `.venv-gnm` (`py -3.13 -m venv .venv-gnm`) and set `JEWELFIT_GNM_PYTHON` if that environment is not at the default path. `scripts/gnm_worker.py` runs GNM shape generation in a subprocess, avoiding Python/dependency conflicts with FastAPI. The official GNM v3.0 head model is about 53 MB and can be downloaded from [Google's GNM v3 model repository](https://huggingface.co/google/gnm-v3/resolve/main/v3_0/gnm_head.npz). The model is ignored by git and is not fetched automatically.

On the first face reconstruction, JewelFit downloads the official 3.8 MB Face Landmarker model to `models/face_landmarker.task`; it is reused locally afterward. MediaPipe does not identify anatomical ear points, so GNM-derived surface anchors are available as a starting point and the interactive landmark picker remains available for manual corrections.
