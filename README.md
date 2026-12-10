# JewelFit — Local-First 3D Ear Reconstruction & Virtual Jewelry Try-On

Complete scaffold and runnable implementation across Phases 0–5, engineered with guardrails for 6 GB VRAM GPUs (e.g., RTX 3050), Windows/Linux COLMAP detection, license-safe parametric ear templates (with optional FLAME support), and a Next.js 16 + Three.js `r187` virtual try-on studio.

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
