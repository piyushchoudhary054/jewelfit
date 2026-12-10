# JewelFit — Agent Operating Rules (`CLAUDE.md`)

You are building **JewelFit**, a local-first 3D head/ear reconstruction and virtual jewelry try-on application. Follow every rule in this file across all sessions.

## 1. Execution Protocol (One Phase Per Session)
- **Single-Phase Scope:** Execute **only** the single phase requested in the user prompt, as defined in `docs/spec.md`. Do not start subsequent phases.
- **No Premature Stopping:** Do not stop after writing a plan. Plan briefly, execute the entire requested phase, run all verification commands, commit to git, and then stop.
- **Proof-First Completion:** Never claim a server starts, a test passes, or a library works unless you actually ran the command in the shell during this session and observed the exit code and output.
- **Atomic Git Commits:** At the end of every completed phase (once all acceptance criteria pass), stage and commit all tracked files with a clear message: `feat(phase-<N>): <concise summary>`.

## 2. Pinned Tech Stack & Versions
Do not substitute frameworks or guess versions. Pin dependencies in `requirements.txt` and `frontend/package.json`:
- **Python:** `3.11.x` (isolated virtual environment in `.venv/`)
- **Backend API:** `fastapi>=0.115,<0.170`, `uvicorn[standard]>=0.30`, `pydantic>=2.7,<3.0`
- **Database & Migrations:** `sqlalchemy>=2.0,<2.2`, `alembic>=1.13`
- **Testing:** `pytest>=8.0`, `httpx>=0.27`
- **Frontend:** `next@16.x` (TypeScript, App Router), `react@19.x`, `three@0.187.x`, `@types/three@0.187.x`
- **3D & Vision Core:** `numpy<2.0`, `opencv-python-headless`, `mediapipe`, `trimesh`, `open3d`

## 3. Mandatory Stop-and-Ask Gates
You **MUST** pause execution and ask the user before doing any of the following:
1. **Downloads > 1 GB:** Downloading any model checkpoint, binary archive, CUDA toolkit, or dataset exceeding 1 GB.
2. **Licensed / Registration-Gated Assets:** Attempting to download or use **FLAME** (requires registration, manual download, and non-commercial license review) or any non-permissive asset.
3. **Phase 4 Ear-Landmark Strategy:** Before modifying Phase 4 ear-landmarking code, confirm whether the user wants **Option A (Manual Interactive UI Clicking)** or **Option B (Dedicated Ear-Landmark Model)**.
4. **Architecture or Version Deviations:** Changing any pinned framework version, database engine, or core pipeline contract.

## 4. Hardware & Domain Guardrails
- **6 GB VRAM Ceiling (e.g., RTX 3050):** All CV/3D steps must default to conservative resolution and batch limits (max input image dimension `1024px`, `fp16` where supported, explicit `torch.cuda.empty_cache()` between stages).
- **COLMAP on Windows:** Standard `pip install pycolmap` wheels on Windows are **CPU-only** and fail on dense MVS (`patch_match_stereo`). Never assume `pycolmap` has CUDA support. Detect prebuilt CUDA-enabled `colmap` CLI binaries in Phase 0; otherwise route dense geometry through `pipeline/reconstruct/neural_fallback.py`.
- **Template-Agnostic Mesh Interface:** Never hardcode FLAME `.pkl` loading directly into core pipeline stages. Code against `pipeline/templates/base.py` (`HeadEarTemplateInterface`) with `parametric_proxy.py` as default, and automatically activate `flame_adapter.py` if FLAME files exist in `models/flame/`.
- **MediaPipe Limitation:** MediaPipe Face Landmarker provides 478 face landmarks and iris points, **not** anatomical ear landmarks. Never claim MediaPipe detects tragus, helix, or earlobe points.
- **Test Data Policy:** Use `scripts/generate_synthetic_data.py` by default, and automatically detect consented user samples if placed in `storage/samples/`.

## 5. Mandatory End-of-Phase Report Format
End every session with this exact Markdown report structure:

```markdown
## Phase <N> Execution Report — <Phase Title>

### 1. Summary of Changes
- <Bulleted list of created/modified files>

### 2. Verification & Test Outputs
- `<exact command run>` -> `<PASS/FAIL + key metrics output>`

### 3. Acceptance Criteria Checklist
- [x] <Criterion 1>
- [x] <Criterion 2>

### 4. Risks, Blockers & Decisions Needed
- <Any hardware limits observed, fallback paths triggered, or user decisions required before Phase N+1>

### 5. Git Commit
- `<commit hash>` — `<commit message>`
```
