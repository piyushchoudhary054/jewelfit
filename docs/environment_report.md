# JewelFit — Phase 0 Environment Audit Report

- **Generated (UTC):** `2026-12-10T17:05:53.022673+00:00`
- **OS:** `Windows-10-10.0.26300-SP0`
- **CPU Cores:** `16`
- **System RAM:** `15.29 GB`
- **Free Workspace Disk Space:** `38.88 GB`

## GPU & CUDA Status
```text
NVIDIA GeForce RTX 3050 6GB Laptop GPU, 610.91, 6144 MiB, 5904 MiB
```
- **6 GB VRAM Guardrail Active:** `True` (`max_image_size = 1024`)

## Toolchains & Binaries
- **Python Executable:** `C:\Users\PIYUSH\Downloads\jewelfit-project\jewelfit\.venv\Scripts\python.exe` (`3.11.8`)
- **Node.js:** `v22.16.0`
- **npm:** `Command not found: npm`
- **FFmpeg:** `Command not found: ffmpeg`
- **COLMAP CUDA Dense MVS:** `False` — No system `colmap` binary found on PATH. Note: pip `pycolmap` on Windows is typically CPU-only and cannot run CUDA dense MVS (`patch_match_stereo`). Pipeline will default to `neural_fallback` unless a CUDA COLMAP binary is added.
- **FLAME Model Present (`models/flame/generic_model.pkl`):** `False` (using `parametric_proxy` until user supplies FLAME)
