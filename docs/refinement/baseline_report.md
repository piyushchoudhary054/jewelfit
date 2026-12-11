# JewelFit — Refinement Baseline Report

**Checkpoint Commit:** `b33c39c` (`chore(refinement): checkpoint pre-refinement baseline`)
**Sample Evaluated:** `storage/samples/c8a3c861-0842-4819-8ab6-ea376ae8f213` (3-view consented capture: `front.jpg`, `left_45.jpg`, `right_45.jpg`)

## 1. Automated Verification Baseline

- `.\.venv\Scripts\python.exe -m pytest -v` -> **31 passed, 0 failed** (36.98 s).
- `cd frontend && npm run build` -> **PASS** (Next.js 16.5.1, TypeScript check clean).

## 2. Measured Reconstruction & Quality Baseline

| Metric | Baseline Value | Source / Notes |
|---|---|---|
| Valid capture count | `3 / 3` accepted (`0` rejected) | `ingest_media` on `c8a3c861` |
| Invalid capture count | `0` | `ingest_media` |
| Pose validation (`pose_valid`) | `False` | `capture_quality.json` — yaw sign mismatch (`left_45` est `+35.0°` vs exp `-45.0°`; `right_45` est `-35.0°` vs exp `+45.0°`) |
| Yaw error | `front: 4.586°`, `left_45: 80.0°`, `right_45: 80.0°` | `capture_quality.json` |
| Facial landmark reprojection RMSE | `4.7588 px` mean (`[4.3227, 5.3741, 4.6373]` px) | `multiview_perspective_ba` (77 landmarks × 3 views) |
| Texture coverage | `0.516` (`51.6%` of UV atlas observed) | `native_gnm_uv_multiview_rasterized` |
| Ear anchor error (surface snap) | `0.2998 mm` mean (`L/R lobe Y diff: 0.046 mm`) | `ear_anchors.json` vs `head_skin` vertices |
| Nose anchor error (surface snap) | `0.25 mm` mean | `ear_anchors.json` |
| Neck anchor error (surface snap) | `3.405 mm` mean | `ear_anchors.json` |
| Local registration inliers | `Not measured` | Close-up local SIFT/ORB registration not yet implemented |
| Reconstruction runtime | `11.113 s` | `benchmark.py` |
| Peak RAM | `562.7 MB` | `GetProcessMemoryInfo` |
| Peak GPU VRAM | `0.0 MB` | CPU-only GNM BA + UV rasterization (`torch` not installed in `.venv`) |

## 3. Baseline Output Artifact Paths

- Run directory: `artifacts/refinement/baseline/run/`
- GLB mesh: `artifacts/refinement/baseline/run/reconstructed.glb`
- Texture: `artifacts/refinement/baseline/run/face_texture.png`
- Anchors: `artifacts/refinement/baseline/run/ear_anchors.json`
- Capture quality: `artifacts/refinement/baseline/run/capture_quality.json`
- Rendered views:
  - `artifacts/refinement/baseline/front.png`
  - `artifacts/refinement/baseline/left_profile.png`
  - `artifacts/refinement/baseline/right_profile.png`
  - `artifacts/refinement/baseline/left_ear.png`
  - `artifacts/refinement/baseline/right_ear.png`
  - `artifacts/refinement/baseline/neck_chest.png`
  - `artifacts/refinement/baseline/jewellery.png`

## 4. Open Baseline Issues Targeted by Refinement

1. **Workstream A (Yaw Sign Convention):** `capture_quality.py` expects `-45°/-90°` for `left_45`/`left_profile` while `face_mesh.py` outputs `+35°/+70°` for left-turned views, causing `pose_valid: false` (`yaw_error_deg = 80.0°`).
2. **Workstream B (Skin Texture & Clothing Exclusion):** Lower neck/clavicle texture projects dark navy jacket + white zipper pixels onto the bust, and lighting causes a slight greenish-grey/warm imbalance without explicit white-balance normalization, skin/clothing masking, and `sigma=30` wide skin feathering.
3. **Workstream C (Sculpted Dark Hair):** Hair cap currently uses sampled hair RGB (`[33, 32, 32]`) with roughness `0.65`, generic thickness taper, and visible forehead sawtooth/gap; needs `#161414` (`RGB(22,20,20)`), roughness `0.68`, `envMapIntensity=0.14`, `y >= brow_top + 16 mm` with `>= 3.0 mm` outward lift, `+8 mm` front-top crown lift tapering to `+3 mm` sides/nape, and subtle organic surface displacement.
4. **Workstream D (Recessed Eye Shading):** Eyeballs sit slightly forward in sockets with bright sclera (`[248, 241, 228]`) and need `-1.5 mm` Z-recession into sockets, `#bdb6ae` sclera (`roughness=0.45`), `#231811` dark brown iris, and `envMapIntensity=0.14`.
5. **Workstream E (Local Ear & Neck Registration):** `left_ear_closeup`, `right_ear_closeup`, and `neck_upper_chest` lack SIFT/ORB + `solvePnPRansac` local registration, bounded ear pinna refinement, and diagnostic reporting in `capture_quality.json` / `quality_report.json`.
6. **Workstream F (Clean Viewer & Jewellery Fitting):** Verify `showLandmarks=false`, `showAnchors=false` defaults, category-specific ear/nose/neck attachment & draping, and preserve all viewer controls.
