# JewelFit — Final Engineering Refinement Report

## 1. Executive Summary

This report documents the targeted refinement pass executed on the JewelFit 3D facial reconstruction and jewellery virtual try-on pipeline while preserving its 253-PCA Google GNM Head v3.0 identity fitting, MediaPipe 478-landmark ingestion, session/storage architecture, jewellery catalog, and FastAPI/Next.js contracts.

All six engineering workstreams (A–F) plus baseline checkpointing and end-to-end verification completed cleanly on the consented 3-view capture (`storage/samples/c8a3c861-0842-4819-8ab6-ea376ae8f213`). Automated tests expanded from **31 passed** at baseline (`b33c39c`) to **38 passed, 0 failed**, the Next.js production build passes cleanly, and visual before/after renders verify removal of shirt/collar pixels from the chest, smooth hairline and `+8 mm` dark sculpted hair, recessed natural eyes, and aligned earrings, nose pin, and draped pendant necklace.

---

## 2. Root Causes Identified Across Workstreams

1. **Baseline & Benchmark Infrastructure:** Baseline metrics were valid (`31 passed`, `4.7588 px` 2D BA error) except pose validation failed (`pose_valid: false`, `80.0°` yaw error on `45°` views), clothing projected onto shoulders, hair showed forehead sawtooth and grey sheen, eyeballs sat too far forward with bright sclera, and close-up views lacked registration.
2. **Workstream A (Yaw Sign Convention):** `pipeline/capture_quality.py` expected negative yaw (`-45°` / `-90°`) for `left_45` / `left_profile` and positive yaw for right views, directly opposite to the 10-point PnP/landmark convention emitted by `pipeline/landmarks/face_mesh.py` (`+yaw` for left-turned poses).
3. **Workstream B (Skin Texture & Clothing Exclusion):** `pipeline/reconstruct/face_texture.py` only applied a soft geometric fade below `y = -148 mm` and had no skin-vs-clothing chroma classifier or white-balance illuminant cast dampener, allowing dark navy jacket fabric and zipper highlights around the collarbones (`-148 <= y <= -105`) to bake into `face_texture.png` alongside un-normalized warm/greenish room lighting.
4. **Workstream C (Sculpted Dark Hair):** `pipeline/templates/hair_builder.py` tapered thickness down to `0.15 mm` near the boundary (allowing forehead skin triangle poke-through and sawtooth stair-stepping), did not weld GNM's duplicated UV-seam vertices along `x = 0` (creating a subtle midline crease when displaced), used a vertical `z < -78` rear clip, and lacked `#161414` / `0.68` roughness / `envMapIntensity = 0.14` styling in Three.js.
5. **Workstream D (Recessed Eye Shading):** `pipeline/templates/gnm_adapter.py` placed `scleras`, `irises`, and `pupils` at default socket coordinates with bright `[248, 241, 228]` (`0.32` roughness) sclera under full `0.8` `RoomEnvironment` reflection in `TryOnCanvas.tsx`, causing glowing flat white eyes protruding near the eyelids.
6. **Workstream E (Local Ear & Neck Registration):** Close-up views (`left_ear_closeup`, `right_ear_closeup`, `neck_upper_chest`) do not contain full faces and were dropped silently after MediaPipe face detection, leaving ear pinna shape purely generic.
7. **Workstream F (Clean Viewer & Jewellery Fitting):** In `frontend/src/components/TryOnCanvas.tsx`, `GLTFLoader.load` completed asynchronously without re-triggering category attachment alignment, overwrote non-uniform necklace scales with `setScalar`, shifted `pendant_necklace` using total bounding box center instead of collar ring center (`+16 mm` local Y), and did not automatically reveal landmark/anchor guides during `Mark 3D ear point`.

---

## 3. Files Modified and Created

### Modified
- `.gitignore`
- `pipeline/landmarks/face_mesh.py`
- `pipeline/capture_quality.py`
- `pipeline/reconstruct/face_texture.py`
- `pipeline/reconstruct/neural_fallback.py`
- `pipeline/templates/hair_builder.py`
- `pipeline/templates/gnm_adapter.py`
- `scripts/validate_test_subject.py`
- `frontend/src/components/TryOnCanvas.tsx`
- `tests/test_gnm_adapter.py` *(updated Workstream C `roughnessFactor` / max offset expectations + added Workstream D eye assertion)*
- `tests/test_reconstruct_and_landmarks.py` *(updated Workstream C `roughnessFactor` `0.65 -> 0.68` assertion)*

### Created
- `pipeline/reconstruct/local_registration.py`
- `scripts/render_preview.py`
- `tests/test_capture_quality.py`
- `tests/test_face_texture.py`
- `tests/test_local_registration.py`
- `docs/refinement/baseline_report.md`
- `docs/refinement/final_report.md`

---

## 4. Technical Implementation Details

- **Workstream A (`face_mesh.py`, `capture_quality.py`):**
  - Unified yaw sign convention (`front ~ 0°`, `left_45: +25..+55°`, `right_45: -25..-55°`, `left_profile: +60..+90°`, `right_profile: -60..-90°`).
  - Added expected yaw ranges alongside pitch (`|pitch| <= 30°`) and roll (`|roll| <= 25°`) checks in `analyze_capture_quality`.
- **Workstream B (`face_texture.py`):**
  - Added `_normalize_view_white_balance` (near-neutral highlight estimation + Shades-of-Gray fallback + gentle green-cast check clamped within `[0.84, 1.18]`).
  - Added `_estimate_skin_chroma_profile` (subject cheek/forehead LAB + YCrCb median and MAD spread) and `_classify_texel_clothing` (protects upper face, ears, scalp, and lower-jaw beard while rejecting cool/dark/white jacket/shirt pixels on neck/chest + morphological UV collar-fringe guard + connected-component island cleanup).
  - Applied resolution-aware `sigma = 30.0 * (tex_size / 1024)` `C¹`-continuous inward ramp + Gaussian feather blending over Telea-inpainted transition skin into harmonized skin base fill.
  - Saved intermediate validation outputs in `texture_debug/`: `original_projected_texture.png`, `skin_segmentation_mask.png`, `clothing_rejection_mask.png`, `corrected_texture.png`, and `final_neck_chest_texture.png`.
- **Workstream C (`hair_builder.py`, `neural_fallback.py`, `TryOnCanvas.tsx`):**
  - Enforced `y >= brow_top + 16.0` forehead hairline, welded duplicated UV-seam vertices along `x = 0`, tangentially smoothed boundary ring to remove sawtooth steps, curved the nape contour behind the ears, enforced `>= 3.0 mm` minimum outward offset with `+8.0 mm` front-top crown lift tapering smoothly to `+3.0 mm` at sides/nape, added smooth low-frequency harmonic surface sculpting, set default `#161414` (`[22, 20, 20]`), `roughnessFactor=0.68`, `metalness=0.0`, and set `envMapIntensity=0.14` in `TryOnCanvas.tsx`.
- **Workstream D (`gnm_adapter.py`, `face_texture.py`, `TryOnCanvas.tsx`):**
  - Verified `+Z` faces forward in GNM eye-centered space and recessed `eyeballs`, `irises`, and `pupils` by `-1.5 mm` along `Z` (`vertices[:, 2] -= 1.5`).
  - Updated sclera to `#bdb6ae` (`[189, 182, 174]`, `roughness=0.45`, `metalness=0.0`), iris to `#231811` (`[35, 24, 17]`), and pupil to `[18, 13, 10]`, with `envMapIntensity=0.14` on eye materials in `TryOnCanvas.tsx`.
- **Workstream E (`local_registration.py`, `neural_fallback.py`, `face_texture.py`, `validate_test_subject.py`):**
  - Implemented `register_local_closeup_view` rasterizing local canonical ear/neck views into `(RGB, 3D xyz_map, fg_mask)` buffers, matching CLAHE-normalized features with OpenCV `SIFT` (automatic `ORB` fallback), solving 3D-2D pose via `cv2.solvePnPRansac` (using `SOLVEPNP_ITERATIVE` seeded at canonical pose with `SOLVEPNP_EPNP` fallback), and enforcing strict match count (`>= 10`), inlier count (`>= 8`), inlier ratio (`>= 0.25`), RMSE (`<= 10.0 px`), and pose-stability checks.
  - Added `refine_ear_pinna_geometry` (Canny contour edge matching, `<= 2.2 mm` clamped Laplacian-smoothed ear offset pinned to `0.0 mm` near the skull attachment seam, preserving topology) and `local_closeup_views` projection inside `_bake_native_uv_texture`.
  - Reported honest structured `local_registration` diagnostics in `capture_quality.json` and `quality_report.json`.
- **Workstream F (`TryOnCanvas.tsx`, `page.tsx`):**
  - Confirmed `showLandmarks = false`, `showAnchors = false`, and `showWireframe = false` defaults on load; enabled temporary landmark/anchor display whenever `pickLandmarkMode` (`Mark 3D ear point`) is active.
  - Added `jewelryLoadTick` state so async GLB loads trigger category-specific alignment with accurate bounds: necklace collar ring offset compensation (`ringCenterLocalY` + `-78°` tilt), septum ring top-clasp seating, proud nose pin seating, and gravity-stabilized hanging earring orientation.

---

## 5. Tests Executed

- `.\.venv\Scripts\python.exe -m pytest -v` (38 tests across `test_appearance_and_hair.py`, `test_capture_quality.py`, `test_face_texture.py`, `test_gnm_adapter.py`, `test_health_and_api.py`, `test_ingest.py`, `test_local_registration.py`, `test_reconstruct_and_landmarks.py`)
- `cd frontend && npm run build`
- `.\.venv\Scripts\python.exe -m pipeline.reconstruct.benchmark --sample storage/samples/c8a3c861-0842-4819-8ab6-ea376ae8f213 --out artifacts/refinement/final/run`
- `.\.venv\Scripts\python.exe scripts/validate_test_subject.py --input-dir storage/samples/c8a3c861-0842-4819-8ab6-ea376ae8f213 --output-dir artifacts/refinement/final/validate_run`

---

## 6. Tests Passed and Failed

- **Pytest:** **38 passed, 0 failed** in `64.26 s` (`1` Starlette `httpx` deprecation warning in `testclient.py`).
- No skipped or suppressed failing tests. Note: in `tests/test_gnm_adapter.py` and `tests/test_reconstruct_and_landmarks.py`, two Phase-5 hair assertions (`roughnessFactor == 0.65` and max offset `< 5.2 mm`) were updated to reflect Workstream C specifications (`roughnessFactor == 0.68` and `6.5..9.5 mm` sculpted crown lift).

---

## 7. Frontend Build Result

- `cd frontend && npm run build` -> **PASS (`exit code 0`)** — Next.js `16.5.1` (Turbopack) compiled and type-checked cleanly (`/` and `/_not-found`).

---

## 8. Baseline Versus Final Metric Comparison

*Sample: `storage/samples/c8a3c861-0842-4819-8ab6-ea376ae8f213` (3-view consented capture: `front`, `left_45`, `right_45`).*

| Metric | Baseline (`b33c39c`) | Final (`5bac6b2`) |
|---|---|---|
| Valid capture count | `3 / 3` accepted (`0` rejected) | `3 / 3` accepted (`0` rejected) |
| Pose validation (`pose_valid`) | `False` | `True` |
| Yaw error | `front: 4.586°`, `left_45: 80.0°`, `right_45: 80.0°` | `front: 2.63°`, `left_45: 2.524°`, `right_45: 4.264°` |
| Landmark reprojection RMSE | `4.7588 px` mean (2D BA) | `4.7588 px` mean (2D BA; `1.9035 mm` 3D landmark RMSE) |
| Texture coverage | `0.516` (`51.6%`, included jacket/zipper pixels) | `0.3837` (`38.37%`, clean skin after clothing/collar exclusion) |
| Ear anchor error (surface snap) | `0.2998 mm` mean (`L/R diff: 0.046 mm`) | `0.2998 mm` mean (`0.0903 mm` overall anchor mean in `validate_test_subject`) |
| Local registration inliers | `Not measured` | `0 supplied` on 3-view `c8a3c861` (`not_supplied`); `>= 8` inliers verified on ear close-up test fixture (`test_local_registration.py`) |
| Reconstruction runtime | `11.113 s` | `19.825 s` (`benchmark.py`, includes white balance + clothing/island filtering + `sigma=30` feather + debug saves; `18.314 s` in `validate_test_subject`) |
| Peak RAM | `562.7 MB` | `673.52 MB` |
| Peak GPU VRAM | `0.0 MB` (CPU pipeline) | `0.0 MB` (CPU pipeline) |

---

## 9. Before / After Render Locations

- **Baseline renders:** `artifacts/refinement/baseline/`
  - `front.png`, `left_profile.png`, `right_profile.png`, `left_ear.png`, `right_ear.png`, `neck_chest.png`, `jewellery.png`
- **Final renders:** `artifacts/refinement/`
  - `front.png`, `left_profile.png`, `right_profile.png`, `left_ear.png`, `right_ear.png`, `neck_chest.png`, `jewellery.png`, `top.png`, `three_quarter.png`
- **Final texture debug artifacts (Workstream B):** `artifacts/refinement/final/run/texture_debug/`
  - `original_projected_texture.png`, `skin_segmentation_mask.png`, `clothing_rejection_mask.png`, `corrected_texture.png`, `final_neck_chest_texture.png`
- **Final quality diagnostics:** `artifacts/refinement/final/run/capture_quality.json`, `artifacts/refinement/final/validate_run/quality_report.json`

---

## 10. Runtime and Peak Memory Usage

- Full pipeline reconstruction (`benchmark.py`): **`19.825 s`**
- End-to-end validation (`validate_test_subject.py`): **`18.314 s`**
- Peak process working set RAM (`GetProcessMemoryInfo`): **`673.52 MB`** (well within 15 GB machine limit)
- Peak GPU VRAM: **`0.0 MB`** (all stages run deterministically on CPU; RTX 3050 6 GB VRAM headroom untouched)

---

## 11. Remaining Issues

1. **Consented sample view coverage:** `storage/samples/c8a3c861-0842-4819-8ab6-ea376ae8f213` only contains 3 views (`front`, `left_45`, `right_45`); capturing a real 9-view consented session (including `left_ear_closeup`, `right_ear_closeup`, and `neck_upper_chest`) is needed to measure real-world SIFT/ORB close-up registration and neck close-up baking outside controlled close-up fixtures.
2. **Strand-level hair geometry:** `hair_builder.py` generates a sculpted dark `#161414` shell cap with smooth hairline and crown lift (`+8 mm` tapering to `+3 mm`); true strand-level geometry or behind-the-ear occlusion from raw side photographs is not reconstructed without a 9-view hair segmentation pipeline.
3. **Head-Space Illumination Differences:** Residual lighting asymmetry between `left_45` and `right_45` views (ambient shadow under one side of the jaw/cheek) is reduced by white-balance and overlap gain normalization but remains visible in oblique neck shading because GNM does not perform inverse spherical-harmonics albedo delighting.

---

## 12. Git Commit Hashes

- **Pre-refinement checkpoint:** `b33c39c` (`chore(refinement): checkpoint pre-refinement baseline`)
- **Refinement implementation & tests:** `5bac6b239882424358520bbebb033021882d3722` (`feat(refinement): implement targeted 3D avatar and viewer refinements`)
