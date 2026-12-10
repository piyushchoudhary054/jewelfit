"""6-DoF Ear Attachment Anchor Solver (Phase 4).

Computes orthonormal attachment frames (`position_xyz`, `normal_xyz`, `up_xyz`)
for `lobe` (stud/drop/hoop) and `helix` / `concha` (ear cuff) targets.
Supports both template-fitted anchors and manual interactive UI overrides (Option A).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from pipeline.templates.flame_adapter import get_active_template


def orthonormalize_frame(normal: list[float], up_hint: list[float]) -> tuple[list[float], list[float]]:
    n = np.asarray(normal, dtype=np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-8)

    u = np.asarray(up_hint, dtype=np.float64)
    # Gram-Schmidt orthogonalization against normal
    u = u - np.dot(u, n) * n
    if np.linalg.norm(u) < 1e-6:
        u = np.array([0.0, 1.0, 0.0])
        u = u - np.dot(u, n) * n
    u /= max(float(np.linalg.norm(u)), 1e-8)
    return np.round(n, 5).tolist(), np.round(u, 5).tolist()


def solve_ear_anchors(
    session_dir: Path,
    manual_overrides: dict | None = None,
) -> dict:
    template = get_active_template()
    canonical = template.default_ear_landmarks()

    solved: dict = {
        "template_used": template.template_name,
        "units": "mm",
        "ears": {"left": {}, "right": {}},
    }

    for side in ("left", "right"):
        side_src = canonical[side]
        if manual_overrides and side in manual_overrides:
            side_src = {**side_src, **manual_overrides[side]}

        landmarks_out = {}
        for lm_name, lm_data in side_src.items():
            pos = [round(float(v), 3) for v in lm_data["position_xyz"]]
            norm, up = orthonormalize_frame(
                lm_data.get("normal_xyz", [-1.0 if side == "left" else 1.0, 0.0, 0.0]),
                lm_data.get("up_xyz", [0.0, 1.0, 0.0]),
            )
            landmarks_out[lm_name] = {
                "position_xyz": pos,
                "normal_xyz": norm,
                "up_xyz": up,
            }

        # Map high-level jewelry attachment targets to anatomical ear anchors
        solved["ears"][side] = {
            "landmarks": landmarks_out,
            "targets": {
                "lobe": landmarks_out["lobe_tip"],
                "helix": landmarks_out["helix_apex"],
                "concha": landmarks_out["concha_center"],
            },
        }

    out_path = session_dir / "ear_anchors.json"
    out_path.write_text(json.dumps(solved, indent=2), encoding="utf-8")
    return solved
