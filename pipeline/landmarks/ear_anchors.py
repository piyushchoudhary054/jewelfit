"""6-DoF Ear Attachment Anchor Solver (Phase 4).

Computes orthonormal attachment frames (`position_xyz`, `normal_xyz`, `up_xyz`)
for `lobe` (stud/drop/hoop) and `helix` / `concha` (ear cuff) targets.
Supports both template-fitted anchors and manual interactive UI overrides (Option A).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from pipeline.landmarks.ear_annotation import (
    get_active_ear_landmark_provider,
    save_manual_annotations,
)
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


def _surface_frame(
    mesh: trimesh.Trimesh,
    point: np.ndarray,
    up_hint: np.ndarray | None = None,
) -> dict:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    distance, index = cKDTree(vertices).query(np.asarray(point, dtype=np.float64))
    normal = normals[int(index)]
    if np.linalg.norm(normal) <= 1e-8:
        raise ValueError("A requested anchor surface vertex has no valid normal.")
    normal = normal / np.linalg.norm(normal)
    normal_xyz, up_xyz = orthonormalize_frame(
        normal.tolist(),
        (up_hint if up_hint is not None else np.asarray([0.0, 1.0, 0.0])).tolist(),
    )
    return {
        "position_xyz": np.round(vertices[int(index)], 3).tolist(),
        "normal_xyz": normal_xyz,
        "up_xyz": up_xyz,
        "surface_vertex_index": int(index),
        "distance_to_target_mm": round(float(distance), 3),
    }


def _nose_anchors(mesh: trimesh.Trimesh, session_dir: Path) -> dict:
    template = get_active_template()
    nose_solver = getattr(template, "nose_anchors_for_mesh", None)
    if callable(nose_solver):
        solved = nose_solver(mesh, offset_mm=0.25)
        if solved:
            return solved
    landmarks_path = session_dir / "landmarks.json"
    if not landmarks_path.is_file():
        return {}
    document = json.loads(landmarks_path.read_text(encoding="utf-8"))
    views = document.get("views", [])
    if not views or len(views[0].get("points_xyz", [])) < 328:
        return {}
    points = np.asarray(views[0]["points_xyz"], dtype=np.float64)
    return {
        "nose_pin_left": _surface_frame(mesh, points[98]),
        "nose_pin_right": _surface_frame(mesh, points[327]),
        "nose_septum": _surface_frame(mesh, points[2]),
    }


def _neck_chain_anchors(mesh: trimesh.Trimesh) -> list[dict]:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    bounds = mesh.bounds
    height = float(bounds[1, 1] - bounds[0, 1])
    # Search the neck region below the chin for the narrowest horizontal cross-section (neck waist),
    # then step slightly down toward the collar base so necklaces rest naturally on the neck/clavicle.
    y_low = float(bounds[0, 1] + height * 0.16)
    y_high = float(bounds[0, 1] + height * 0.34)
    best_y = float(bounds[0, 1] + height * 0.23)
    best_span = float("inf")
    for y_cand in np.linspace(y_low, y_high, 12):
        slab = vertices[np.abs(vertices[:, 1] - y_cand) <= max(4.0, height * 0.025)]
        if len(slab) < 20:
            continue
        span_x = float(np.quantile(slab[:, 0], 0.95) - np.quantile(slab[:, 0], 0.05))
        if span_x < best_span:
            best_span = span_x
            best_y = float(y_cand)
    target_y = max(float(bounds[0, 1] + height * 0.14), best_y - 12.0)
    band = vertices[np.abs(vertices[:, 1] - target_y) <= max(4.0, height * 0.03)]
    if len(band) < 24:
        band = vertices[
            (vertices[:, 1] >= bounds[0, 1] + height * 0.15)
            & (vertices[:, 1] <= bounds[0, 1] + height * 0.35)
        ]
    center_x = float(np.median(band[:, 0]))
    center_z = float(np.median(band[:, 2]))
    radius_x = max(float(np.quantile(np.abs(band[:, 0] - center_x), 0.9)), 1.0)
    radius_z = max(float(np.quantile(np.abs(band[:, 2] - center_z), 0.9)), 1.0)
    anchors = []
    for angle in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
        target = np.asarray(
            [
                center_x + radius_x * np.cos(angle),
                target_y,
                center_z + radius_z * np.sin(angle),
            ],
            dtype=np.float64,
        )
        anchors.append(_surface_frame(mesh, target))
    return anchors


def solve_ear_anchors(
    session_dir: Path,
    manual_overrides: dict | None = None,
    delete_annotations: dict | None = None,
) -> dict:
    reconstructed_path = session_dir / "reconstructed.glb"
    head_mesh = None
    if reconstructed_path.is_file():
        reconstructed = trimesh.load(reconstructed_path, force="scene")
        head_mesh = reconstructed.geometry.get("head_skin")
        if head_mesh is None:
            raise ValueError(
                f"Reconstructed avatar at {reconstructed_path} has no head_skin mesh."
            )
    if manual_overrides or delete_annotations:
        save_manual_annotations(
            session_dir,
            manual_overrides or {},
            delete_annotations=delete_annotations,
        )
    provider = get_active_ear_landmark_provider(
        session_dir,
        template_factory=get_active_template,
    )
    canonical = (
        provider.landmarks_for_mesh(head_mesh)
        if head_mesh is not None
        else provider.landmarks_for_mesh(
            trimesh.Trimesh()
        )
    )

    solved: dict = {
        "template_used": provider.provider_name,
        "units": "mm",
        "ears": {"left": {}, "right": {}},
        "nose": {},
        "neck": {},
    }
    appearance_path = session_dir / "appearance.json"
    appearance = (
        json.loads(appearance_path.read_text(encoding="utf-8"))
        if appearance_path.is_file()
        else {}
    )
    photo_anchors = appearance.get("photo_anchors_2d")
    projection = appearance.get("photo_projection")

    for side in ("left", "right"):
        side_src = canonical[side]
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
                **(
                    {"ear_attachment": landmarks_out["ear_attachment"]}
                    if "ear_attachment" in landmarks_out
                    else {}
                ),
                **(
                    {"helix_reference": landmarks_out["helix_reference"]}
                    if "helix_reference" in landmarks_out
                    else {}
                ),
            },
        }
        if isinstance(photo_anchors, dict) and isinstance(projection, list):
            for target, landmark_name in (("lobe", "lobe_tip"), ("helix", "helix_apex")):
                manual = (manual_overrides or {}).get(side, {}).get(landmark_name)
                if manual is None:
                    continue
                x, y, z = (float(value) for value in manual["position_xyz"])
                u = x * projection[0][0] + y * projection[1][0] + z * projection[2][0] + projection[3][0]
                v = x * projection[0][1] + y * projection[1][1] + z * projection[2][1] + projection[3][1]
                photo_anchors[side][target] = [
                    round(float(np.clip(u, 0.01, 0.99)), 6),
                    round(float(np.clip(v, 0.01, 0.99)), 6),
                ]

    if reconstructed_path.is_file() and head_mesh is not None:
        solved["nose"] = _nose_anchors(head_mesh, session_dir)
        solved["neck"] = {"neck_chain_curve": _neck_chain_anchors(head_mesh)}
    for category in ("nose", "neck"):
        category_overrides = (manual_overrides or {}).get(category, {})
        for anchor_name, value in category_overrides.items():
            if anchor_name not in solved[category]:
                continue
            if category == "neck" and anchor_name == "neck_chain_curve":
                if isinstance(value, list) and len(value) == len(solved[category][anchor_name]):
                    solved[category][anchor_name] = value
                continue
            if isinstance(value, dict):
                solved[category][anchor_name].update(value)

    solved["photo_anchors_2d"] = photo_anchors
    out_path = session_dir / "ear_anchors.json"
    out_path.write_text(json.dumps(solved, indent=2), encoding="utf-8")
    return solved
