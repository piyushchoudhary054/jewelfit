"""Modular ear-landmark providers with manual annotation support."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import json
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from pipeline.templates.flame_adapter import get_active_template


class EarLandmarkProvider(Protocol):
    provider_name: str

    def landmarks_for_mesh(self, mesh: trimesh.Trimesh) -> dict:
        ...


class TemplateEarLandmarkProvider:
    provider_name = "template_ear_landmarks"

    def __init__(self, template_factory=None) -> None:
        self.template_factory = template_factory

    def landmarks_for_mesh(self, mesh: trimesh.Trimesh) -> dict:
        factory = self.template_factory or get_active_template
        template = factory()
        self.provider_name = template.template_name
        if len(mesh.vertices) == 0:
            return template.default_ear_landmarks()
        solver = getattr(template, "ear_landmarks_for_mesh", None)
        if callable(solver):
            return solver(mesh, offset_mm=0.3)
        return template.default_ear_landmarks()


def _orthonormalize(normal: np.ndarray, up_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normal = normal / max(float(np.linalg.norm(normal)), 1e-8)
    up = up_hint - np.dot(up_hint, normal) * normal
    if np.linalg.norm(up) < 1e-6:
        up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
        up -= np.dot(up, normal) * normal
    up /= max(float(np.linalg.norm(up)), 1e-8)
    return normal, up


def _snap_manual_annotation(
    mesh: trimesh.Trimesh,
    point: np.ndarray,
) -> dict:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    distance, index = cKDTree(vertices).query(point)
    normal, up = _orthonormalize(
        normals[int(index)],
        np.asarray([0.0, 1.0, 0.0], dtype=np.float64),
    )
    position = vertices[int(index)] + normal * 0.3
    confidence = float(np.clip(1.0 - distance / 3.0, 0.0, 1.0))
    return {
        "position_xyz": position.round(3).tolist(),
        "normal_xyz": normal.round(5).tolist(),
        "up_xyz": up.round(5).tolist(),
        "surface_vertex_index": int(index),
        "distance_to_target_mm": round(float(distance), 3),
        "confidence": round(confidence, 4),
        "source": "manual",
    }


class ManualEarLandmarkProvider:
    provider_name = "manual_ear_annotations"

    def __init__(
        self,
        session_dir: Path,
        template_factory=get_active_template,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.annotations_path = self.session_dir / "ear_annotations.json"
        self.fallback = TemplateEarLandmarkProvider(template_factory)

    def landmarks_for_mesh(self, mesh: trimesh.Trimesh) -> dict:
        canonical = self.fallback.landmarks_for_mesh(mesh)
        if not self.annotations_path.is_file():
            return canonical
        document = json.loads(self.annotations_path.read_text(encoding="utf-8"))
        annotations = document.get("annotations", {})
        for side in ("left", "right"):
            canonical.setdefault(side, {})
            for name, annotation in annotations.get(side, {}).items():
                position = annotation.get("position_xyz")
                if not isinstance(position, list) or len(position) != 3:
                    continue
                resolved = _snap_manual_annotation(
                    mesh,
                    np.asarray(position, dtype=np.float64),
                )
                canonical[side][name] = resolved
                annotations[side][name] = resolved
        self.annotations_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "provider": self.provider_name,
                    "annotations": annotations,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return canonical


def save_manual_annotations(
    session_dir: Path,
    overrides: dict,
    delete_annotations: dict | None = None,
) -> None:
    session_dir = Path(session_dir)
    path = session_dir / "ear_annotations.json"
    document = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else {"version": 1, "provider": "manual_ear_annotations", "annotations": {}}
    )
    annotations = document.setdefault("annotations", {})
    for side in ("left", "right"):
        side_annotations = annotations.setdefault(side, {})
        for name, value in (overrides.get(side, {}) or {}).items():
            position = value.get("position_xyz") if isinstance(value, dict) else None
            if isinstance(position, list) and len(position) == 3:
                side_annotations[name] = {
                    "position_xyz": [float(v) for v in position],
                    "source": "manual",
                }
        delete_names = (delete_annotations or {}).get(side, [])
        if isinstance(delete_names, str):
            delete_names = [delete_names]
        for name in delete_names:
            side_annotations.pop(name, None)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def get_active_ear_landmark_provider(
    session_dir: Path,
    template_factory=get_active_template,
) -> EarLandmarkProvider:
    annotations_path = Path(session_dir) / "ear_annotations.json"
    if annotations_path.is_file():
        return ManualEarLandmarkProvider(session_dir, template_factory)
    return TemplateEarLandmarkProvider(template_factory)
