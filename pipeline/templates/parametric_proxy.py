"""License-free detailed head and ear template with optional face fitting."""

from __future__ import annotations

import numpy as np
import trimesh
from numpy.typing import NDArray

from pipeline.landmarks.face_mesh import FACE_OVAL_INDICES
from pipeline.templates.base import HeadEarTemplateInterface
from scripts.generate_synthetic_data import build_head_and_ears


def _head_mesh() -> trimesh.Trimesh:
    head = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    vertices = np.asarray(head.vertices, dtype=np.float64).copy()
    x = vertices[:, 0] * 75.0
    y = vertices[:, 1] * 102.0
    z = vertices[:, 2] * 92.0

    jaw_blend = np.clip((y + 27.0) / 55.0, 0.0, 1.0)
    x *= 0.77 + 0.23 * jaw_blend
    front = np.clip(z / 18.0, 0.0, 1.0)

    nose_bridge = 15.0 * np.exp(-((x / 8.0) ** 2) - (((y - 5.0) / 25.0) ** 2))
    nose_tip = 19.0 * np.exp(-((x / 10.0) ** 2) - (((y + 3.0) / 10.0) ** 2))
    cheeks = 4.0 * np.exp(-(((np.abs(x) - 30.0) / 14.0) ** 2) - ((y / 17.0) ** 2))
    eye_sockets = -3.0 * np.exp(
        -(((np.abs(x) - 22.0) / 9.0) ** 2) - (((y - 27.0) / 7.0) ** 2)
    )
    mouth = 2.5 * np.exp(-((x / 19.0) ** 2) - (((y + 28.0) / 7.0) ** 2))
    chin = 4.0 * np.exp(-((x / 24.0) ** 2) - (((y + 50.0) / 13.0) ** 2))
    z += front * (nose_bridge + nose_tip + cheeks + eye_sockets + mouth + chin)

    head.vertices = np.column_stack((x, y, z))
    head.fix_normals()
    return head


def _ear_mesh(side: float) -> trimesh.Trimesh:
    ear = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    unit = np.asarray(ear.vertices, dtype=np.float64).copy()
    local_x = unit[:, 0] * 8.5
    local_y = unit[:, 1] * 30.0
    local_z = unit[:, 2] * 17.0

    radial = np.sqrt((local_y / 30.0) ** 2 + (local_z / 17.0) ** 2)
    concha = np.exp(-(((local_y + 5.0) / 9.0) ** 2) - ((local_z / 7.0) ** 2))
    helix_ridge = np.exp(-(((radial - 0.72) / 0.12) ** 2))
    antihelix_ridge = np.exp(
        -(((local_y - 4.0) / 14.0) ** 2) - (((local_z - 1.0) / 5.0) ** 2)
    )
    local_x += 2.5 * helix_ridge + 1.5 * antihelix_ridge - 2.8 * concha

    ear.vertices = np.column_stack(
        (side * (76.0 + local_x), local_y - 5.0, local_z - 8.0)
    )
    if side < 0:
        ear.invert()
    ear.fix_normals()
    return ear


def _fit_face_landmarks(
    mesh: trimesh.Trimesh,
    landmarks: NDArray[np.float64],
) -> None:
    points = np.asarray(landmarks, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 478:
        raise ValueError("Face fitting requires 478 3D MediaPipe landmarks.")
    if not np.isfinite(points).all():
        raise ValueError("Face landmarks contain non-finite coordinates.")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    front_indices = np.flatnonzero(vertices[:, 2] > 0.0)
    front_xy = vertices[front_indices, :2]
    nearest_indices = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), 64):
        batch = points[start : start + 64, :2]
        distances = np.sum((batch[:, None, :] - front_xy[None, :, :]) ** 2, axis=2)
        nearest_indices[start : start + len(batch)] = np.argmin(distances, axis=1)

    source_indices = front_indices[nearest_indices]
    source_vertices = vertices[source_indices]
    eye_center_z = float((points[33, 2] + points[263, 2]) * 0.5)
    eye_base_z = float((source_vertices[33, 2] + source_vertices[263, 2]) * 0.5)
    targets = points.copy()
    targets[:, 2] = eye_base_z + (points[:, 2] - eye_center_z)
    displacements = targets - source_vertices

    sigma = 8.0
    for start in range(0, len(front_indices), 128):
        batch_indices = front_indices[start : start + 128]
        batch_xy = vertices[batch_indices, :2]
        distances = np.sum((batch_xy[:, None, :] - points[None, :, :2]) ** 2, axis=2)
        weights = np.exp(-distances / (2.0 * sigma * sigma))
        total_weight = weights.sum(axis=1)
        strength = np.clip(weights.max(axis=1) / 0.08, 0.0, 1.0)
        offsets = (weights @ displacements) / np.maximum(total_weight[:, None], 1e-12)
        vertices[batch_indices] += offsets * strength[:, None]

    mesh.vertices = vertices
    mesh.fix_normals()


def _points_inside_polygon(
    points: NDArray[np.float64],
    polygon: NDArray[np.float64],
) -> NDArray[np.bool_]:
    x = points[:, 0]
    y = points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    previous = polygon[-1]
    for current in polygon:
        crosses_y = (current[1] > y) != (previous[1] > y)
        crossing_x = (
            (previous[0] - current[0])
            * (y - current[1])
            / (previous[1] - current[1] + np.finfo(np.float64).eps)
            + current[0]
        )
        inside ^= crosses_y & (x < crossing_x)
        previous = current
    return inside


def _remove_occluding_front_faces(
    mesh: trimesh.Trimesh,
    face_landmarks: NDArray[np.float64],
) -> None:
    triangles = np.asarray(mesh.vertices, dtype=np.float64)[mesh.faces]
    face_oval = np.asarray(face_landmarks, dtype=np.float64)[
        np.asarray(FACE_OVAL_INDICES), :2
    ]
    trim_contour = face_oval
    triangle_centers = triangles[:, :, :2].mean(axis=1)
    centers_inside_face = _points_inside_polygon(triangle_centers, trim_contour)
    vertices_inside_face = _points_inside_polygon(
        triangles[:, :, :2].reshape(-1, 2),
        trim_contour,
    ).reshape(-1, 3).any(axis=1)
    remove_faces = (
        (triangles[:, :, 2].max(axis=1) > 10.0)
        & (centers_inside_face | vertices_inside_face)
    )
    mesh.update_faces(~remove_faces)
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()


class ParametricHeadEarProxy(HeadEarTemplateInterface):
    @property
    def template_name(self) -> str:
        return "detailed_parametric_head_ear_v2"

    def generate_mesh(self, shape_params: dict | None = None) -> trimesh.Trimesh:
        parts = [_head_mesh(), _ear_mesh(-1.0), _ear_mesh(1.0)]
        for side in (-1.0, 1.0):
            tragus = trimesh.creation.icosphere(subdivisions=2, radius=4.2)
            tragus.apply_translation([side * 79.5, -8.0, 5.5])
            parts.append(tragus)
        combined = trimesh.util.concatenate(parts)
        if not isinstance(combined, trimesh.Trimesh):
            raise TypeError("Could not combine the detailed head and ear meshes.")
        mesh = combined

        if shape_params:
            face_landmarks = shape_params.get("face_landmarks_xyz")
            if face_landmarks is not None:
                _fit_face_landmarks(
                    mesh,
                    np.asarray(face_landmarks, dtype=np.float64),
                )
                _remove_occluding_front_faces(
                    mesh,
                    np.asarray(face_landmarks, dtype=np.float64),
                )
        if shape_params and "scale" in shape_params:
            mesh.apply_scale(float(shape_params["scale"]))
        return mesh

    def default_ear_landmarks(self) -> dict:
        _, anchors = build_head_and_ears()
        return anchors
