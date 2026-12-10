"""Build ear-clear fitted 3D hair from the reconstructed head surface."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import trimesh


def _hair_material(color_rgb: list[int]) -> trimesh.visual.material.PBRMaterial:
    color = np.asarray(color_rgb, dtype=np.int64).clip(0, 255).tolist()
    return trimesh.visual.material.PBRMaterial(
        name="sculpted_hair",
        baseColorFactor=color + [255],
        metallicFactor=0.0,
        roughnessFactor=0.58,
    )


def _tucked_locks(side: float) -> trimesh.Trimesh:
    segments = 20
    ring_size = 12
    y_values = np.linspace(13.0, -112.0, segments)
    vertices = []
    for y in y_values:
        t = (13.0 - y) / 125.0
        center_x = side * (91.0 + 6.0 * np.sin(t * np.pi))
        center_z = -96.0 - 4.0 * np.sin(t * np.pi)
        radius_x = 8.0 * (1.0 - 0.2 * t)
        radius_z = 10.0 * (1.0 - 0.15 * t)
        for angle in np.linspace(0.0, 2.0 * np.pi, ring_size, endpoint=False):
            vertices.append(
                [
                    center_x + side * radius_x * np.cos(angle),
                    y,
                    center_z + radius_z * np.sin(angle),
                ]
            )
    faces = []
    for row in range(segments - 1):
        for column in range(ring_size):
            following = (column + 1) % ring_size
            a = row * ring_size + column
            b = row * ring_size + following
            c = (row + 1) * ring_size + following
            d = (row + 1) * ring_size + column
            faces.extend(((a, b, d), (b, c, d)))
    lock = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    lock.fix_normals()
    return lock


def build_hair_mesh(
    head_mesh: trimesh.Trimesh,
    hair_length: str,
    hair_color_rgb: list[int] | tuple[int, int, int] | None = None,
) -> trimesh.Trimesh:
    if hair_length not in {"short", "long"}:
        raise ValueError("hair_length must be 'short' or 'long'.")
    vertices = np.asarray(head_mesh.vertices, dtype=np.float64)
    faces = np.asarray(head_mesh.faces, dtype=np.int64)
    centers = vertices[faces].mean(axis=1)
    x, y, z = centers.T
    hairline = 50.0 - 0.58 * np.clip(-z, 0.0, 120.0)
    ear_clearance = (
        (np.abs(x) > 56.0)
        & (y > -48.0)
        & (y < 34.0)
        & (z > -118.0)
    )
    cap_faces = faces[(y > hairline) & ~ear_clearance]
    if len(cap_faces) < 100:
        raise ValueError("The reconstructed head has insufficient scalp surface for a hair cap.")

    normals = np.asarray(head_mesh.vertex_normals, dtype=np.float64).copy()
    invalid_normals = np.linalg.norm(normals, axis=1) < 1e-8
    if np.any(invalid_normals):
        fallback = vertices - np.asarray(head_mesh.centroid, dtype=np.float64)
        fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-8)
        normals[invalid_normals] = fallback[invalid_normals]
    cap = trimesh.Trimesh(
        vertices=vertices + normals * 1.2,
        faces=cap_faces,
        process=False,
    )
    cap.remove_unreferenced_vertices()
    cap.fix_normals()

    pieces = [cap]
    if hair_length == "long":
        pieces.extend((_tucked_locks(-1.0), _tucked_locks(1.0)))
    hair = trimesh.util.concatenate(pieces)
    hair.visual = trimesh.visual.TextureVisuals(
        material=_hair_material(list(hair_color_rgb or [48, 34, 27]))
    )
    return hair


def replace_scene_hairstyle(
    scene: trimesh.Scene,
    selection: str,
    appearance: dict,
) -> str:
    if selection not in {"auto", "short", "long"}:
        raise ValueError("Hairstyle must be 'auto', 'short', or 'long'.")
    head_mesh = scene.geometry.get("head_skin")
    if head_mesh is None:
        raise ValueError("The reconstructed scene does not contain head_skin.")
    if "hair_mesh" in scene.geometry:
        scene.delete_geometry("hair_mesh")
    applied = appearance.get("hair_length", "short") if selection == "auto" else selection
    color = appearance.get("hair_color_rgb", [48, 34, 27])
    scene.add_geometry(
        build_hair_mesh(head_mesh, applied, color),
        node_name="hair_mesh",
        geom_name="hair_mesh",
    )
    return applied
