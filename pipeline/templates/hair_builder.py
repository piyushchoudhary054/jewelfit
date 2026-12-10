"""Build ear-clear fitted 3D hair from the reconstructed head surface."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import trimesh


_DARK_HAIR = [28, 24, 22]


def _hair_material() -> trimesh.visual.material.PBRMaterial:
    return trimesh.visual.material.PBRMaterial(
        name="sculpted_hair",
        baseColorFactor=_DARK_HAIR + [255],
        metallicFactor=0.0,
        roughnessFactor=0.58,
    )


def build_hair_mesh(
    head_mesh: trimesh.Trimesh,
    hair_length: str,
) -> trimesh.Trimesh:
    if hair_length not in {"short", "long"}:
        raise ValueError("hair_length must be 'short' or 'long'.")
    vertices = np.asarray(head_mesh.vertices, dtype=np.float64)
    faces = np.asarray(head_mesh.faces, dtype=np.int64)
    centers = vertices[faces].mean(axis=1)
    x, y, z = centers.T
    hairline = 50.0 - 0.58 * np.clip(-z, 0.0, 120.0)
    scalp_region = y > hairline
    if hair_length == "long":
        scalp_region |= (z < -78.0) & (y > -100.0)
    ear_clearance = (
        (np.abs(x) > 56.0)
        & (y > -48.0)
        & (y < 34.0)
        & (z > -118.0)
    )
    cap_faces = faces[scalp_region & ~ear_clearance]
    if len(cap_faces) < 100:
        raise ValueError("The reconstructed head has insufficient scalp surface for a hair cap.")

    normals = np.asarray(head_mesh.vertex_normals, dtype=np.float64).copy()
    invalid_normals = np.linalg.norm(normals, axis=1) < 1e-8
    if np.any(invalid_normals):
        fallback = vertices - np.asarray(head_mesh.centroid, dtype=np.float64)
        fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-8)
        normals[invalid_normals] = fallback[invalid_normals]
    cap = trimesh.Trimesh(
        vertices=vertices + normals * 0.4,
        faces=cap_faces,
        process=False,
    )
    cap.remove_unreferenced_vertices()
    cap.fix_normals()

    hair = cap
    hair.visual = trimesh.visual.TextureVisuals(material=_hair_material())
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
    scene.add_geometry(
        build_hair_mesh(head_mesh, applied),
        node_name="hair_mesh",
        geom_name="hair_mesh",
    )
    return applied
