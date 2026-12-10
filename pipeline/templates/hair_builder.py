"""Build ear-clear fitted 3D hair from the reconstructed head surface."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import trimesh


def _hair_material(hair_rgb: list[int] | tuple[int, int, int] | None) -> trimesh.visual.material.PBRMaterial:
    color = [int(value) for value in (hair_rgb or [48, 34, 30])]
    if len(color) != 3 or any(value < 0 or value > 255 for value in color):
        raise ValueError("hair_rgb must contain three RGB channels in [0, 255].")
    return trimesh.visual.material.PBRMaterial(
        name="sampled_hair",
        baseColorFactor=color + [255],
        metallicFactor=0.0,
        roughnessFactor=0.65,
    )


def build_hair_mesh(
    head_mesh: trimesh.Trimesh,
    hair_length: str,
    brow_top_y: float | None = None,
    hair_rgb: list[int] | tuple[int, int, int] | None = None,
) -> trimesh.Trimesh:
    if hair_length not in {"short", "long"}:
        raise ValueError("hair_length must be 'short' or 'long'.")
    if brow_top_y is not None and not np.isfinite(brow_top_y):
        raise ValueError("brow_top_y must be finite.")
    vertices = np.asarray(head_mesh.vertices, dtype=np.float64)
    faces = np.asarray(head_mesh.faces, dtype=np.int64)
    centers = vertices[faces].mean(axis=1)
    x, y, z = centers.T
    brow_top = float(brow_top_y) if brow_top_y is not None else 24.0
    front_hairline = brow_top + 18.0
    hairline = front_hairline - 0.58 * np.clip(-z, 0.0, 120.0)
    scalp_region = y > hairline
    if hair_length == "long":
        scalp_region |= (z < -78.0) & (y > brow_top - 55.0)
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
    used_vertices = np.unique(cap_faces)
    vertex_map = np.full(len(vertices), -1, dtype=np.int64)
    vertex_map[used_vertices] = np.arange(len(used_vertices), dtype=np.int64)
    local_faces = vertex_map[cap_faces]
    inner_vertices = vertices[used_vertices] + normals[used_vertices] * 0.1
    outer_vertices = vertices[used_vertices] + normals[used_vertices] * 2.5

    directed_edges = np.concatenate(
        (local_faces[:, [0, 1]], local_faces[:, [1, 2]], local_faces[:, [2, 0]]),
        axis=0,
    )
    _, edge_inverse, edge_counts = np.unique(
        np.sort(directed_edges, axis=1),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    boundary_edges = directed_edges[edge_counts[edge_inverse] == 1]
    edge_start = boundary_edges[:, 0]
    edge_end = boundary_edges[:, 1]
    side_faces = np.concatenate(
        (
            np.column_stack((edge_start, edge_end, edge_end + len(used_vertices))),
            np.column_stack((edge_start, edge_end + len(used_vertices), edge_start + len(used_vertices))),
        ),
        axis=0,
    )
    faces = np.vstack(
        (
            local_faces[:, ::-1],
            local_faces + len(used_vertices),
            side_faces,
        )
    )
    hair = trimesh.Trimesh(
        vertices=np.vstack((inner_vertices, outer_vertices)),
        faces=faces,
        process=False,
    )
    hair.fix_normals()
    hair.visual = trimesh.visual.TextureVisuals(material=_hair_material(hair_rgb))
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
        build_hair_mesh(
            head_mesh,
            applied,
            brow_top_y=appearance.get("brow_top_y"),
            hair_rgb=appearance.get("hair_color_rgb"),
        ),
        node_name="hair_mesh",
        geom_name="hair_mesh",
    )
    return applied
