"""Build ear-clear fitted 3D hair from the reconstructed head surface."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import trimesh


DEFAULT_DARK_HAIR_RGB = [22, 20, 20]


def _hair_material(hair_rgb: list[int] | tuple[int, int, int] | None) -> trimesh.visual.material.PBRMaterial:
    color = [int(value) for value in (hair_rgb or DEFAULT_DARK_HAIR_RGB)]
    if len(color) != 3 or any(value < 0 or value > 255 for value in color):
        raise ValueError("hair_rgb must contain three RGB channels in [0, 255].")
    return trimesh.visual.material.PBRMaterial(
        name="sampled_hair",
        baseColorFactor=color + [255],
        metallicFactor=0.0,
        roughnessFactor=0.68,
    )


def build_hair_mesh(
    head_mesh: trimesh.Trimesh,
    hair_length: str,
    brow_top_y: float | None = None,
    hair_rgb: list[int] | tuple[int, int, int] | None = None,
    hair_volume_mm: float | None = None,
    hairline_above_brow_mm: float | None = None,
) -> trimesh.Trimesh:
    if hair_length not in {"short", "long"}:
        raise ValueError("hair_length must be 'short' or 'long'.")
    if brow_top_y is not None and not np.isfinite(brow_top_y):
        raise ValueError("brow_top_y must be finite.")
    crown_volume = (
        8.0
        if hair_volume_mm is None
        else float(hair_volume_mm)
    )
    if not np.isfinite(crown_volume) or crown_volume < 3.0 or crown_volume > 12.0:
        raise ValueError("hair_volume_mm must be finite and within 3.0-12.0 mm.")
    vertices = np.asarray(head_mesh.vertices, dtype=np.float64)
    faces = np.asarray(head_mesh.faces, dtype=np.int64)
    centers = vertices[faces].mean(axis=1)
    x, y, z = centers.T
    brow_top = float(brow_top_y) if brow_top_y is not None else 24.0
    hairline_offset = (
        float(np.clip(hairline_above_brow_mm, 16.0, 44.0))
        if hairline_above_brow_mm is not None and np.isfinite(hairline_above_brow_mm)
        else 22.0
    )
    # Smooth forehead hairline respecting y >= brow_top + 16 mm, dipping cleanly behind ears
    front_hairline = np.maximum(
        brow_top + 16.0,
        brow_top + hairline_offset + 0.0020 * (x ** 2),
    )
    back_drop = 0.42 * np.clip(-z - 28.0, 0.0, 130.0)
    hairline = front_hairline - back_drop
    forehead_guard = (z <= -10.0) | (y >= brow_top + 16.0)
    scalp_region = (y >= hairline) & forehead_guard
    if hair_length == "long":
        nape_curve = front_hairline - 0.62 * np.clip(-z - 28.0, 0.0, 145.0)
        scalp_region |= (y >= np.maximum(nape_curve, brow_top - 55.0)) & forehead_guard
    ear_clearance = (
        (np.abs(x) > 56.0)
        & (y > -48.0)
        & (y < 32.0)
        & (z > -90.0)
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
    raw_uvs = vertices[used_vertices]
    raw_normals = normals[used_vertices]
    # Weld coincident UV-seam vertices (e.g. x=0 midline) so seam edges are not treated as boundaries
    _, unique_pos_idx, weld_inverse = np.unique(
        np.round(raw_uvs, 3),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    uvs = raw_uvs[unique_pos_idx].copy()
    local_normals = np.zeros_like(uvs)
    np.add.at(local_normals, weld_inverse, raw_normals)
    local_normals /= np.maximum(np.linalg.norm(local_normals, axis=1, keepdims=True), 1e-8)

    vertex_map = np.full(len(vertices), -1, dtype=np.int64)
    vertex_map[used_vertices] = weld_inverse
    local_faces = vertex_map[cap_faces]
    # Drop any degenerate triangles collapsed by welding
    non_deg = (
        (local_faces[:, 0] != local_faces[:, 1])
        & (local_faces[:, 1] != local_faces[:, 2])
        & (local_faces[:, 2] != local_faces[:, 0])
    )
    local_faces = local_faces[non_deg]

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

    # Smooth boundary loop along surface to remove sawtooth triangle stepping at the forehead hairline
    boundary_verts = np.unique(boundary_edges.ravel())
    if len(boundary_verts) > 0:
        boundary_adj: dict[int, list[int]] = {}
        for u_idx, v_idx in boundary_edges:
            u_int, v_int = int(u_idx), int(v_idx)
            boundary_adj.setdefault(u_int, []).append(v_int)
            boundary_adj.setdefault(v_int, []).append(u_int)
        for _ in range(3):
            smoothed_uvs = uvs.copy()
            for bv in boundary_verts:
                nbrs = boundary_adj.get(int(bv), [])
                if len(nbrs) >= 2:
                    avg_pos = uvs[nbrs].mean(axis=0)
                    delta = avg_pos - uvs[bv]
                    n_bv = local_normals[bv]
                    # Move only tangentially along scalp surface and respect forehead y >= brow_top + 16 mm
                    tangent_delta = delta - np.dot(delta, n_bv) * n_bv
                    cand = uvs[bv] + 0.45 * tangent_delta
                    if cand[2] > -10.0 and cand[1] < brow_top + 16.0:
                        cand[1] = brow_top + 16.0
                    smoothed_uvs[bv] = cand
            uvs = smoothed_uvs

        from scipy.spatial import cKDTree

        boundary_dists = cKDTree(uvs[boundary_verts]).query(uvs)[0]
    else:
        boundary_dists = np.full(len(uvs), 30.0, dtype=np.float64)

    # Crown lift: +8 mm at front-top crown, tapering smoothly to +3 mm minimum at hairline, sides & nape
    min_offset_mm = 3.0
    vx, vy, vz = uvs.T
    top_y = max(float(vy.max()), brow_top + 40.0)
    base_y = float(np.percentile(vy, 10))
    height_frac = np.clip((vy - base_y) / max(top_y - base_y, 25.0), 0.0, 1.0)
    front_top_z = np.exp(-((vz - 6.0) / 68.0) ** 2)
    side_taper = np.exp(-((vx / 62.0) ** 2))
    boundary_fade = np.clip(boundary_dists / 18.0, 0.0, 1.0)
    crown_weight = (height_frac ** 0.75) * (0.35 + 0.65 * front_top_z) * side_taper * boundary_fade

    lift_span = max(crown_volume - min_offset_mm, 0.0)
    base_thickness = min_offset_mm + lift_span * crown_weight

    # Subtle controlled organic sculpted volume displacement (interior only so hairline stays crisp)
    organic_wave = (
        0.75 * np.sin(0.085 * vx + 0.045 * vz) * np.cos(0.065 * vz - 0.035 * vx)
        + 0.40 * np.sin(0.14 * vx - 0.085 * vy)
    )
    organic_fade = np.clip((boundary_dists - 6.0) / 16.0, 0.0, 1.0)
    per_vertex_volume = np.maximum(
        min_offset_mm,
        base_thickness + organic_wave * organic_fade,
    )

    inner_vertices = uvs + local_normals * 0.1
    outer_vertices = uvs + local_normals * per_vertex_volume[:, None]

    # Mildly relax outer shell vertices for sculptural flow while preserving >= 3.0 mm clearance
    outer_adj: list[set[int]] = [set() for _ in range(len(uvs))]
    for f0, f1, f2 in local_faces:
        outer_adj[int(f0)].update((int(f1), int(f2)))
        outer_adj[int(f1)].update((int(f0), int(f2)))
        outer_adj[int(f2)].update((int(f0), int(f1)))
    is_boundary = np.zeros(len(uvs), dtype=bool)
    if len(boundary_verts) > 0:
        is_boundary[boundary_verts] = True
    for _ in range(2):
        relaxed = outer_vertices.copy()
        for vi in range(len(uvs)):
            if is_boundary[vi] or not outer_adj[vi]:
                continue
            nbr_mean = outer_vertices[list(outer_adj[vi])].mean(axis=0)
            cand = outer_vertices[vi] * 0.65 + nbr_mean * 0.35
            radial_clearance = float(np.dot(cand - uvs[vi], local_normals[vi]))
            if radial_clearance < min_offset_mm:
                cand += local_normals[vi] * (min_offset_mm - radial_clearance)
            relaxed[vi] = cand
        outer_vertices = relaxed
    n_vert = len(uvs)
    edge_start = boundary_edges[:, 0]
    edge_end = boundary_edges[:, 1]
    side_faces = np.concatenate(
        (
            np.column_stack((edge_start, edge_end, edge_end + n_vert)),
            np.column_stack((edge_start, edge_end + n_vert, edge_start + n_vert)),
        ),
        axis=0,
    )
    faces = np.vstack(
        (
            local_faces[:, ::-1],
            local_faces + n_vert,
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
    hair.metadata["hair_geometry_uncertainty"] = "sculpted_shell_with_sampled_hairline"
    hair.metadata["hair_volume_mm"] = crown_volume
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
            hair_volume_mm=appearance.get("hair_volume_mm"),
            hairline_above_brow_mm=appearance.get("hairline_above_brow_mm"),
        ),
        node_name="hair_mesh",
        geom_name="hair_mesh",
    )
    return applied
