"""Project one captured face texture onto the unified reconstructed head mesh."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import uuid

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter
import trimesh

from pipeline.landmarks.appearance_analyzer import sample_skin_color
from pipeline.landmarks.face_mesh import FACE_OVAL_INDICES, FaceLandmarkObservation


TEXTURE_SIZE = 1024
CLAMP_TO_EDGE = 33071
GLB_MAGIC = b"glTF"
JSON_CHUNK_TYPE = 0x4E4F534A


def _upright_image_uvs(
    image_uvs: NDArray[np.float64],
    top_index: int,
    bottom_index: int,
) -> tuple[NDArray[np.float64], bool]:
    top_y = float(image_uvs[top_index, 1])
    bottom_y = float(image_uvs[bottom_index, 1])
    if top_y < 0.45 and bottom_y > 0.55:
        return image_uvs, False
    if top_y > 0.55 and bottom_y < 0.45:
        corrected = image_uvs.copy()
        corrected[:, 1] = 1.0 - corrected[:, 1]
        corrected_top = float(corrected[top_index, 1])
        corrected_bottom = float(corrected[bottom_index, 1])
        if corrected_top < 0.45 and corrected_bottom > 0.55:
            return corrected, True
    raise ValueError(
        "Face texture orientation check failed: forehead must map above chin."
    )


def _vertex_image_uvs(
    vertices: NDArray[np.float64],
    observation: FaceLandmarkObservation,
) -> NDArray[np.float64]:
    points = np.asarray(observation.points_xyz, dtype=np.float64)
    photo_uvs = np.asarray(observation.normalized_xyz[:, :2], dtype=np.float64)
    design = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    projection, _, rank, _ = np.linalg.lstsq(design, photo_uvs, rcond=None)
    if rank < 4:
        raise ValueError("Face texture projection has insufficient 3D landmark variation.")
    front_face = (vertices[:, 2] > -15.0) & (np.abs(vertices[:, 0]) < 80.0)
    if np.count_nonzero(front_face) < 10:
        raise ValueError("Reconstructed head has too few front-facing vertices for UV checks.")
    front_indices = np.flatnonzero(front_face)
    top_index = int(front_indices[np.argmax(vertices[front_indices, 1])])
    bottom_index = int(front_indices[np.argmin(vertices[front_indices, 1])])
    projected = np.column_stack((vertices, np.ones(len(vertices)))) @ projection
    _, was_flipped = _upright_image_uvs(projected, top_index, bottom_index)
    if was_flipped:
        projected[:, 1] = 1.0 - projected[:, 1]
    skin_only = (vertices[:, 2] < -35.0) | (np.abs(vertices[:, 0]) > 90.0)
    projected[skin_only] = [0.002, 0.002]
    return np.clip(projected, 0.0, 1.0)


def _head_atlas_uvs(
    vertices: NDArray[np.float64],
    observation: FaceLandmarkObservation,
) -> NDArray[np.float64]:
    image_uvs = _vertex_image_uvs(vertices, observation)
    x, y, z = vertices.T
    front = (z > -15.0) & (np.abs(x) < 80.0)
    spherical = np.empty_like(image_uvs)
    spherical[:, 0] = 0.5 + np.arctan2(x, z) / (2.0 * np.pi)
    y_min, y_max = float(y.min()), float(y.max())
    spherical[:, 1] = (
        (y_max - y) / max(y_max - y_min, 1e-8)
        if y_max > y_min
        else 0.5
    )
    atlas = image_uvs.copy()
    atlas[~front] = spherical[~front]
    return np.clip(atlas, 1e-5, 1.0 - 1e-5)


def _feature_fill(
    texture: NDArray[np.uint8],
    landmarks: NDArray[np.float64],
    skin_rgb: NDArray[np.uint8],
) -> None:
    image = Image.fromarray(texture, mode="RGB")
    draw = ImageDraw.Draw(image)
    scale = TEXTURE_SIZE
    eyes = (
        (33, 160, 158, 133, 153, 144),
        (362, 385, 387, 263, 373, 380),
    )
    eyelid = tuple(int(value) for value in (skin_rgb.astype(float) * [1.035, 1.025, 1.01]).clip(0, 255))
    for contour in eyes:
        draw.polygon(
            [(int(landmarks[index, 0] * scale), int(landmarks[index, 1] * scale)) for index in contour],
            fill=eyelid,
        )
    inner_mouth = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308)
    lip_tone = tuple(
        int(value)
        for value in (skin_rgb.astype(float) * [0.82, 0.58, 0.56]).clip(0, 255)
    )
    draw.polygon(
        [(int(landmarks[index, 0] * scale), int(landmarks[index, 1] * scale)) for index in inner_mouth],
        fill=lip_tone,
    )
    texture[:] = np.asarray(image)


def _full_head_texture(
    source: Image.Image,
    landmarks: NDArray[np.float64],
    skin_rgb: NDArray[np.uint8],
) -> Image.Image:
    base = np.empty((TEXTURE_SIZE, TEXTURE_SIZE, 3), dtype=np.uint8)
    base[:] = skin_rgb
    photo = np.asarray(source.convert("RGB").resize((TEXTURE_SIZE, TEXTURE_SIZE)), dtype=np.uint8)

    mask = Image.new("L", (TEXTURE_SIZE, TEXTURE_SIZE), 0)
    draw = ImageDraw.Draw(mask)
    polygon = [
        (int(np.clip(landmarks[index, 0], 0.0, 1.0) * (TEXTURE_SIZE - 1)),
         int(np.clip(landmarks[index, 1], 0.0, 1.0) * (TEXTURE_SIZE - 1)))
        for index in FACE_OVAL_INDICES
    ]
    draw.polygon(polygon, fill=255)
    feather = np.asarray(mask.filter(ImageFilter.GaussianBlur(radius=48)), dtype=np.float32) / 255.0
    feather = feather[:, :, None]
    texture = np.rint(photo * feather + base * (1.0 - feather)).clip(0, 255).astype(np.uint8)
    _feature_fill(texture, landmarks, skin_rgb)
    return Image.fromarray(texture, mode="RGB")


def _blend_multiview_samples(
    texture: Image.Image,
    vertices: NDArray[np.float64],
    normals: NDArray[np.float64],
    atlas_uvs: NDArray[np.float64],
    observations: list[FaceLandmarkObservation],
    transforms: list[dict],
    skin_rgb: NDArray[np.uint8],
) -> Image.Image:
    if len(observations) < 2 or len(transforms) != len(observations):
        return texture

    vertices_array = np.asarray(vertices, dtype=np.float64)
    normal_array = np.asarray(normals, dtype=np.float64)
    front = transforms[0]
    canonical = (
        (vertices_array - front["translation"])
        @ front["rotation"].T
        / float(front["scale"])
    )
    canonical_normals = normal_array @ front["rotation"].T
    weighted_colors = np.zeros((len(vertices_array), 3), dtype=np.float64)
    total_weights = np.zeros(len(vertices_array), dtype=np.float64)

    for observation, transform in zip(observations, transforms, strict=True):
        points = np.asarray(observation.points_xyz, dtype=np.float64)
        photo_uvs = np.asarray(observation.normalized_xyz[:, :2], dtype=np.float64)
        design = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
        projection, _, rank, _ = np.linalg.lstsq(design, photo_uvs, rcond=None)
        if rank < 4:
            continue
        view_points = (
            float(transform["scale"]) * canonical @ transform["rotation"]
            + transform["translation"]
        )
        view_normals = canonical_normals @ transform["rotation"]
        view_normals /= np.maximum(
            np.linalg.norm(view_normals, axis=1, keepdims=True),
            1e-8,
        )
        uv = np.column_stack((view_points, np.ones(len(view_points)))) @ projection
        valid = (
            (view_normals[:, 2] > 0.0)
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] <= 1.0)
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] <= 1.0)
        )
        if not np.any(valid):
            continue

        with Image.open(observation.image_path) as source:
            source_skin = sample_skin_color(
                source,
                np.asarray(observation.normalized_xyz, dtype=np.float64),
            ).astype(np.float64)
            gains = np.clip(
                skin_rgb.astype(np.float64) / np.maximum(source_skin, 1.0),
                0.75,
                1.35,
            )
            pixels = np.asarray(source.convert("RGB"), dtype=np.float64) * gains
        height, width = pixels.shape[:2]
        x = np.clip(np.rint(uv[:, 0] * (width - 1)).astype(int), 0, width - 1)
        y = np.clip(np.rint(uv[:, 1] * (height - 1)).astype(int), 0, height - 1)
        weights = np.maximum(view_normals[:, 2], 0.0) ** 2
        weighted_colors[valid] += pixels[y[valid], x[valid]] * weights[valid, None]
        total_weights[valid] += weights[valid]

    sampled = total_weights > 1e-6
    if not np.any(sampled):
        return texture
    colors = np.rint(
        weighted_colors[sampled] / total_weights[sampled, None]
    ).clip(0, 255).astype(np.uint8)
    uv = np.asarray(atlas_uvs, dtype=np.float64)[sampled]
    width, height = texture.size
    x = np.clip(np.rint(uv[:, 0] * (width - 1)).astype(int), 0, width - 1)
    y = np.clip(np.rint(uv[:, 1] * (height - 1)).astype(int), 0, height - 1)
    pixels = np.asarray(texture, dtype=np.uint8).copy()
    for px, py, color in zip(x, y, colors, strict=True):
        pixels[py, px] = np.rint(
            pixels[py, px].astype(np.float64) * 0.35
            + color.astype(np.float64) * 0.65
        ).clip(0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB").filter(
        ImageFilter.GaussianBlur(radius=0.8)
    )


def _eyeballs_mesh(observation: FaceLandmarkObservation) -> trimesh.Trimesh:
    points = np.asarray(observation.points_xyz, dtype=np.float64)
    components: list[trimesh.Trimesh] = []
    eye_specs = (
        (33, 133, 159, 145, 468),
        (362, 263, 386, 374, 473),
    )
    colors: list[NDArray[np.uint8]] = []
    vertices_all: list[NDArray[np.float64]] = []
    faces_all: list[NDArray[np.int64]] = []
    vertex_offset = 0
    for outer, inner, upper, lower, iris_index in eye_specs:
        width = float(np.linalg.norm(points[outer] - points[inner]))
        eye_height = max(float(np.linalg.norm(points[upper] - points[lower])), 2.0)
        if width <= 1.0:
            continue
        center = (points[outer] + points[inner]) * 0.5
        center[1] = (points[upper, 1] + points[lower, 1]) * 0.5
        eye_contour = points[[outer, inner, upper, lower]]
        center[2] = float(eye_contour[:, 2].max()) - 1.4
        sclera = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        sclera_vertices = np.asarray(sclera.vertices) * [width * 0.24, eye_height * 0.43, 2.2]
        sclera_vertices += center
        vertices_all.append(sclera_vertices)
        faces_all.append(np.asarray(sclera.faces, dtype=np.int64) + vertex_offset)
        colors.append(np.tile(np.asarray([248, 241, 228, 255], dtype=np.uint8), (len(sclera_vertices), 1)))
        vertex_offset += len(sclera_vertices)

        iris_center = points[iris_index].copy()
        iris_center[2] = center[2] + 2.05
        iris = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        iris_vertices = np.asarray(iris.vertices) * [eye_height * 0.27, eye_height * 0.27, 0.65]
        iris_vertices += iris_center
        vertices_all.append(iris_vertices)
        faces_all.append(np.asarray(iris.faces, dtype=np.int64) + vertex_offset)
        colors.append(np.tile(np.asarray([100, 67, 43, 255], dtype=np.uint8), (len(iris_vertices), 1)))
        vertex_offset += len(iris_vertices)

        pupil = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        pupil_vertices = np.asarray(pupil.vertices) * [eye_height * 0.11, eye_height * 0.11, 0.45]
        pupil_vertices += iris_center + np.asarray([0.0, 0.0, 0.55])
        vertices_all.append(pupil_vertices)
        faces_all.append(np.asarray(pupil.faces, dtype=np.int64) + vertex_offset)
        colors.append(np.tile(np.asarray([28, 21, 17, 255], dtype=np.uint8), (len(pupil_vertices), 1)))
        vertex_offset += len(pupil_vertices)

    combined = trimesh.Trimesh(
        vertices=np.vstack(vertices_all),
        faces=np.vstack(faces_all),
        process=False,
    )
    combined.visual.vertex_colors = np.vstack(colors)
    return combined


def _rasterize_view_depth(
    verts_cam: NDArray[np.float64],
    faces: NDArray[np.int64],
    focal: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    """Rasterize mesh depth and face IDs into a perspective camera view."""
    z = verts_cam[:, 2]
    valid_v = z > 10.0
    safe_z = np.maximum(z, 10.0)
    u = focal * (verts_cam[:, 0] / safe_z) + cx
    v = focal * (verts_cam[:, 1] / safe_z) + cy

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    u0, v0 = u[f0], v[f0]
    u1, v1 = u[f1], v[f1]
    u2, v2 = u[f2], v[f2]
    in_bounds = (
        valid_v[f0]
        & valid_v[f1]
        & valid_v[f2]
        & (np.maximum.reduce([u0, u1, u2]) >= 0.0)
        & (np.minimum.reduce([u0, u1, u2]) < float(width))
        & (np.maximum.reduce([v0, v1, v2]) >= 0.0)
        & (np.minimum.reduce([v0, v1, v2]) < float(height))
    )

    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    fbuf = np.full((height, width), -1, dtype=np.int32)
    for fi in np.flatnonzero(in_bounds):
        x0, y0 = float(u0[fi]), float(v0[fi])
        x1, y1 = float(u1[fi]), float(v1[fi])
        x2, y2 = float(u2[fi]), float(v2[fi])
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-4:
            continue
        minx = max(0, int(np.floor(min(x0, x1, x2))))
        maxx = min(width - 1, int(np.ceil(max(x0, x1, x2))))
        miny = max(0, int(np.floor(min(y0, y1, y2))))
        maxy = min(height - 1, int(np.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy:
            continue
        gx = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
        gy = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(mask):
            continue
        depth = (w0 * z[f0[fi]] + w1 * z[f1[fi]] + w2 * z[f2[fi]]).astype(np.float32)
        patch_z = zbuf[miny : maxy + 1, minx : maxx + 1]
        upd = mask & (depth < patch_z)
        if np.any(upd):
            patch_z[upd] = depth[upd]
            fbuf[miny : maxy + 1, minx : maxx + 1][upd] = int(fi)
    return zbuf, fbuf


def _bake_native_uv_texture(
    head_mesh: trimesh.Trimesh,
    uv_coords: NDArray[np.float64],
    observations: list[FaceLandmarkObservation],
    view_cameras: list[dict],
    skin_rgb: NDArray[np.uint8],
    hair_rgb: NDArray[np.uint8] | None = None,
    brow_top_y: float | None = None,
    has_neck_closeup: bool = False,
    tex_size: int = TEXTURE_SIZE,
) -> tuple[Image.Image, float]:
    """Bake calibrated multi-view photographs into GNM's native UV atlas."""
    verts = np.asarray(head_mesh.vertices, dtype=np.float64)
    faces = np.asarray(head_mesh.faces, dtype=np.int64)
    v_normals = np.asarray(head_mesh.vertex_normals, dtype=np.float64)

    pos_atlas = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    nrm_atlas = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    uv_mask = np.zeros((tex_size, tex_size), dtype=bool)

    u_px = uv_coords[:, 0] * (tex_size - 1)
    v_px = (1.0 - uv_coords[:, 1]) * (tex_size - 1)
    for f0, f1, f2 in faces:
        x0, y0 = float(u_px[f0]), float(v_px[f0])
        x1, y1 = float(u_px[f1]), float(v_px[f1])
        x2, y2 = float(u_px[f2]), float(v_px[f2])
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-5:
            continue
        minx = max(0, int(np.floor(min(x0, x1, x2))))
        maxx = min(tex_size - 1, int(np.ceil(max(x0, x1, x2))))
        miny = max(0, int(np.floor(min(y0, y1, y2))))
        maxy = min(tex_size - 1, int(np.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy:
            continue
        gx = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
        gy = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not np.any(mask):
            continue
        p = (
            w0[mask, None] * verts[f0]
            + w1[mask, None] * verts[f1]
            + w2[mask, None] * verts[f2]
        ).astype(np.float32)
        n = (
            w0[mask, None] * v_normals[f0]
            + w1[mask, None] * v_normals[f1]
            + w2[mask, None] * v_normals[f2]
        ).astype(np.float32)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        pos_atlas[miny : maxy + 1, minx : maxx + 1][mask] = p
        nrm_atlas[miny : maxy + 1, minx : maxx + 1][mask] = n
        uv_mask[miny : maxy + 1, minx : maxx + 1][mask] = True

    tex_pts = pos_atlas[uv_mask]
    tex_nrms = nrm_atlas[uv_mask]
    if len(tex_pts) == 0:
        raise ValueError("UV atlas rasterization produced no valid surface texels.")

    accum_rgb = np.zeros((len(tex_pts), 3), dtype=np.float64)
    accum_w = np.zeros(len(tex_pts), dtype=np.float64)

    # Fade out lower clavicle/jacket artifacts below the neck unless a neck close-up was supplied.
    neck_fade = np.ones(len(tex_pts), dtype=np.float64)
    if not has_neck_closeup:
        neck_fade = np.clip((tex_pts[:, 1] - (-148.0)) / 24.0, 0.0, 1.0)

    view_samples: list[tuple[NDArray[np.float32], NDArray[np.float64]]] = []
    for obs, cam_info in zip(observations, view_cameras, strict=True):
        rot = np.asarray(cam_info["R"], dtype=np.float64)
        trans = np.asarray(cam_info["t"], dtype=np.float64)
        focal = float(cam_info["f"])
        width = int(cam_info["W"])
        height = int(cam_info["H"])
        cx, cy = width * 0.5, height * 0.5

        verts_cam = verts @ rot.T + trans
        zbuf, fbuf = _rasterize_view_depth(verts_cam, faces, focal, cx, cy, width, height)
        fg_mask = (fbuf >= 0).astype(np.uint8)
        dist_edge = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 3)
        edge_weight = np.clip((dist_edge - 1.5) / 6.0, 0.0, 1.0)

        cam_p = tex_pts @ rot.T + trans
        cam_n = tex_nrms @ rot.T
        z_p = cam_p[:, 2]
        safe_zp = np.maximum(z_p, 10.0)
        u_p = focal * (cam_p[:, 0] / safe_zp) + cx
        v_p = focal * (cam_p[:, 1] / safe_zp) + cy

        in_img = (
            (z_p > 10.0)
            & (u_p >= 1.0)
            & (u_p < float(width - 2))
            & (v_p >= 1.0)
            & (v_p < float(height - 2))
        )
        ui = np.clip(np.rint(u_p).astype(int), 0, width - 1)
        vi = np.clip(np.rint(v_p).astype(int), 0, height - 1)
        z_rendered = zbuf[vi, ui]
        visible = in_img & np.isfinite(z_rendered) & (z_p <= z_rendered + 2.5)

        view_dir = -cam_p / np.maximum(np.linalg.norm(cam_p, axis=1, keepdims=True), 1e-6)
        cos_theta = np.sum(cam_n * view_dir, axis=1)
        visible &= cos_theta > 0.15

        with Image.open(obs.image_path) as source:
            photo = np.asarray(source.convert("RGB"), dtype=np.float32)
        sampled = np.empty((len(u_p), 3), dtype=np.float32)
        chunk = 16384
        for start in range(0, len(u_p), chunk):
            end = min(len(u_p), start + chunk)
            sampled[start:end] = cv2.remap(
                photo,
                u_p[start:end].astype(np.float32).reshape(-1, 1),
                v_p[start:end].astype(np.float32).reshape(-1, 1),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).reshape(-1, 3)

        ew = edge_weight[vi, ui]
        quality_boost = 1.35 if obs.view_name == "front" else 1.0
        weight = np.where(
            visible,
            (np.maximum(cos_theta, 0.0) ** 3.0) * ew * quality_boost * neck_fade,
            0.0,
        )
        view_samples.append((sampled, weight))

    ref_rgb, ref_w = view_samples[0]
    for idx, (sampled, weight) in enumerate(view_samples):
        if idx > 0:
            overlap = (ref_w > 0.15) & (weight > 0.15)
            if np.count_nonzero(overlap) > 200:
                ref_med = np.median(ref_rgb[overlap], axis=0)
                cur_med = np.median(sampled[overlap], axis=0)
                gain = np.clip(ref_med / np.maximum(cur_med, 5.0), 0.78, 1.28)
                sampled = np.clip(sampled * gain, 0.0, 255.0)
        accum_rgb += sampled * weight[:, None]
        accum_w += weight

    # Compute smooth per-texel prior (hair tone on upper/back scalp, skin tone on neck/face)
    hair_tone = np.asarray(hair_rgb if hair_rgb is not None else skin_rgb, dtype=np.float32)
    skin_tone = np.asarray(skin_rgb, dtype=np.float32)
    brow_ref = float(brow_top_y) if brow_top_y is not None else 18.0
    scalp_blend = (
        np.clip((tex_pts[:, 1] - (brow_ref - 8.0)) / 24.0, 0.0, 1.0)
        * np.clip((10.0 - tex_pts[:, 2]) / 35.0, 0.0, 1.0)
    )[:, None]
    prior_rgb = np.rint(hair_tone * scalp_blend + skin_tone * (1.0 - scalp_blend)).clip(0, 255).astype(np.uint8)

    atlas = np.empty((tex_size, tex_size, 3), dtype=np.uint8)
    atlas[:] = skin_rgb
    atlas_flat = atlas[uv_mask]
    obs_local = accum_w > 1e-4
    obs_colors = np.rint(accum_rgb[obs_local] / accum_w[obs_local, None]).clip(0, 255).astype(np.uint8)
    atlas_flat[obs_local] = obs_colors
    atlas_flat[~obs_local] = prior_rgb[~obs_local]
    atlas[uv_mask] = atlas_flat

    observed_in_atlas = np.zeros((tex_size, tex_size), dtype=bool)
    observed_in_atlas[uv_mask] = obs_local

    # Harmonic boundary inpaint blended into the hair/skin prior for unseen areas
    inpaint_mask = (~observed_in_atlas).astype(np.uint8) * 255
    inpainted = cv2.inpaint(atlas, inpaint_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    dist_unseen = cv2.distanceTransform((~observed_in_atlas).astype(np.uint8), cv2.DIST_L2, 5)
    alpha_inpaint = np.exp(-dist_unseen / 36.0)[:, :, None]

    prior_atlas = np.empty((tex_size, tex_size, 3), dtype=np.float32)
    prior_atlas[:] = skin_tone
    prior_atlas[uv_mask] = prior_rgb.astype(np.float32)

    final_rgb = np.rint(
        inpainted.astype(np.float32) * alpha_inpaint + prior_atlas * (1.0 - alpha_inpaint)
    ).clip(0, 255).astype(np.uint8)
    final_rgb[observed_in_atlas] = atlas[observed_in_atlas]

    # Dilate UV island edges 3px into empty gutter so bilinear filtering never samples seams
    gutter_dilated = cv2.dilate(final_rgb, np.ones((5, 5), np.uint8))
    uv_dilated = cv2.dilate(uv_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gutter_only = uv_dilated & ~uv_mask
    final_rgb[gutter_only] = gutter_dilated[gutter_only]

    coverage = float(np.mean(obs_local))
    return Image.fromarray(final_rgb, mode="RGB"), coverage


def apply_face_texture(
    head_mesh: trimesh.Trimesh,
    observation: FaceLandmarkObservation,
    skin_rgb: list[int] | tuple[int, int, int] | None = None,
    include_eyeballs: bool = True,
    texture_path: Path | None = None,
    observations: list[FaceLandmarkObservation] | None = None,
    view_transforms: list[dict] | None = None,
    view_cameras: list[dict] | None = None,
    hair_rgb: list[int] | tuple[int, int, int] | None = None,
    brow_top_y: float | None = None,
    has_neck_closeup: bool = False,
    bake_metrics_out: dict | None = None,
) -> trimesh.Scene:
    with Image.open(observation.image_path) as source:
        image = source.convert("RGB")

    landmarks = np.asarray(observation.normalized_xyz, dtype=np.float64)
    points = np.asarray(observation.points_xyz, dtype=np.float64)
    if landmarks.shape != (478, 3) or points.shape != (478, 3):
        raise ValueError("Face texture mapping requires 478 MediaPipe landmarks.")
    if not np.isfinite(landmarks).all() or not np.isfinite(points).all():
        raise ValueError("Face texture mapping requires finite MediaPipe landmarks.")
    skin = (
        np.asarray(skin_rgb, dtype=np.uint8)
        if skin_rgb is not None
        else sample_skin_color(image, landmarks)
    )

    gnm_uvs = head_mesh.metadata.get("gnm_uvs")
    cameras = view_cameras or head_mesh.metadata.get("gnm_view_cameras")
    if gnm_uvs is not None and cameras:
        obs_list = observations if observations else [observation]
        texture, coverage = _bake_native_uv_texture(
            head_mesh,
            np.asarray(gnm_uvs, dtype=np.float64),
            obs_list,
            cameras,
            skin,
            hair_rgb=np.asarray(hair_rgb, dtype=np.uint8) if hair_rgb is not None else None,
            brow_top_y=brow_top_y,
            has_neck_closeup=has_neck_closeup,
        )
        trimesh_uvs = np.clip(np.asarray(gnm_uvs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        if bake_metrics_out is not None:
            bake_metrics_out["texture_coverage"] = round(coverage, 4)
            bake_metrics_out["texture_mode"] = "native_gnm_uv_multiview_rasterized"
    else:
        _vertex_image_uvs(np.asarray(head_mesh.vertices), observation)
        atlas_uvs = _head_atlas_uvs(np.asarray(head_mesh.vertices), observation)
        # The control landmarks establish the expected top-to-bottom photo orientation.
        trimesh_uvs = np.column_stack((atlas_uvs[:, 0], 1.0 - atlas_uvs[:, 1]))
        trimesh_uvs = np.clip(trimesh_uvs, 1e-5, 1.0 - 1e-5)
        texture = _full_head_texture(image, landmarks, skin)
        if observations and view_transforms:
            texture = _blend_multiview_samples(
                texture,
                np.asarray(head_mesh.vertices),
                np.asarray(head_mesh.vertex_normals),
                atlas_uvs,
                observations,
                view_transforms,
                skin,
            )
        if bake_metrics_out is not None:
            bake_metrics_out["texture_mode"] = "legacy_atlas"
    if texture_path is not None:
        texture_path.parent.mkdir(parents=True, exist_ok=True)
        texture.save(texture_path, format="PNG")
    material = trimesh.visual.material.PBRMaterial(
        name="head_skin",
        baseColorFactor=[255, 255, 255, 255],
        baseColorTexture=texture,
        metallicFactor=0.0,
        roughnessFactor=0.84,
    )

    head_mesh.visual = trimesh.visual.texture.TextureVisuals(uv=trimesh_uvs, material=material)
    scene = trimesh.Scene()
    scene.add_geometry(head_mesh, node_name="head_skin", geom_name="head_skin")
    if include_eyeballs:
        scene.add_geometry(
            _eyeballs_mesh(observation),
            node_name="eyeballs",
            geom_name="eyeballs",
        )
    return scene


def apply_skin_material(
    head_mesh: trimesh.Trimesh,
    skin_rgb: list[int] | tuple[int, int, int],
    observation: FaceLandmarkObservation | None = None,
    include_eyeballs: bool = False,
) -> trimesh.Scene:
    if include_eyeballs and observation is None:
        raise ValueError("An observation is required to generate eye geometry.")
    material = trimesh.visual.material.PBRMaterial(
        name="head_skin",
        baseColorFactor=[int(channel) for channel in skin_rgb] + [255],
        metallicFactor=0.0,
        roughnessFactor=0.65,
    )
    head_mesh.visual = trimesh.visual.TextureVisuals(material=material)
    scene = trimesh.Scene()
    scene.add_geometry(head_mesh, node_name="head_skin", geom_name="head_skin")
    if include_eyeballs and observation is not None:
        scene.add_geometry(
            _eyeballs_mesh(observation),
            node_name="eyeballs",
            geom_name="eyeballs",
        )
    return scene


def clamp_glb_texture_wrapping(glb_path: Path) -> None:
    data = glb_path.read_bytes()
    if len(data) < 12:
        raise ValueError(f"Invalid GLB header: {glb_path}")
    magic, version, declared_length = struct.unpack_from("<4sII", data)
    if magic != GLB_MAGIC or version != 2 or declared_length != len(data):
        raise ValueError(f"Invalid GLB container: {glb_path}")

    chunks: list[tuple[int, bytes]] = []
    offset = 12
    json_index: int | None = None
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError(f"Truncated GLB chunk header: {glb_path}")
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_end = offset + chunk_length
        if chunk_end > len(data):
            raise ValueError(f"Truncated GLB chunk: {glb_path}")
        chunks.append((chunk_type, data[offset:chunk_end]))
        if chunk_type == JSON_CHUNK_TYPE:
            json_index = len(chunks) - 1
        offset = chunk_end
    if json_index is None:
        raise ValueError(f"GLB has no JSON chunk: {glb_path}")

    document = json.loads(chunks[json_index][1].decode("utf-8").rstrip(" \0"))
    textures = document.get("textures", [])
    samplers = document.setdefault("samplers", [])
    for sampler in samplers:
        sampler["wrapS"] = CLAMP_TO_EDGE
        sampler["wrapT"] = CLAMP_TO_EDGE
    if textures and not samplers:
        samplers.append({"wrapS": CLAMP_TO_EDGE, "wrapT": CLAMP_TO_EDGE})
    for texture in textures:
        texture.setdefault("sampler", 0)

    json_bytes = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    chunks[json_index] = (JSON_CHUNK_TYPE, json_bytes)
    total_length = 12 + sum(8 + len(chunk) for _, chunk in chunks)

    temporary_path = glb_path.with_name(f"{glb_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("wb") as output:
            output.write(struct.pack("<4sII", GLB_MAGIC, version, total_length))
            for chunk_type, chunk_data in chunks:
                output.write(struct.pack("<II", len(chunk_data), chunk_type))
                output.write(chunk_data)
        os.replace(temporary_path, glb_path)
    finally:
        temporary_path.unlink(missing_ok=True)
