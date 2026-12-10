"""Project a captured face onto the proxy mesh with skin-tone edge blending."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import trimesh

from pipeline.landmarks.face_mesh import FaceLandmarkObservation


FACE_OVAL_INDICES = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
)


def _sample_skin_tone(
    image: Image.Image,
    landmarks: np.ndarray,
) -> np.ndarray:
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = pixels.shape[:2]
    radius = max(2, round(min(width, height) * 0.006))
    samples = []
    for index in (123, 352, 205, 425):
        x = int(np.clip(landmarks[index, 0] * width, 0, width - 1))
        y = int(np.clip(landmarks[index, 1] * height, 0, height - 1))
        patch = pixels[
            max(0, y - radius) : min(height, y + radius + 1),
            max(0, x - radius) : min(width, x + radius + 1),
        ]
        if patch.size:
            samples.append(np.median(patch.reshape(-1, 3), axis=0))
    if not samples:
        raise ValueError("Could not sample a skin tone from the detected face.")
    return np.median(np.asarray(samples), axis=0).astype(np.uint8)


def apply_face_texture(
    mesh: trimesh.Trimesh,
    observation: FaceLandmarkObservation,
) -> None:
    with Image.open(observation.image_path) as source:
        image = source.convert("RGB")

    width, height = image.size
    points = observation.normalized_xyz
    if points.shape[0] < 478 or points.shape[1] != 3:
        raise ValueError("Face texture mapping requires 478 MediaPipe landmarks.")

    skin_tone = _sample_skin_tone(image, points)
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    face_outline = [
        (
            int(np.clip(points[index, 0] * width, 0, width - 1)),
            int(np.clip(points[index, 1] * height, 0, height - 1)),
        )
        for index in FACE_OVAL_INDICES
    ]
    draw.polygon(face_outline, fill=255)
    feather_radius = max(6, int(min(width, height) * 0.025))
    soft_mask = np.asarray(mask.filter(ImageFilter.GaussianBlur(feather_radius)), dtype=np.float32)
    alpha = (soft_mask / 255.0)[:, :, None]

    photo_pixels = np.asarray(image, dtype=np.float32)
    skin_canvas = np.broadcast_to(skin_tone, photo_pixels.shape).astype(np.float32)
    blended_photo = np.clip(
        photo_pixels * alpha + skin_canvas * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)

    atlas_pixels = np.empty((height, width * 2, 3), dtype=np.uint8)
    atlas_pixels[:, :width] = blended_photo
    atlas_pixels[:, width:] = skin_tone
    atlas = Image.fromarray(atlas_pixels, mode="RGB")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    photo_u = (
        observation.eye_center_px[0] + vertices[:, 0] * observation.pixels_per_mm_x
    ) / width
    photo_v = (
        observation.eye_center_px[1]
        - (vertices[:, 1] - 23.0) * observation.pixels_per_mm_y
    ) / height

    front_weight = np.clip((normals[:, 2] - 0.05) / 0.45, 0.0, 1.0)
    side_weight = np.clip((72.0 - np.abs(vertices[:, 0])) / 16.0, 0.0, 1.0)
    side_weight = side_weight * side_weight * (3.0 - 2.0 * side_weight)
    photo_weight = front_weight * side_weight

    clamped_u = np.clip(photo_u, 0.0, 1.0)
    clamped_v = np.clip(photo_v, 0.0, 1.0)
    uv_photo = np.column_stack((clamped_u * 0.5, clamped_v))
    uv_skin = np.column_stack((np.full(len(vertices), 0.75), clamped_v))
    uv = uv_photo * photo_weight[:, None] + uv_skin * (1.0 - photo_weight[:, None])

    material = trimesh.visual.material.PBRMaterial(
        name="captured_face_with_skin_blend",
        baseColorFactor=[255, 255, 255, 255],
        baseColorTexture=atlas,
        metallicFactor=0.0,
        roughnessFactor=0.9,
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
