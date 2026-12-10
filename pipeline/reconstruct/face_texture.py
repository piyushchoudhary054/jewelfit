"""Project one captured face texture onto the unified reconstructed head mesh."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import uuid

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter
import trimesh

from pipeline.landmarks.face_mesh import FACE_OVAL_INDICES, FaceLandmarkObservation


TEXTURE_SIZE = 1024
CLAMP_TO_EDGE = 33071
GLB_MAGIC = b"glTF"
JSON_CHUNK_TYPE = 0x4E4F534A


def _sample_skin_tone(
    image: Image.Image,
    landmarks: NDArray[np.float64],
) -> NDArray[np.uint8]:
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = pixels.shape[:2]
    radius = max(2, round(min(width, height) * 0.012))
    samples = []
    forehead = landmarks[10].copy()
    forehead[1] += 0.04
    for point in (landmarks[50], landmarks[280], landmarks[6], forehead):
        x = int(np.clip(point[0] * width, 0, width - 1))
        y = int(np.clip(point[1] * height, 0, height - 1))
        patch = pixels[
            max(0, y - radius) : min(height, y + radius + 1),
            max(0, x - radius) : min(width, x + radius + 1),
        ].reshape(-1, 3)
        if len(patch):
            luminance = patch @ np.asarray([0.2126, 0.7152, 0.0722])
            low, high = np.quantile(luminance, [0.1, 0.9])
            usable = patch[(luminance >= max(18.0, low)) & (luminance <= min(242.0, high))]
            samples.append(usable if len(usable) else patch)
    if not samples:
        raise ValueError("Could not sample a skin tone from the detected face.")
    return np.rint(np.median(np.concatenate(samples), axis=0)).clip(0, 255).astype(np.uint8)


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
    feather = np.asarray(mask.filter(ImageFilter.GaussianBlur(radius=26)), dtype=np.float32) / 255.0
    feather = feather[:, :, None]
    texture = np.rint(photo * feather + base * (1.0 - feather)).clip(0, 255).astype(np.uint8)
    _feature_fill(texture, landmarks, skin_rgb)
    return Image.fromarray(texture, mode="RGB")


def _blend_multiview_samples(
    texture: Image.Image,
    vertices: NDArray[np.float64],
    normals: NDArray[np.float64],
    front_uvs: NDArray[np.float64],
    observations: list[FaceLandmarkObservation],
    transforms: list[dict],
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
            pixels = np.asarray(source.convert("RGB"), dtype=np.float64)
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
    uv = np.asarray(front_uvs, dtype=np.float64)[sampled]
    width, height = texture.size
    x = np.clip(np.rint(uv[:, 0] * (width - 1)).astype(int), 0, width - 1)
    y = np.clip(np.rint(uv[:, 1] * (height - 1)).astype(int), 0, height - 1)
    pixels = np.asarray(texture, dtype=np.uint8).copy()
    for px, py, color in zip(x, y, colors, strict=True):
        if abs(int(px)) <= 2 and abs(int(py)) <= 2:
            continue
        pixels[py, px] = np.rint(
            pixels[py, px].astype(np.float64) * 0.35
            + color.astype(np.float64) * 0.65
        ).clip(0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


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


def apply_face_texture(
    head_mesh: trimesh.Trimesh,
    observation: FaceLandmarkObservation,
    skin_rgb: list[int] | tuple[int, int, int] | None = None,
    include_eyeballs: bool = True,
    texture_path: Path | None = None,
    observations: list[FaceLandmarkObservation] | None = None,
    view_transforms: list[dict] | None = None,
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
        else _sample_skin_tone(image, landmarks)
    )

    image_uvs = _vertex_image_uvs(np.asarray(head_mesh.vertices), observation)
    # The control landmarks establish the expected top-to-bottom photo orientation.
    trimesh_uvs = np.column_stack((image_uvs[:, 0], 1.0 - image_uvs[:, 1]))
    trimesh_uvs = np.clip(trimesh_uvs, 1e-5, 1.0 - 1e-5)
    texture = _full_head_texture(image, landmarks, skin)
    if observations and view_transforms:
        texture = _blend_multiview_samples(
            texture,
            np.asarray(head_mesh.vertices),
            np.asarray(head_mesh.vertex_normals),
            image_uvs,
            observations,
            view_transforms,
        )
    if texture_path is not None:
        texture_path.parent.mkdir(parents=True, exist_ok=True)
        texture.save(texture_path, format="PNG")
    material = trimesh.visual.material.PBRMaterial(
        name="head_skin",
        baseColorFactor=[255, 255, 255, 255],
        baseColorTexture=texture,
        metallicFactor=0.0,
        roughnessFactor=0.86,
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
