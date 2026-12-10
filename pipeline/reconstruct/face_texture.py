"""Build a photo-textured MediaPipe face joined to a skin-toned head shell."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import uuid

import numpy as np
from numpy.typing import NDArray
from PIL import Image
import trimesh

from pipeline.landmarks.face_mesh import FACE_OVAL_INDICES, FaceLandmarkObservation


SKIN_SAMPLE_INDICES = (50, 280, 6)
GLB_MAGIC = b"glTF"
JSON_CHUNK_TYPE = 0x4E4F534A
CLAMP_TO_EDGE = 33071


def _sample_skin_tone(
    image: Image.Image,
    landmarks: NDArray[np.float64],
) -> NDArray[np.uint8]:
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = pixels.shape[:2]
    radius = max(2, round(min(width, height) * 0.006))
    samples: list[NDArray[np.float64]] = []
    for index in SKIN_SAMPLE_INDICES:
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
    median = np.median(np.asarray(samples), axis=0)
    return np.rint(median * 0.92).clip(0, 255).astype(np.uint8)


def _triangle_boundary_loops(faces: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    unique_edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]
    adjacency: dict[int, set[int]] = {}
    for first, second in boundary_edges:
        adjacency.setdefault(int(first), set()).add(int(second))
        adjacency.setdefault(int(second), set()).add(int(first))
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        raise ValueError("MediaPipe face mesh contains an open or branching boundary.")

    loops: list[NDArray[np.int64]] = []
    unvisited = set(adjacency)
    while unvisited:
        start = min(unvisited)
        loop = [start]
        previous = -1
        current = start
        while True:
            following = next(
                neighbor
                for neighbor in adjacency[current]
                if neighbor != previous
            )
            if following == start:
                break
            if following in loop:
                raise ValueError("MediaPipe face mesh boundary self-intersects.")
            loop.append(following)
            previous, current = current, following
        unvisited.difference_update(loop)
        loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def _add_feature_caps(
    scene: trimesh.Scene,
    vertices: NDArray[np.float64],
    faces: NDArray[np.int64],
    uvs: NDArray[np.float64],
    material: trimesh.visual.material.PBRMaterial,
) -> None:
    loops = _triangle_boundary_loops(faces)
    outer_boundary = next(
        (loop for loop in loops if set(loop.tolist()) == set(FACE_OVAL_INDICES)),
        max(loops, key=len),
    )
    for cap_index, loop in enumerate(loop for loop in loops if not np.array_equal(loop, outer_boundary)):
        cap_boundary = vertices[loop].copy()
        cap_boundary[:, 2] -= 2.0
        center = cap_boundary.mean(axis=0)
        cap_vertices = np.vstack((cap_boundary, center))
        center_index = len(loop)
        cap_faces = np.asarray(
            [
                (index, (index + 1) % len(loop), center_index)
                for index in range(len(loop))
            ],
            dtype=np.int64,
        )
        cap_mesh = trimesh.Trimesh(
            vertices=cap_vertices,
            faces=cap_faces,
            process=False,
        )
        if np.mean(cap_mesh.face_normals[:, 2]) < 0.0:
            cap_mesh.invert()
        cap_uvs = np.vstack((uvs[loop], uvs[loop].mean(axis=0)))
        cap_mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.clip(cap_uvs, 0.0, 1.0),
            material=material,
        )
        if len(loop) == 20:
            name = "mouth_cap"
        else:
            name = "eye_cap"
        scene.add_geometry(cap_mesh, node_name=name, geom_name=f"{name}_{cap_index}")


def apply_face_texture(
    shell_mesh: trimesh.Trimesh,
    observation: FaceLandmarkObservation,
) -> trimesh.Scene:
    with Image.open(observation.image_path) as source:
        image = source.convert("RGB")

    landmarks = observation.normalized_xyz
    if landmarks.shape != (478, 3):
        raise ValueError("Face texture mapping requires 478 MediaPipe landmarks.")
    if (
        observation.triangles.ndim != 2
        or observation.triangles.shape[1] != 3
        or len(observation.triangles) == 0
    ):
        raise ValueError("Face reconstruction requires triangular MediaPipe topology.")
    if observation.triangles.min() < 0 or observation.triangles.max() >= len(landmarks):
        raise ValueError("MediaPipe face topology references an invalid landmark.")

    skin_tone = _sample_skin_tone(image, landmarks)
    face_vertices = np.asarray(observation.points_xyz, dtype=np.float64).copy()
    face_vertices[:, 2] += 3.0
    face_faces = np.asarray(observation.triangles, dtype=np.int64).copy()
    triangle_normals_z = np.cross(
        face_vertices[face_faces[:, 1]] - face_vertices[face_faces[:, 0]],
        face_vertices[face_faces[:, 2]] - face_vertices[face_faces[:, 0]],
    )[:, 2]
    if np.median(triangle_normals_z) < 0.0:
        face_faces = face_faces[:, [0, 2, 1]]
    face_uvs = np.clip(landmarks[:, :2], 0.0, 1.0)

    skin_material = trimesh.visual.material.PBRMaterial(
        name="sampled_skin",
        baseColorFactor=[int(channel) for channel in skin_tone] + [255],
        metallicFactor=0.0,
        roughnessFactor=0.88,
    )
    face_material = trimesh.visual.material.PBRMaterial(
        name="captured_face",
        baseColorFactor=[255, 255, 255, 255],
        baseColorTexture=image,
        metallicFactor=0.0,
        roughnessFactor=0.88,
    )

    shell_mesh.visual = trimesh.visual.texture.TextureVisuals(material=skin_material)
    face_mesh = trimesh.Trimesh(
        vertices=face_vertices,
        faces=face_faces,
        process=False,
    )
    face_mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=face_uvs,
        material=face_material,
    )
    scene = trimesh.Scene()
    scene.add_geometry(shell_mesh, node_name="skin_head_ears", geom_name="skin_head_ears")
    scene.add_geometry(face_mesh, node_name="mediapipe_face", geom_name="mediapipe_face")
    _add_feature_caps(scene, face_vertices, face_faces, face_uvs, face_material)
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
