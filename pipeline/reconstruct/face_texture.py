"""Build a textured MediaPipe face joined to a skin-toned head and ear shell."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter
import trimesh

from pipeline.landmarks.face_mesh import FaceLandmarkObservation


FACE_OVAL_INDICES = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
)
SKIN_SAMPLE_INDICES = (10, 123, 352, 205, 425)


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
    return np.median(np.asarray(samples), axis=0).astype(np.uint8)


def _trace_boundary_loop(mesh: trimesh.Trimesh) -> NDArray[np.int64]:
    edges, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    boundary_edges = edges[counts == 1]
    if len(boundary_edges) < 3:
        raise ValueError("The trimmed head shell has no usable front boundary.")

    adjacency: dict[int, set[int]] = {}
    for first, second in boundary_edges:
        adjacency.setdefault(int(first), set()).add(int(second))
        adjacency.setdefault(int(second), set()).add(int(first))
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        raise ValueError("The trimmed head shell front boundary is not a closed ring.")

    loops: list[list[int]] = []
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
                raise ValueError("The trimmed head shell front boundary self-intersects.")
            loop.append(following)
            previous, current = current, following
        unvisited.difference_update(loop)
        loops.append(loop)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)

    def projected_area(loop: list[int]) -> float:
        points = vertices[loop, :2]
        following = np.roll(points, -1, axis=0)
        return float(
            abs(np.sum(points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]))
            * 0.5
        )

    return np.asarray(max(loops, key=projected_area), dtype=np.int64)


def _resample_closed_loop(
    points: NDArray[np.float64],
    uvs: NDArray[np.float64],
    count: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    segment_lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if np.any(segment_lengths <= 1e-8):
        raise ValueError("The face boundary contains duplicate consecutive landmarks.")
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    samples = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    segment = np.clip(np.searchsorted(cumulative, samples, side="right") - 1, 0, len(points) - 1)
    fraction = (samples - cumulative[segment]) / segment_lengths[segment]
    next_segment = (segment + 1) % len(points)
    point_samples = (
        points[segment] * (1.0 - fraction[:, None])
        + points[next_segment] * fraction[:, None]
    )
    uv_samples = (
        uvs[segment] * (1.0 - fraction[:, None])
        + uvs[next_segment] * fraction[:, None]
    )
    return point_samples, uv_samples


def _aligned_face_boundary(
    face_points: NDArray[np.float64],
    face_uvs: NDArray[np.float64],
    shell_boundary: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    best_cost = float("inf")
    best_points: NDArray[np.float64] | None = None
    best_uvs: NDArray[np.float64] | None = None
    for reverse in (False, True):
        ordered_points = face_points if not reverse else face_points[::-1]
        ordered_uvs = face_uvs if not reverse else face_uvs[::-1]
        for offset in range(len(ordered_points)):
            candidate_points = np.roll(ordered_points, -offset, axis=0)
            candidate_uvs = np.roll(ordered_uvs, -offset, axis=0)
            points, uvs = _resample_closed_loop(
                candidate_points,
                candidate_uvs,
                len(shell_boundary),
            )
            cost = float(np.mean(np.sum((points - shell_boundary) ** 2, axis=1)))
            if cost < best_cost:
                best_cost = cost
                best_points = points
                best_uvs = uvs

    if best_points is None or best_uvs is None:
        raise ValueError("Could not align the face boundary with the head shell.")
    return best_points, best_uvs


def _project_shell_uv(
    vertices: NDArray[np.float64],
    observation: FaceLandmarkObservation,
    image_size: tuple[int, int],
) -> NDArray[np.float64]:
    width, height = image_size
    u = (observation.eye_center_px[0] + vertices[:, 0] * observation.pixels_per_mm_x) / width
    v = (
        observation.eye_center_px[1]
        - (vertices[:, 1] - 23.0) * observation.pixels_per_mm_y
    ) / height
    return np.column_stack((np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)))


def apply_face_texture(
    shell_mesh: trimesh.Trimesh,
    observation: FaceLandmarkObservation,
) -> trimesh.Scene:
    with Image.open(observation.image_path) as source:
        image = source.convert("RGB")

    width, height = image.size
    landmarks = observation.normalized_xyz
    if landmarks.shape[0] != 478 or landmarks.shape[1] != 3:
        raise ValueError("Face texture mapping requires 478 MediaPipe landmarks.")
    if (
        observation.triangles.ndim != 2
        or observation.triangles.shape[1] != 3
        or len(observation.triangles) == 0
    ):
        raise ValueError("Face reconstruction requires triangular MediaPipe topology.")
    if observation.triangles.size and (
        observation.triangles.min() < 0 or observation.triangles.max() >= len(landmarks)
    ):
        raise ValueError("MediaPipe face topology references an invalid landmark.")

    skin_tone = _sample_skin_tone(image, landmarks)
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon(
        [
            (
                int(np.clip(landmarks[index, 0] * width, 0, width - 1)),
                int(np.clip(landmarks[index, 1] * height, 0, height - 1)),
            )
            for index in FACE_OVAL_INDICES
        ],
        fill=255,
    )
    feather_radius = max(6, int(min(width, height) * 0.025))
    alpha = (
        np.asarray(mask.filter(ImageFilter.GaussianBlur(feather_radius)), dtype=np.float32)
        / 255.0
    )[:, :, None]
    pixels = np.asarray(image, dtype=np.float32)
    skin_canvas = np.broadcast_to(skin_tone, pixels.shape).astype(np.float32)
    blended_pixels = np.clip(
        pixels * alpha + skin_canvas * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)
    blended_image = Image.fromarray(blended_pixels, mode="RGB")

    shell_vertices = np.asarray(shell_mesh.vertices, dtype=np.float64)
    boundary_indices = _trace_boundary_loop(shell_mesh)
    shell_boundary = shell_vertices[boundary_indices]
    face_vertices = np.asarray(observation.points_xyz, dtype=np.float64).copy()
    face_vertices[:, 2] += 3.0
    face_faces = np.asarray(observation.triangles, dtype=np.int64).copy()

    face_triangle_normals = np.cross(
        face_vertices[face_faces[:, 1]] - face_vertices[face_faces[:, 0]],
        face_vertices[face_faces[:, 2]] - face_vertices[face_faces[:, 0]],
    )
    if np.median(face_triangle_normals[:, 2]) < 0.0:
        face_faces = face_faces[:, [0, 2, 1]]

    outline_indices = np.asarray(FACE_OVAL_INDICES, dtype=np.int64)
    face_boundary, face_boundary_uv = _aligned_face_boundary(
        face_vertices[outline_indices],
        landmarks[outline_indices, :2],
        shell_boundary,
    )

    ring_count = len(shell_boundary)
    ring_levels = np.linspace(0.0, 1.0, 4)
    blend_weights = ring_levels * ring_levels * (3.0 - 2.0 * ring_levels)
    bridge_vertices = np.vstack(
        [
            shell_boundary * (1.0 - weight) + face_boundary * weight
            for weight in blend_weights
        ]
    )
    shell_uv = _project_shell_uv(shell_boundary, observation, (width, height))
    bridge_uv = np.vstack(
        [
            shell_uv * (1.0 - weight) + face_boundary_uv * weight
            for weight in blend_weights
        ]
    )
    bridge_faces: list[tuple[int, int, int]] = []
    for level in range(len(ring_levels) - 1):
        outer_offset = level * ring_count
        inner_offset = (level + 1) * ring_count
        for index in range(ring_count):
            following = (index + 1) % ring_count
            bridge_faces.append(
                (outer_offset + index, outer_offset + following, inner_offset + following)
            )
            bridge_faces.append(
                (outer_offset + index, inner_offset + following, inner_offset + index)
            )
    bridge_mesh = trimesh.Trimesh(
        vertices=bridge_vertices,
        faces=np.asarray(bridge_faces, dtype=np.int64),
        process=False,
    )
    if np.mean(bridge_mesh.face_normals[:, 2]) < 0.0:
        bridge_mesh.invert()

    skin_material = trimesh.visual.material.PBRMaterial(
        name="sampled_skin",
        baseColorFactor=[int(channel) for channel in skin_tone] + [255],
        metallicFactor=0.0,
        roughnessFactor=0.65,
    )
    face_material = trimesh.visual.material.PBRMaterial(
        name="captured_face",
        baseColorFactor=[255, 255, 255, 255],
        baseColorTexture=image,
        metallicFactor=0.0,
        roughnessFactor=0.65,
    )
    bridge_material = trimesh.visual.material.PBRMaterial(
        name="face_shell_blend",
        baseColorFactor=[255, 255, 255, 255],
        baseColorTexture=blended_image,
        metallicFactor=0.0,
        roughnessFactor=0.65,
    )

    shell_mesh.visual = trimesh.visual.texture.TextureVisuals(material=skin_material)
    face_mesh = trimesh.Trimesh(vertices=face_vertices, faces=face_faces, process=False)
    face_mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=landmarks[:, :2].copy(),
        material=face_material,
    )
    bridge_mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=bridge_uv,
        material=bridge_material,
    )

    scene = trimesh.Scene()
    scene.add_geometry(shell_mesh, node_name="skin_head_ears", geom_name="skin_head_ears")
    scene.add_geometry(face_mesh, node_name="mediapipe_face", geom_name="mediapipe_face")
    scene.add_geometry(bridge_mesh, node_name="face_shell_blend", geom_name="face_shell_blend")
    return scene
