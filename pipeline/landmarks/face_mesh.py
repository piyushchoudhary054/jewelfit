"""MediaPipe 3D face landmark detection for fitting the head proxy."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os
from typing import Any
from urllib.request import urlopen
import uuid

import numpy as np
from PIL import Image
from numpy.typing import NDArray

_CANONICAL_POSE_INDICES = (152, 8, 4, 2, 33, 133, 362, 263, 61, 291)
_CANONICAL_POSE_3D_MM = np.asarray(
    [
        [-0.658, -111.873, 18.942],
        [0.057, 2.537, 18.779],
        [0.105, -34.756, 41.745],
        [0.043, -49.233, 27.546],
        [-43.837, -3.119, 1.019],
        [-18.331, -4.172, 6.142],
        [18.403, -4.201, 6.169],
        [43.842, -3.178, 0.948],
        [-25.224, -72.426, 14.45],
        [25.431, -72.378, 14.438],
    ],
    dtype=np.float64,
)


def _estimate_pnp_head_pose_deg(
    coordinates: NDArray[np.float64],
    width: int,
    height: int,
) -> tuple[float, float, float]:
    """Estimate head yaw, pitch, and roll (deg) with +yaw for left-turned poses."""
    try:
        import cv2

        pts_2d = coordinates[list(_CANONICAL_POSE_INDICES), :2] * np.asarray(
            [float(width), float(height)],
            dtype=np.float64,
        )
        focal = 1.05 * float(max(width, height))
        cam_k = np.asarray(
            [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        ok, rvec, _ = cv2.solvePnP(
            _CANONICAL_POSE_3D_MM,
            pts_2d,
            cam_k,
            None,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok:
            rot, _ = cv2.Rodrigues(rvec)
            fwd = rot @ np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            yaw_deg = float(np.degrees(np.arctan2(fwd[0], -fwd[2])))
            pitch_deg = float(np.degrees(np.arcsin(np.clip(-fwd[1], -1.0, 1.0))))
            left_eye = coordinates[33, :2]
            right_eye = coordinates[263, :2]
            roll_deg = -float(
                np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
            )
            if np.isfinite([yaw_deg, pitch_deg, roll_deg]).all():
                return (
                    float(np.clip(yaw_deg, -95.0, 95.0)),
                    float(np.clip(pitch_deg, -60.0, 60.0)),
                    float(np.clip(roll_deg, -60.0, 60.0)),
                )
    except Exception:
        pass
    left_span = max(float(coordinates[1, 0] - coordinates[234, 0]), 1e-6)
    right_span = max(float(coordinates[454, 0] - coordinates[1, 0]), 1e-6)
    yaw_deg = float(
        np.clip((left_span - right_span) / (left_span + right_span) * 90.0, -90.0, 90.0)
    )
    return yaw_deg, 0.0, 0.0


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"
MAX_MODEL_BYTES = 50 * 1024 * 1024
DETECTION_MAX_DIM = 320

FACE_OVAL_INDICES = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
)


@dataclass(frozen=True)
class FaceLandmarkObservation:
    image_path: Path
    points_xyz: NDArray[np.float64]
    normalized_xyz: NDArray[np.float64]
    triangles: NDArray[np.int32]
    eye_center_px: tuple[float, float]
    pixels_per_mm_x: float
    pixels_per_mm_y: float
    view_name: str | None = None
    yaw_deg: float = 0.0
    quality_score: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0


def _face_mesh_triangles(mp: Any) -> NDArray[np.int32]:
    vision = mp.tasks.vision
    connections_type = getattr(vision, "FaceLandmarksConnections", None)
    if connections_type is not None:
        connections = getattr(connections_type, "FACE_LANDMARKS_TESSELATION", None)
    else:
        connections = None
    if connections is None:
        try:
            connections = mp.solutions.face_mesh.FACEMESH_TESSELATION
        except AttributeError as exc:
            raise RuntimeError("MediaPipe face tessellation connections are unavailable.") from exc

    connection_pairs: list[tuple[int, int]] = []
    for connection in connections:
        if hasattr(connection, "start"):
            connection_pairs.append((int(connection.start), int(connection.end)))
        else:
            connection_pairs.append((int(connection[0]), int(connection[1])))
    pairs = np.asarray(connection_pairs, dtype=np.int32)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise RuntimeError("MediaPipe returned invalid face tessellation connections.")

    if len(pairs) % 3 == 0:
        triplets = pairs.reshape(-1, 3, 2)
        if (
            np.array_equal(triplets[:, 0, 1], triplets[:, 1, 0])
            and np.array_equal(triplets[:, 1, 1], triplets[:, 2, 0])
            and np.array_equal(triplets[:, 2, 1], triplets[:, 0, 0])
        ):
            return triplets[:, :, 0].copy()

    neighbors: list[set[int]] = [set() for _ in range(478)]
    for start, end in pairs:
        neighbors[int(start)].add(int(end))
        neighbors[int(end)].add(int(start))

    triangles: list[tuple[int, int, int]] = []
    for first, adjacent in enumerate(neighbors):
        for second in sorted(index for index in adjacent if index > first):
            common = neighbors[first].intersection(neighbors[second])
            triangles.extend(
                (first, second, third)
                for third in sorted(common)
                if third > second
            )
    if not triangles:
        raise RuntimeError("MediaPipe face tessellation contains no triangles.")
    return np.asarray(triangles, dtype=np.int32)


@lru_cache(maxsize=4)
def ensure_face_landmarker_model(model_path: Path = MODEL_PATH) -> Path:
    if model_path.is_file() and model_path.stat().st_size:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_name(f"{model_path.name}.{uuid.uuid4().hex}.download")
    try:
        with urlopen(MODEL_URL, timeout=30) as response:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_MODEL_BYTES:
                raise RuntimeError("The MediaPipe face model exceeds the 50 MB download limit.")
            downloaded = 0
            with temporary_path.open("wb") as model_file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > MAX_MODEL_BYTES:
                        raise RuntimeError("The MediaPipe face model exceeds the 50 MB download limit.")
                    model_file.write(chunk)
        if downloaded == 0:
            raise RuntimeError("The MediaPipe face model download was empty.")
        os.replace(temporary_path, model_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return model_path


@lru_cache(maxsize=4)
def _cached_face_landmarker(model_path: Path) -> Any:
    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def detect_face_observations(
    image_paths: list[Path],
    model_path: Path = MODEL_PATH,
    view_names: dict[str, str] | None = None,
) -> list[FaceLandmarkObservation]:
    """Return all detected views in their own metric face coordinate frames."""
    if not image_paths:
        return []

    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("MediaPipe is required for real-face reconstruction.") from exc

    local_model = ensure_face_landmarker_model(model_path)
    triangles = _face_mesh_triangles(mp)
    landmarker = _cached_face_landmarker(local_model)

    observations: list[FaceLandmarkObservation] = []
    for image_path in image_paths:
            with Image.open(image_path) as image:
                rgb = np.asarray(image.convert("RGB"))
            detect_scale = min(
                1.0,
                DETECTION_MAX_DIM / max(rgb.shape[:2]),
            )
            if detect_scale < 1.0:
                detect_height = max(1, round(rgb.shape[0] * detect_scale))
                detect_width = max(1, round(rgb.shape[1] * detect_scale))
                rgb = np.asarray(
                    Image.fromarray(rgb).resize(
                        (detect_width, detect_height),
                        Image.Resampling.BILINEAR,
                    )
                )
            gray = rgb.astype(np.float32).mean(axis=2)
            laplacian = (
                np.roll(gray, 1, axis=0)
                + np.roll(gray, -1, axis=0)
                + np.roll(gray, 1, axis=1)
                + np.roll(gray, -1, axis=1)
                - 4.0 * gray
            )
            sharpness = float(np.var(laplacian[1:-1, 1:-1]))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)
            if not result.face_landmarks:
                continue

            normalized = result.face_landmarks[0]
            if len(normalized) < 478:
                continue
            coordinates = np.asarray(
                [[point.x, point.y, point.z] for point in normalized],
                dtype=np.float64,
            )
            if not np.isfinite(coordinates).all():
                continue

            height, width = rgb.shape[:2]
            eye_center = (coordinates[33] + coordinates[263]) * 0.5
            eye_distance_px = float(
                np.hypot(
                    (coordinates[33, 0] - coordinates[263, 0]) * width,
                    (coordinates[33, 1] - coordinates[263, 1]) * height,
                )
            )
            if eye_distance_px <= 1e-6:
                continue
            face_width_px = max(
                (coordinates[:, 0].max() - coordinates[:, 0].min()) * width,
                1e-6,
            )
            frontal_score = eye_distance_px / face_width_px
            sharpness_score = sharpness / (sharpness + 500.0)
            frame_score = frontal_score * (0.65 + 0.35 * sharpness_score)

            scale = 63.0 / eye_distance_px
            relative = np.empty_like(coordinates)
            relative[:, 0] = (coordinates[:, 0] - eye_center[0]) * width * scale
            relative[:, 1] = (eye_center[1] - coordinates[:, 1]) * height * scale
            relative[:, 2] = -(coordinates[:, 2] - eye_center[2]) * width * scale
            yaw_deg, pitch_deg, roll_deg = _estimate_pnp_head_pose_deg(
                coordinates,
                width,
                height,
            )
            view_name = (view_names or {}).get(image_path.name)
            if view_name is None and image_path.stem in {
                "front",
                "left_45",
                "right_45",
                "left_profile",
                "right_profile",
                "left_ear_closeup",
                "right_ear_closeup",
                "nose_closeup",
                "neck_upper_chest",
            }:
                view_name = image_path.stem
            observations.append(
                FaceLandmarkObservation(
                    image_path=image_path,
                    points_xyz=relative,
                    normalized_xyz=coordinates,
                    triangles=triangles,
                    eye_center_px=(float(eye_center[0] * width), float(eye_center[1] * height)),
                    pixels_per_mm_x=1.0 / scale,
                    pixels_per_mm_y=1.0 / scale,
                    view_name=view_name,
                    yaw_deg=yaw_deg,
                    quality_score=frame_score,
                    pitch_deg=pitch_deg,
                    roll_deg=roll_deg,
                )
            )

    return observations


def detect_face_observation(
    image_paths: list[Path],
    model_path: Path = MODEL_PATH,
) -> FaceLandmarkObservation | None:
    """Return the sharpest, most frontal detected face for single-view consumers."""
    observations = detect_face_observations(image_paths, model_path)
    if not observations:
        return None
    return max(observations, key=lambda observation: observation.quality_score)


def detect_face_landmarks_3d(
    image_paths: list[Path],
    model_path: Path = MODEL_PATH,
) -> NDArray[np.float64] | None:
    observation = detect_face_observation(image_paths, model_path)
    return observation.points_xyz if observation is not None else None
