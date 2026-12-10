"""MediaPipe 3D face landmark detection for fitting the head proxy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from urllib.request import urlopen
import uuid

import numpy as np
from PIL import Image
from numpy.typing import NDArray


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"
MAX_MODEL_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class FaceLandmarkObservation:
    image_path: Path
    points_xyz: NDArray[np.float64]
    normalized_xyz: NDArray[np.float64]
    eye_center_px: tuple[float, float]
    pixels_per_mm_x: float
    pixels_per_mm_y: float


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


def detect_face_observation(
    image_paths: list[Path],
    model_path: Path = MODEL_PATH,
) -> FaceLandmarkObservation | None:
    """Return the most frontal detected face and its metric/image coordinates."""
    if not image_paths:
        return None

    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("MediaPipe is required for real-face reconstruction.") from exc

    local_model = ensure_face_landmarker_model(model_path)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(local_model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )

    best_score = -1.0
    best_observation: FaceLandmarkObservation | None = None
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for image_path in image_paths:
            with Image.open(image_path) as image:
                rgb = np.asarray(image.convert("RGB"))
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
            if frontal_score <= best_score:
                continue

            scale = 63.0 / eye_distance_px
            relative = np.empty_like(coordinates)
            relative[:, 0] = (coordinates[:, 0] - eye_center[0]) * width * scale
            relative[:, 1] = (eye_center[1] - coordinates[:, 1]) * height * scale + 23.0
            relative[:, 2] = -(coordinates[:, 2] - eye_center[2]) * width * scale
            best_score = frontal_score
            best_observation = FaceLandmarkObservation(
                image_path=image_path,
                points_xyz=relative,
                normalized_xyz=coordinates,
                eye_center_px=(float(eye_center[0] * width), float(eye_center[1] * height)),
                pixels_per_mm_x=width * scale,
                pixels_per_mm_y=height * scale,
            )

    return best_observation


def detect_face_landmarks_3d(
    image_paths: list[Path],
    model_path: Path = MODEL_PATH,
) -> NDArray[np.float64] | None:
    observation = detect_face_observation(image_paths, model_path)
    return observation.points_xyz if observation is not None else None
