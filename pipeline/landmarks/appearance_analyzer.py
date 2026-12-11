"""Lightweight face, complexion, and hair appearance estimates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from pipeline.landmarks.face_mesh import FaceLandmarkObservation


_DEFAULT_SKIN = [184, 137, 112]
_DEFAULT_HAIR = [22, 20, 20]


def _hex(rgb: list[int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def default_appearance() -> dict:
    return {
        "face_type": "oval",
        "face_ratios": {},
        "skin_rgb": _DEFAULT_SKIN.copy(),
        "skin_hex": _hex(_DEFAULT_SKIN),
        "hair_length": "short",
        "hair_color_rgb": _DEFAULT_HAIR.copy(),
        "hair_color_hex": _hex(_DEFAULT_HAIR),
        "hairstyle_selection": "auto",
        "applied_hair_length": "short",
        "head_pose": {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0},
        "visible_ear": "both",
        "photo_projection": None,
        "photo_anchors_2d": None,
        "face_width_norm": None,
        "interocular_px": None,
        "face_width_px": None,
        "interocular_to_face_width": None,
        "reference_image_size": None,
        "reference_image_name": None,
        "body_template": "male",
        "body_template_auto": "male",
        "body_template_manual": False,
    }


def _patch(
    pixels: NDArray[np.uint8],
    point: NDArray[np.float64],
    radius: int,
) -> NDArray[np.uint8]:
    height, width = pixels.shape[:2]
    x = int(np.clip(round(float(point[0]) * width), 0, width - 1))
    y = int(np.clip(round(float(point[1]) * height), 0, height - 1))
    patch = pixels[
        max(0, y - radius) : min(height, y + radius + 1),
        max(0, x - radius) : min(width, x + radius + 1),
    ].reshape(-1, 3)
    if not len(patch):
        return np.empty((0, 3), dtype=np.uint8)
    luminance = patch @ np.asarray([0.2126, 0.7152, 0.0722])
    lower, upper = np.quantile(luminance, [0.1, 0.9])
    usable = patch[(luminance >= max(18.0, lower)) & (luminance <= min(242.0, upper))]
    return usable if len(usable) >= 5 else patch


def _face_type(landmarks: NDArray[np.float64]) -> tuple[str, dict[str, float]]:
    forehead = float(np.linalg.norm(landmarks[127, :2] - landmarks[356, :2]))
    cheek = float(np.linalg.norm(landmarks[234, :2] - landmarks[454, :2]))
    jaw = float(np.linalg.norm(landmarks[172, :2] - landmarks[397, :2]))
    height = float(np.linalg.norm(landmarks[10, :2] - landmarks[152, :2]))
    if min(forehead, cheek, jaw, height) <= 1e-6:
        raise ValueError("Face-shape classification requires non-degenerate face landmarks.")

    forehead_ratio = forehead / cheek
    jaw_ratio = jaw / cheek
    height_ratio = height / cheek
    if height_ratio >= 1.55:
        label = "oblong"
    elif jaw_ratio < 0.72 and forehead_ratio >= 0.9:
        label = "heart"
    elif height_ratio <= 1.22 and jaw_ratio >= 0.82:
        label = "round"
    elif jaw_ratio >= 0.9 and forehead_ratio >= 0.9 and height_ratio < 1.48:
        label = "square"
    else:
        label = "oval"
    return label, {
        "forehead_to_cheek": round(forehead_ratio, 4),
        "jaw_to_cheek": round(jaw_ratio, 4),
        "height_to_cheek": round(height_ratio, 4),
    }


def _sample_skin(
    pixels: NDArray[np.uint8],
    landmarks: NDArray[np.float64],
    face_height_px: float,
) -> NDArray[np.uint8]:
    radius = max(2, round(face_height_px * 0.018))
    forehead = landmarks[10].copy()
    forehead[1] += 0.055
    samples = [
        _patch(pixels, landmarks[index], radius)
        for index in (50, 280)
    ]
    samples.append(_patch(pixels, forehead, radius))
    valid = [sample for sample in samples if len(sample)]
    if not valid:
        raise ValueError("Could not sample skin pixels around the detected face.")
    return np.rint(np.median(np.concatenate(valid, axis=0), axis=0)).clip(0, 255).astype(np.uint8)


def sample_skin_color(
    image: Image.Image,
    landmarks: NDArray[np.float64],
) -> NDArray[np.uint8]:
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    face_height_px = abs(float(landmarks[10, 1] - landmarks[152, 1])) * pixels.shape[0]
    return _sample_skin(pixels, landmarks, face_height_px)


def _sample_hair_and_length(
    pixels: NDArray[np.uint8],
    landmarks: NDArray[np.float64],
    skin_rgb: NDArray[np.uint8],
) -> tuple[list[int], str]:
    height, width = pixels.shape[:2]
    face_width = max(abs(float(landmarks[234, 0] - landmarks[454, 0])) * width, 1.0)
    face_height = max(abs(float(landmarks[10, 1] - landmarks[152, 1])) * height, 1.0)
    forehead_y = float(landmarks[10, 1]) * height
    center_x = (float(landmarks[234, 0]) + float(landmarks[454, 0])) * width * 0.5
    crown_y0 = max(0, int(forehead_y - 0.34 * face_height))
    crown_y1 = max(crown_y0 + 1, int(forehead_y - 0.04 * face_height))
    crown_x0 = max(0, int(center_x - face_width * 0.23))
    crown_x1 = min(width, int(center_x + face_width * 0.23))
    crown = pixels[crown_y0:crown_y1, crown_x0:crown_x1].reshape(-1, 3)
    skin_luminance = float(
        skin_rgb @ np.asarray([0.2126, 0.7152, 0.0722])
    )
    if len(crown):
        luminance = crown @ np.asarray([0.2126, 0.7152, 0.0722])
        hair_pixels = crown[
            (luminance > 10.0)
            & (luminance < min(185.0, max(skin_luminance * 0.82, 86.0)))
        ]
        if not len(hair_pixels):
            hair_pixels = crown
        hair_rgb = np.rint(np.median(hair_pixels, axis=0)).clip(0, 255).astype(np.uint8)
    else:
        hair_rgb = np.asarray(_DEFAULT_HAIR, dtype=np.uint8)

    hair_luminance = float(hair_rgb @ np.asarray([0.2126, 0.7152, 0.0722]))
    if hair_luminance > max(skin_luminance * 0.82, 86.0):
        hair_rgb = np.asarray(_DEFAULT_HAIR, dtype=np.uint8)
        hair_luminance = float(hair_rgb @ np.asarray([0.2126, 0.7152, 0.0722]))
    if hair_luminance > 86.0:
        hair_rgb = np.rint(
            hair_rgb.astype(np.float64) * 86.0 / max(hair_luminance, 1e-6)
        ).clip(0, 255).astype(np.uint8)
        hair_luminance = float(hair_rgb @ np.asarray([0.2126, 0.7152, 0.0722]))
    side_spans: list[float] = []
    for landmark_index, sign in ((234, -1.0), (454, 1.0)):
        edge_x = float(landmarks[landmark_index, 0]) * width
        x0 = int(np.clip(edge_x + sign * face_width * 0.18 - face_width * 0.04, 0, width - 1))
        x1 = int(np.clip(edge_x + sign * face_width * 0.02 + face_width * 0.04, 0, width))
        y0 = int(np.clip(float(landmarks[landmark_index, 1]) * height, 0, height - 1))
        y1 = int(np.clip(float(landmarks[152, 1]) * height + face_height * 0.34, y0 + 1, height))
        region = pixels[y0:y1, min(x0, x1) : max(x0, x1)]
        if region.size == 0:
            side_spans.append(0.0)
            continue
        candidate = (
            np.linalg.norm(region.astype(np.float32) - hair_rgb.astype(np.float32), axis=2) < 68.0
        )
        if abs(hair_luminance - skin_luminance) < 24.0:
            candidate |= (
                region @ np.asarray([0.2126, 0.7152, 0.0722])
            ) < skin_luminance * 0.68
        rows = np.flatnonzero(candidate.any(axis=1))
        if len(rows) < max(4, int(region.shape[0] * 0.12)):
            side_spans.append(0.0)
        else:
            side_spans.append(float(rows[-1] - rows[0] + 1) / face_height)
    hair_length = "long" if max(side_spans, default=0.0) >= 0.22 else "short"
    return hair_rgb.astype(int).tolist(), hair_length


def _detect_body_template(
    pixels: NDArray[np.uint8],
    landmarks: NDArray[np.float64],
    skin_rgb: NDArray[np.uint8],
    hair_rgb: list[int],
    hair_length: str,
) -> str:
    """Classify presentation cues without training or claiming biological gender."""
    height, width = pixels.shape[:2]
    jaw_top = int(np.clip(float(landmarks[10, 1]) * height, 0, height - 1))
    jaw_bottom = int(np.clip(float(landmarks[152, 1]) * height, jaw_top + 1, height))
    face_left = int(np.clip(float(landmarks[234, 0]) * width, 0, width - 1))
    face_right = int(np.clip(float(landmarks[454, 0]) * width, face_left + 1, width))
    lower_face = pixels[jaw_top:jaw_bottom, face_left:face_right]
    if lower_face.size == 0:
        return "male"

    skin_vec = np.asarray(skin_rgb, dtype=np.float32)
    hair_vec = np.asarray(hair_rgb, dtype=np.float32)
    lower = lower_face.astype(np.float32)
    dark_hair = np.linalg.norm(lower - hair_vec, axis=2) < 48.0
    skin_distance = np.linalg.norm(lower - skin_vec, axis=2)
    beard_stubble = (
        np.count_nonzero(dark_hair & (skin_distance > 25.0))
        / max(np.count_nonzero(skin_distance > 25.0), 1)
    )
    skin_luma = float(skin_vec @ np.asarray([0.2126, 0.7152, 0.0722]))
    hair_luma = float(hair_vec @ np.asarray([0.2126, 0.7152, 0.0722]))
    short_crop = (
        hair_length == "short"
        and hair_luma < max(skin_luma * 0.72, 115.0)
    )
    return "male" if beard_stubble >= 0.18 or short_crop else "female"


def _sample_forehead_hairline_mm(
    pixels: NDArray[np.uint8],
    landmarks: NDArray[np.float64],
    skin_rgb: NDArray[np.uint8],
    hair_rgb: list[int],
    interocular_px: float,
) -> float:
    """Estimate forehead hairline height above eyebrows (mm) from skin-to-hair transition."""
    height, width = pixels.shape[:2]
    brow_indices = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
    brow_y = float(np.min(landmarks[brow_indices, 1])) * height
    center_x = (float(landmarks[33, 0]) + float(landmarks[263, 0])) * 0.5 * width
    face_height = max(abs(float(landmarks[10, 1] - landmarks[152, 1])) * height, 1.0)
    px_per_mm = max(interocular_px / 88.0, face_height / 130.0, 0.5)

    skin_vec = np.asarray(skin_rgb, dtype=np.float32)
    hair_vec = np.asarray(hair_rgb, dtype=np.float32)
    if float(np.linalg.norm(skin_vec - hair_vec)) < 25.0:
        return 30.0

    y_start = max(0, int(brow_y - face_height * 0.45))
    y_end = max(y_start + 2, int(brow_y - face_height * 0.04))
    transitions: list[float] = []
    for offset_x in (-0.35, -0.18, 0.0, 0.18, 0.35):
        col_x = int(np.clip(center_x + offset_x * interocular_px, 0, width - 1))
        col = pixels[y_start:y_end, col_x].astype(np.float32)
        if len(col) < 6:
            continue
        d_skin = np.linalg.norm(col - skin_vec, axis=1)
        d_hair = np.linalg.norm(col - hair_vec, axis=1)
        is_hair = d_hair < d_skin * 0.85
        # Walk upward from brow toward top of head (reverse order) to find first sustained hair pixels
        rev = is_hair[::-1]
        for idx in range(len(rev) - 3):
            if rev[idx] and rev[idx + 1] and rev[idx + 2]:
                hair_row = y_end - 1 - idx
                dist_mm = (brow_y - hair_row) / px_per_mm
                if 16.0 <= dist_mm <= 52.0:
                    transitions.append(float(dist_mm))
                break
    if not transitions:
        return 30.0
    return round(float(np.clip(np.median(transitions), 22.0, 44.0)), 2)


def _photo_alignment(observation: FaceLandmarkObservation) -> tuple[dict, list[list[float]]]:
    landmarks = np.asarray(observation.normalized_xyz, dtype=np.float64)
    points = np.asarray(observation.points_xyz, dtype=np.float64)
    design = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    projection, _, _, _ = np.linalg.lstsq(design, landmarks[:, :2], rcond=None)

    left_eye = landmarks[33, :2]
    right_eye = landmarks[263, :2]
    roll = -float(np.degrees(np.arctan2(
        right_eye[1] - left_eye[1],
        right_eye[0] - left_eye[0],
    )))
    left_span = max(float(landmarks[1, 0] - landmarks[234, 0]), 1e-6)
    right_span = max(float(landmarks[454, 0] - landmarks[1, 0]), 1e-6)
    yaw = float(np.clip((left_span - right_span) / (left_span + right_span) * 70.0, -35.0, 35.0))
    eye_y = float((landmarks[33, 1] + landmarks[263, 1]) * 0.5)
    mouth_y = float((landmarks[13, 1] + landmarks[14, 1]) * 0.5)
    nose_y = float(landmarks[1, 1])
    vertical_ratio = (nose_y - eye_y) / max(mouth_y - eye_y, 1e-6)
    pitch = float(np.clip((vertical_ratio - 0.5) * 80.0, -30.0, 30.0))
    pose = {
        "yaw_deg": round(yaw, 3),
        "pitch_deg": round(pitch, 3),
        "roll_deg": round(roll, 3),
    }
    return pose, np.round(projection, 8).tolist()


def _photo_anchors_2d(
    landmarks: NDArray[np.float64],
    image_width: int,
    image_height: int,
    head_pose: dict[str, float],
) -> dict[str, dict[str, list[float]]]:
    face_width_px = max(abs(float(landmarks[234, 0] - landmarks[454, 0])) * image_width, 1.0)
    face_height_px = max(abs(float(landmarks[10, 1] - landmarks[152, 1])) * image_height, 1.0)
    yaw_radians = np.deg2rad(abs(head_pose["yaw_deg"]))
    pitch_radians = np.deg2rad(abs(head_pose["pitch_deg"]))
    yaw_scale = max(0.65, float(np.cos(yaw_radians)))
    pitch_scale = max(0.75, float(np.cos(pitch_radians)))
    screen_roll = -float(np.deg2rad(head_pose["roll_deg"]))
    cos_roll, sin_roll = np.cos(screen_roll), np.sin(screen_roll)
    anchors: dict[str, dict[str, list[float]]] = {}

    for side, indices, outward_sign in (
        ("left", (234, 132, 177), -1.0),
        ("right", (454, 361, 401), 1.0),
    ):
        origin = np.median(landmarks[list(indices), :2], axis=0)
        center_x = float(origin[0]) * image_width
        center_y = float(origin[1]) * image_height
        side_anchors: dict[str, list[float]] = {}
        for target, outward_ratio, downward_ratio in (
            ("helix", 0.08, 0.02),
            ("lobe", 0.12, 0.2),
        ):
            dx = outward_sign * face_width_px * outward_ratio * yaw_scale
            dy = face_height_px * downward_ratio * pitch_scale
            rotated_x = dx * cos_roll - dy * sin_roll
            rotated_y = dx * sin_roll + dy * cos_roll
            u = (center_x + rotated_x) / image_width
            v = (center_y + rotated_y) / image_height
            side_anchors[target] = [
                round(float(np.clip(u, 0.01, 0.99)), 6),
                round(float(np.clip(v, 0.01, 0.99)), 6),
            ]
        anchors[side] = side_anchors
    return anchors


def analyze_appearance(observation: FaceLandmarkObservation) -> dict:
    landmarks = np.asarray(observation.normalized_xyz, dtype=np.float64)
    if landmarks.shape != (478, 3) or not np.isfinite(landmarks).all():
        raise ValueError("Appearance analysis requires 478 finite MediaPipe landmarks.")
    with Image.open(observation.image_path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    image_height, image_width = pixels.shape[:2]
    face_type, ratios = _face_type(landmarks)
    face_height_px = abs(float(landmarks[10, 1] - landmarks[152, 1])) * image_height
    skin_rgb = _sample_skin(pixels, landmarks, face_height_px)
    hair_rgb, hair_length = _sample_hair_and_length(pixels, landmarks, skin_rgb)
    body_template_auto = _detect_body_template(
        pixels,
        landmarks,
        skin_rgb,
        hair_rgb,
        hair_length,
    )
    skin = skin_rgb.astype(int).tolist()
    head_pose, photo_projection = _photo_alignment(observation)
    interocular_px = float(
        np.linalg.norm(
            (landmarks[33, :2] - landmarks[263, :2])
            * np.asarray([image_width, image_height], dtype=np.float64)
        )
    )
    face_width_px = abs(float(landmarks[234, 0] - landmarks[454, 0])) * image_width
    if interocular_px <= 1e-6 or face_width_px <= 1e-6:
        raise ValueError("Photo overlay scale requires measurable eye and face widths.")
    hairline_above_brow_mm = _sample_forehead_hairline_mm(
        pixels, landmarks, skin_rgb, hair_rgb, interocular_px
    )
    return {
        "face_type": face_type,
        "face_ratios": ratios,
        "skin_rgb": skin,
        "skin_hex": _hex(skin),
        "hair_length": hair_length,
        "hair_color_rgb": hair_rgb,
        "hair_color_hex": _hex(hair_rgb),
        "hairstyle_selection": "auto",
        "applied_hair_length": hair_length,
        "hairline_above_brow_mm": hairline_above_brow_mm,
        "head_pose": head_pose,
        "visible_ear": (
            "right" if head_pose["yaw_deg"] < -4.0
            else "left" if head_pose["yaw_deg"] > 4.0
            else "both"
        ),
        "photo_projection": photo_projection,
        "photo_anchors_2d": _photo_anchors_2d(
            landmarks, image_width, image_height, head_pose
        ),
        "interocular_px": round(interocular_px, 4),
        "face_width_px": round(face_width_px, 4),
        "face_width_norm": round(face_width_px / image_width, 6),
        "interocular_to_face_width": round(interocular_px / face_width_px, 6),
        "reference_image_size": {"width": image_width, "height": image_height},
        "reference_image_name": observation.image_path.name,
        "body_template": body_template_auto,
        "body_template_auto": body_template_auto,
        "body_template_manual": False,
    }


def save_appearance(appearance: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(appearance, indent=2), encoding="utf-8")
