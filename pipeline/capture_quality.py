"""Deterministic capture-quality and manifest diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeline.ingest import compute_sharpness_and_luma
from pipeline.landmarks.face_mesh import (
    FACE_OVAL_INDICES,
    FaceLandmarkObservation,
)


LEGACY_GUIDED_VIEW_NAMES = ("front", "left_45", "right_45")
FULL_GUIDED_VIEW_NAMES = (
    "front",
    "left_45",
    "right_45",
    "left_profile",
    "right_profile",
    "left_ear_closeup",
    "right_ear_closeup",
    "nose_closeup",
    "neck_upper_chest",
)
# Unified yaw convention agreeing with face_mesh.py:
# front ~ 0 deg, left_45 ~ +45 deg, right_45 ~ -45 deg,
# left_profile ~ +90 deg, right_profile ~ -90 deg.
EXPECTED_YAW_DEG = {
    "front": 0.0,
    "left_45": 45.0,
    "right_45": -45.0,
    "left_profile": 90.0,
    "right_profile": -90.0,
}
EXPECTED_YAW_RANGE_DEG = {
    "front": (-20.0, 20.0),
    "left_45": (25.0, 55.0),
    "right_45": (-55.0, -25.0),
    "left_profile": (60.0, 95.0),
    "right_profile": (-95.0, -60.0),
}
FACE_EXPECTED_VIEWS = {
    "front",
    "left_45",
    "right_45",
    "left_profile",
    "right_profile",
    "nose_closeup",
}


def _face_bbox(observation: FaceLandmarkObservation) -> np.ndarray:
    points = np.asarray(observation.normalized_xyz, dtype=np.float64)[
        list(FACE_OVAL_INDICES),
        :2,
    ]
    return np.asarray(
        [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()],
        dtype=np.float64,
    )


def _intersection_over_union(first: np.ndarray, second: np.ndarray) -> float:
    intersection = np.maximum(
        0.0,
        np.minimum(first[2:], second[2:])
        - np.maximum(first[:2], second[:2]),
    )
    intersection_area = float(intersection[0] * intersection[1])
    first_area = float((first[2] - first[0]) * (first[3] - first[1]))
    second_area = float((second[2] - second[0]) * (second[3] - second[1]))
    return intersection_area / max(first_area + second_area - intersection_area, 1e-8)


def analyze_capture_quality(
    selected_views_dir: Path,
    manifest: dict,
    observations: list[FaceLandmarkObservation],
) -> dict:
    """Return measured quality diagnostics without claiming unseen anatomy."""
    supplied_names = tuple(
        manifest.get("view_names", ())
        or [
            item.get("view_name")
            for item in manifest.get("views", [])
            if item.get("view_name")
        ]
    )
    full_profile = set(supplied_names) == set(FULL_GUIDED_VIEW_NAMES)
    required = FULL_GUIDED_VIEW_NAMES if full_profile else LEGACY_GUIDED_VIEW_NAMES
    missing = [name for name in required if name not in supplied_names]
    unexpected = [name for name in supplied_names if name not in required]

    observation_by_name = {
        item.view_name: item
        for item in observations
        if item.view_name is not None
    }
    view_diagnostics: dict[str, dict] = {}
    for name in supplied_names:
        observation = observation_by_name.get(name)
        expected_yaw = EXPECTED_YAW_DEG.get(name)
        yaw_error = (
            abs(float(observation.yaw_deg) - expected_yaw)
            if observation is not None and expected_yaw is not None
            else None
        )
        face_expected = name in FACE_EXPECTED_VIEWS
        view_diagnostics[name] = {
            "face_visibility": (
                "detected" if observation is not None
                else "not_detected" if face_expected
                else "not_applicable"
            ),
            "pose_estimated": observation is not None and expected_yaw is not None,
            "estimated_yaw_deg": (
                round(float(observation.yaw_deg), 3)
                if observation is not None
                else None
            ),
            "estimated_pitch_deg": (
                round(float(observation.pitch_deg), 3)
                if observation is not None
                else None
            ),
            "estimated_roll_deg": (
                round(float(observation.roll_deg), 3)
                if observation is not None
                else None
            ),
            "expected_yaw_deg": expected_yaw,
            "yaw_error_deg": round(yaw_error, 3) if yaw_error is not None else None,
            "pose_in_expected_range": (
                (
                    EXPECTED_YAW_RANGE_DEG[name][0]
                    <= float(observation.yaw_deg)
                    <= EXPECTED_YAW_RANGE_DEG[name][1]
                )
                if observation is not None and name in EXPECTED_YAW_RANGE_DEG
                else None
            ),
            "ear_visibility": (
                "manual_confirmation_required"
                if name in {"left_ear_closeup", "right_ear_closeup"}
                else "mediapipe_does_not_detect_anatomical_ear_landmarks"
            ),
        }

    overlap_scores: list[float] = []
    observed = [
        item
        for item in observations
        if item.view_name in FACE_EXPECTED_VIEWS
    ]
    for first_index, first in enumerate(observed):
        first_bbox = _face_bbox(first)
        for second in observed[first_index + 1 :]:
            overlap_scores.append(_intersection_over_union(first_bbox, _face_bbox(second)))

    view_files = sorted(selected_views_dir.glob("*.png"))
    blur_exposure: dict[str, dict] = {}
    for path in view_files:
        from PIL import Image

        with Image.open(path) as image:
            sharpness, luma = compute_sharpness_and_luma(image.convert("RGB"))
        blur_exposure[path.name] = {
            "sharpness": round(sharpness, 4),
            "luma": round(luma, 4),
            "accepted": sharpness >= 15.0 and 15.0 <= luma <= 245.0,
        }

    face_views = [
        name
        for name in supplied_names
        if name in FACE_EXPECTED_VIEWS
    ]
    face_detected = all(
        name in observation_by_name
        for name in face_views
    )
    pose_valid = all(
        (
            view_diagnostics[name]["yaw_error_deg"] is None
            or view_diagnostics[name]["yaw_error_deg"] <= 25.0
            or bool(view_diagnostics[name]["pose_in_expected_range"])
        )
        and (
            view_diagnostics[name]["pose_in_expected_range"] is None
            or bool(view_diagnostics[name]["pose_in_expected_range"])
        )
        and (
            view_diagnostics[name]["estimated_pitch_deg"] is None
            or abs(float(view_diagnostics[name]["estimated_pitch_deg"])) <= 30.0
        )
        and (
            view_diagnostics[name]["estimated_roll_deg"] is None
            or abs(float(view_diagnostics[name]["estimated_roll_deg"])) <= 25.0
        )
        for name in face_views
    )
    quality_pass = (
        full_profile
        and not missing
        and not unexpected
        and face_detected
        and pose_valid
        and all(item["accepted"] for item in blur_exposure.values())
    )
    return {
        "capture_profile": "full_nine_view" if full_profile else "legacy_three_view",
        "required_views": list(required),
        "missing_views": missing,
        "unexpected_views": unexpected,
        "quality_pass": quality_pass,
        "quality_status": (
            "ready_for_full_reconstruction"
            if quality_pass
            else "legacy_low_confidence"
            if not full_profile
            else "recapture_required"
        ),
        "face_visibility": {
            "all_expected_faces_detected": face_detected,
            "detector": "mediapipe_face_landmarker",
        },
        "pose_estimation": {
            "camera_intrinsics_estimated": False,
            "camera_pose_estimated": bool(observations),
            "pose_valid": pose_valid,
            "method": "mediapipe_landmark_yaw_prior",
        },
        "frame_overlap": {
            "mean_iou": (
                round(float(np.mean(overlap_scores)), 4)
                if overlap_scores
                else None
            ),
            "pair_count": len(overlap_scores),
        },
        "blur_exposure": blur_exposure,
        "views": view_diagnostics,
        "limitations": [
            "MediaPipe detects face landmarks, not anatomical ear landmarks.",
            "Ear close-ups require manual confirmation in the 3D viewer.",
            "Camera intrinsics are not estimated from browser capture metadata.",
        ],
    }
