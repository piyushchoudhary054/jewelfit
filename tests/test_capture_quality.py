from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from pipeline.capture_quality import analyze_capture_quality
from pipeline.landmarks.face_mesh import FACE_OVAL_INDICES, FaceLandmarkObservation


def _obs(tmp_path: Path, view_name: str, yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> FaceLandmarkObservation:
    path = tmp_path / f"{view_name}.png"
    rng = np.random.default_rng(abs(hash(view_name)) % 10000)
    pixels = rng.integers(50, 200, size=(128, 128, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)

    norm = np.full((478, 3), 0.5, dtype=np.float64)
    for idx in FACE_OVAL_INDICES:
        norm[idx, :2] = [0.4, 0.4]
    norm[10, :2] = [0.5, 0.2]
    norm[152, :2] = [0.5, 0.8]
    norm[234, :2] = [0.3, 0.5]
    norm[454, :2] = [0.7, 0.5]
    return FaceLandmarkObservation(
        image_path=path,
        points_xyz=np.zeros((478, 3), dtype=np.float64),
        normalized_xyz=norm,
        triangles=np.zeros((0, 3), dtype=np.int32),
        eye_center_px=(64.0, 64.0),
        pixels_per_mm_x=1.0,
        pixels_per_mm_y=1.0,
        view_name=view_name,
        yaw_deg=yaw_deg,
        quality_score=0.8,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
    )


def test_capture_quality_accepts_unified_yaw_convention_for_nine_views(tmp_path):
    manifest = {
        "view_names": [
            "front",
            "left_45",
            "right_45",
            "left_profile",
            "right_profile",
            "left_ear_closeup",
            "right_ear_closeup",
            "nose_closeup",
            "neck_upper_chest",
        ]
    }
    observations = [
        _obs(tmp_path, "front", 2.0),
        _obs(tmp_path, "left_45", 42.0),
        _obs(tmp_path, "right_45", -41.0),
        _obs(tmp_path, "left_profile", 75.0),
        _obs(tmp_path, "right_profile", -78.0),
        _obs(tmp_path, "nose_closeup", 1.5),
    ]
    report = analyze_capture_quality(tmp_path, manifest, observations)
    assert report["pose_estimation"]["pose_valid"] is True
    assert report["quality_pass"] is True
    assert report["views"]["left_45"]["expected_yaw_deg"] == 45.0
    assert report["views"]["right_45"]["expected_yaw_deg"] == -45.0
    assert report["views"]["left_profile"]["expected_yaw_deg"] == 90.0
    assert report["views"]["right_profile"]["expected_yaw_deg"] == -90.0
    assert report["views"]["left_45"]["yaw_error_deg"] == 3.0


def test_capture_quality_rejects_reversed_yaw_and_extreme_pitch(tmp_path):
    manifest = {"view_names": ["front", "left_45", "right_45"]}
    reversed_obs = [
        _obs(tmp_path, "front", 0.0),
        _obs(tmp_path, "left_45", -42.0),
        _obs(tmp_path, "right_45", 41.0),
    ]
    report = analyze_capture_quality(tmp_path, manifest, reversed_obs)
    assert report["pose_estimation"]["pose_valid"] is False
    assert report["views"]["left_45"]["yaw_error_deg"] == 87.0

    bad_pitch_obs = [
        _obs(tmp_path, "front", 0.0, pitch_deg=42.0),
        _obs(tmp_path, "left_45", 42.0),
        _obs(tmp_path, "right_45", -42.0),
    ]
    pitch_report = analyze_capture_quality(tmp_path, manifest, bad_pitch_obs)
    assert pitch_report["pose_estimation"]["pose_valid"] is False
