from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

import pytest

from pipeline.landmarks.appearance_analyzer import _face_type, analyze_appearance
from pipeline.landmarks.face_mesh import FaceLandmarkObservation


def _observation(image_path):
    landmarks = np.full((478, 3), 0.5, dtype=np.float64)
    landmarks[:, 2] = 0.0
    landmarks[10, :2] = [0.5, 0.18]
    landmarks[152, :2] = [0.5, 0.82]
    landmarks[127, :2] = [0.27, 0.30]
    landmarks[356, :2] = [0.73, 0.30]
    landmarks[234, :2] = [0.25, 0.49]
    landmarks[454, :2] = [0.75, 0.49]
    landmarks[132, :2] = [0.27, 0.50]
    landmarks[177, :2] = [0.29, 0.55]
    landmarks[361, :2] = [0.73, 0.50]
    landmarks[401, :2] = [0.71, 0.55]
    landmarks[172, :2] = [0.34, 0.68]
    landmarks[397, :2] = [0.66, 0.68]
    landmarks[50, :2] = [0.37, 0.53]
    landmarks[280, :2] = [0.63, 0.53]
    landmarks[6, :2] = [0.50, 0.45]
    landmarks[9, :2] = [0.50, 0.25]
    landmarks[33, :2] = [0.42, 0.42]
    landmarks[263, :2] = [0.58, 0.42]
    landmarks[1, :2] = [0.50, 0.53]
    landmarks[13, :2] = [0.50, 0.64]
    landmarks[14, :2] = [0.50, 0.66]
    return FaceLandmarkObservation(
        image_path=image_path,
        points_xyz=np.column_stack(
            ((landmarks[:, 0] - 0.5) * 100, (0.5 - landmarks[:, 1]) * 100, landmarks[:, 2])
        ),
        normalized_xyz=landmarks,
        triangles=np.zeros((0, 3), dtype=np.int32),
        eye_center_px=(256.0, 256.0),
        pixels_per_mm_x=1.0,
        pixels_per_mm_y=1.0,
    )


def test_appearance_detects_face_shape_skin_tone_and_long_hair(tmp_path):
    image = Image.new("RGB", (512, 512), (220, 220, 220))
    draw = ImageDraw.Draw(image)
    dark_hair = (48, 34, 27)
    draw.rectangle((196, 0, 316, 78), fill=dark_hair)
    draw.rectangle((78, 260, 132, 445), fill=dark_hair)
    draw.rectangle((380, 260, 434, 445), fill=dark_hair)
    skin = (190, 132, 103)
    for point in ((0.37, 0.53), (0.63, 0.53), (0.5, 0.45), (0.5, 0.235)):
        x, y = round(point[0] * 512), round(point[1] * 512)
        draw.rectangle((x - 10, y - 10, x + 10, y + 10), fill=skin)
    path = tmp_path / "appearance.png"
    image.save(path)

    observation = _observation(path)
    profile = analyze_appearance(observation)

    assert profile["face_type"] == "heart"
    assert profile["skin_rgb"] == list(skin)
    assert profile["skin_hex"] == "#be8467"
    assert profile["hair_length"] == "long"
    assert profile["hair_color_rgb"] == list(dark_hair)
    assert profile["reference_image_name"] == path.name
    assert profile["photo_projection"] is not None
    assert profile["interocular_px"] > 0
    assert 0 < profile["interocular_to_face_width"] < 1
    assert profile["face_width_norm"] == pytest.approx(0.5)
    assert profile["visible_ear"] == "both"
    assert profile["body_template"] == "female"
    assert profile["body_template_auto"] == "female"
    assert profile["body_template_manual"] is False
    assert profile["photo_anchors_2d"]["left"]["lobe"][1] > profile["photo_anchors_2d"]["left"]["helix"][1]
    assert profile["photo_anchors_2d"]["right"]["lobe"][1] > profile["photo_anchors_2d"]["right"]["helix"][1]
    assert set(profile["head_pose"]) == {"yaw_deg", "pitch_deg", "roll_deg"}
    assert all(np.isfinite(value) for value in profile["head_pose"].values())
    projection = np.asarray(profile["photo_projection"])
    points = np.column_stack((observation.points_xyz, np.ones(478)))
    assert np.allclose(points[[10, 152, 234, 454]] @ projection, observation.normalized_xyz[[10, 152, 234, 454], :2])


@pytest.mark.parametrize(
    ("nose_x", "visible_ear"),
    [(0.53, "left"), (0.47, "right")],
)
def test_appearance_detects_more_visible_ear_from_yaw(tmp_path, nose_x, visible_ear):
    image_path = tmp_path / f"yaw-{nose_x}.png"
    Image.new("RGB", (512, 512), (180, 150, 130)).save(image_path)
    observation = _observation(image_path)
    landmarks = observation.normalized_xyz.copy()
    landmarks[1, 0] = nose_x
    yawed = FaceLandmarkObservation(
        image_path=observation.image_path,
        points_xyz=observation.points_xyz,
        normalized_xyz=landmarks,
        triangles=observation.triangles,
        eye_center_px=observation.eye_center_px,
        pixels_per_mm_x=observation.pixels_per_mm_x,
        pixels_per_mm_y=observation.pixels_per_mm_y,
    )

    profile = analyze_appearance(yawed)

    assert profile["visible_ear"] == visible_ear


@pytest.mark.parametrize(
    ("height", "forehead", "jaw", "expected"),
    [
        (0.59, 0.46, 0.45, "round"),
        (0.68, 0.46, 0.46, "square"),
        (0.80, 0.46, 0.40, "oblong"),
        (0.68, 0.46, 0.40, "oval"),
        (0.64, 0.46, 0.32, "heart"),
    ],
)
def test_face_type_categories(height, forehead, jaw, expected):
    landmarks = np.full((478, 3), 0.5, dtype=np.float64)
    landmarks[10, 1] = 0.1
    landmarks[152, 1] = 0.1 + height
    landmarks[127, 0] = 0.5 - forehead / 2
    landmarks[356, 0] = 0.5 + forehead / 2
    landmarks[234, 0] = 0.25
    landmarks[454, 0] = 0.75
    landmarks[172, 0] = 0.5 - jaw / 2
    landmarks[397, 0] = 0.5 + jaw / 2

    face_type, _ = _face_type(landmarks)

    assert face_type == expected


def test_appearance_defaults_to_short_hair_when_side_regions_are_clear(tmp_path):
    image = Image.new("RGB", (512, 512), (220, 220, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((196, 0, 316, 78), fill=(48, 34, 27))
    path = tmp_path / "short.png"
    image.save(path)

    profile = analyze_appearance(_observation(path))

    assert profile["hair_length"] == "short"
