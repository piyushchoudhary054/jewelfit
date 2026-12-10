from __future__ import annotations

import numpy as np
import pytest

from pipeline.templates.gnm_adapter import (
    DEFAULT_MODEL_PATH,
    GNM_V3_EAR_VERTEX_INDICES,
    GNMHeadAdapter,
    FACE_OVAL_INDICES,
    _points_inside_polygon,
    _fit_similarity,
)


def test_fit_similarity_recovers_scale_rotation_and_translation():
    source = np.asarray(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ]
    )
    angle = np.deg2rad(22.0)
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    expected_scale = 1.7
    expected_translation = np.asarray([8.0, -4.0, 2.0])
    target = expected_scale * source @ rotation + expected_translation

    scale, fitted_rotation, translation = _fit_similarity(source, target)

    assert scale == pytest.approx(expected_scale)
    assert np.allclose(fitted_rotation, rotation)
    assert np.allclose(translation, expected_translation)


def test_gnm_adapter_requires_a_local_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="GNM Head model not found"):
        GNMHeadAdapter(tmp_path / "missing.npz")


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_head_loads_verified_ear_vertices_and_metric_frames():
    template = GNMHeadAdapter()
    anchors = template.default_ear_landmarks()

    assert template.template_name == "google_gnm_head_v3"
    assert set(anchors) == {"left", "right"}
    assert GNM_V3_EAR_VERTEX_INDICES == {
        "left": {
            "lobe_tip": 2485,
            "tragus": 2986,
            "helix_apex": 2930,
            "antihelix": 2998,
            "concha_center": 5026,
        },
        "right": {
            "lobe_tip": 8613,
            "tragus": 9114,
            "helix_apex": 9058,
            "antihelix": 9126,
            "concha_center": 11154,
        },
    }
    for side in ("left", "right"):
        assert set(anchors[side]) == {
            "lobe_tip",
            "tragus",
            "helix_apex",
            "antihelix",
            "concha_center",
        }
        for landmark in anchors[side].values():
            normal = np.asarray(landmark["normal_xyz"])
            up = np.asarray(landmark["up_xyz"])
            assert np.linalg.norm(normal) == pytest.approx(1.0, abs=1e-4)
            assert np.linalg.norm(up) == pytest.approx(1.0, abs=1e-4)
            assert abs(float(np.dot(normal, up))) < 1e-4
            side_sign = -1.0 if side == "left" else 1.0
            assert normal[0] * side_sign > 0.0

    assert anchors["left"]["lobe_tip"]["position_xyz"][0] < 0.0
    assert anchors["right"]["lobe_tip"]["position_xyz"][0] > 0.0


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_head_fits_mediapipe_landmarks_and_trims_front_face():
    template = GNMHeadAdapter()
    angles = np.linspace(0.0, 2.0 * np.pi, 478, endpoint=False)
    landmarks = np.column_stack(
        (
            38.0 * np.cos(angles),
            23.0 + 51.0 * np.sin(angles),
            8.0 * np.maximum(np.cos(angles), 0.0),
        )
    )
    landmarks[33] = [-31.5, 23.0, 0.0]
    landmarks[263] = [31.5, 23.0, 0.0]

    mesh = template.generate_mesh({"face_landmarks_xyz": landmarks})

    assert len(mesh.vertices) > 5000
    assert len(mesh.faces) > 10000
    assert np.isfinite(mesh.vertices).all()
    assert mesh.bounds[0, 0] < 0.0 < mesh.bounds[1, 0]
    assert np.all(np.ptp(mesh.vertices, axis=0) > 200.0)
    triangles = mesh.vertices[mesh.faces]
    inside_face = _points_inside_polygon(
        triangles[:, :, :2].mean(axis=1),
        landmarks[np.asarray(FACE_OVAL_INDICES), :2],
    )
    assert not np.any((triangles[:, :, 2].max(axis=1) > 10.0) & inside_face)


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_is_selected_as_the_primary_template():
    from pipeline.templates.flame_adapter import get_active_template

    assert isinstance(get_active_template(), GNMHeadAdapter)
