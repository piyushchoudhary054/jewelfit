from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline.templates.gnm_adapter import (
    DEFAULT_MODEL_PATH,
    GNM_V3_EAR_VERTEX_INDICES,
    GnmTemplateAdapter,
    GNMHeadAdapter,
    _fit_similarity,
)
from pipeline.templates.hair_builder import build_hair_mesh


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
        GnmTemplateAdapter(tmp_path / "missing.npz")


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_head_loads_verified_ear_vertices_and_metric_frames():
    template = GnmTemplateAdapter()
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
        assert {"lobe_tip", "tragus", "helix_apex", "concha_center"} <= set(anchors[side])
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
def test_gnm_head_fits_mediapipe_landmarks_as_one_skin_surface():
    template = GnmTemplateAdapter()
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
    assert len(mesh.faces) > 20000
    assert np.isfinite(mesh.vertices).all()
    assert mesh.bounds[0, 0] < 0.0 < mesh.bounds[1, 0]
    assert np.all(np.ptp(mesh.vertices, axis=0) > 200.0)
    assert np.isfinite(template._last_transform[0]).all()
    assert np.any(np.abs(template._last_transform[0][:40]) > 1e-4)
    assert np.all(template._last_transform[0][40:] == 0.0)


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_fits_shared_identity_across_three_independently_posed_views():
    from scipy.spatial.transform import Rotation

    template = GnmTemplateAdapter()
    angles = np.linspace(0.0, 2.0 * np.pi, 478, endpoint=False)
    front = np.column_stack(
        (
            39.0 * np.cos(angles),
            21.0 + 54.0 * np.sin(angles),
            10.0 * np.maximum(np.cos(angles), 0.0),
        )
    )
    front[33] = [-31.5, 23.0, 0.0]
    front[263] = [31.5, 23.0, 0.0]
    left = front @ Rotation.from_euler("y", -35, degrees=True).as_matrix().T
    right = front @ Rotation.from_euler("y", 35, degrees=True).as_matrix().T
    left += np.asarray([8.0, -2.0, 4.0])
    right += np.asarray([-6.0, 3.0, 2.0])

    mesh = template.generate_mesh(
        {
            "face_landmarks_views_xyz": [front, left, right],
            "front_view_index": 0,
        }
    )

    assert len(mesh.vertices) > 5000
    assert len(template.last_view_transforms) == 3
    assert template.last_fit_metrics["view_count"] == 3
    assert template.last_fit_metrics["identity_components"] == 40
    assert template.last_fit_metrics["landmark_count"] == 3 * 478
    assert np.any(np.abs(template._last_transform[0][:40]) > 1e-4)


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_ear_anchors_are_snapped_to_the_reconstructed_surface():
    template = GnmTemplateAdapter()
    mesh = template.generate_mesh()
    anchors = template.ear_landmarks_for_mesh(mesh, offset_mm=0.3)

    for side in ("left", "right"):
        for anchor in anchors[side].values():
            index = anchor["surface_vertex_index"]
            surface_vertex = mesh.vertices[index]
            offset_position = np.asarray(anchor["position_xyz"])
            assert np.linalg.norm(offset_position - surface_vertex) == pytest.approx(0.3, abs=1e-3)
            assert np.linalg.norm(anchor["normal_xyz"]) == pytest.approx(1.0, abs=1e-4)
            assert np.linalg.norm(anchor["up_xyz"]) == pytest.approx(1.0, abs=1e-4)
            assert abs(float(np.dot(anchor["normal_xyz"], anchor["up_xyz"]))) < 1e-4


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_solved_ear_anchors_remain_within_one_mm_of_exported_head_surface(tmp_path):
    import trimesh
    from pipeline.landmarks.ear_anchors import solve_ear_anchors

    template = GnmTemplateAdapter()
    head = template.generate_mesh()
    scene = trimesh.Scene()
    scene.add_geometry(head, node_name="head_skin", geom_name="head_skin")
    scene.export(tmp_path / "reconstructed.glb")
    anchors = solve_ear_anchors(tmp_path)
    loaded = trimesh.load(tmp_path / "reconstructed.glb", force="scene")
    exported_head = loaded.geometry["head_skin"]

    for side in ("left", "right"):
        for landmark in anchors["ears"][side]["landmarks"].values():
            point = np.asarray(landmark["position_xyz"])
            distance = np.linalg.norm(exported_head.vertices - point, axis=1).min()
            assert distance < 1.0


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_manual_ear_annotations_snap_store_normals_and_delete(tmp_path):
    import json
    import trimesh
    from pipeline.landmarks.ear_anchors import solve_ear_anchors

    template = GnmTemplateAdapter()
    head = template.generate_mesh()
    scene = trimesh.Scene()
    scene.add_geometry(head, node_name="head_skin", geom_name="head_skin")
    scene.export(tmp_path / "reconstructed.glb")
    source = template.ear_landmarks_for_mesh(head, offset_mm=0.0)
    point = source["left"]["lobe_tip"]["position_xyz"]

    solved = solve_ear_anchors(
        tmp_path,
        manual_overrides={
            "left": {
                "ear_attachment": {"position_xyz": point},
            },
        },
    )

    annotation = json.loads(
        (tmp_path / "ear_annotations.json").read_text(encoding="utf-8")
    )["annotations"]["left"]["ear_attachment"]
    assert annotation["source"] == "manual"
    assert annotation["confidence"] >= 0.0
    assert np.linalg.norm(annotation["normal_xyz"]) == pytest.approx(1.0, abs=1e-4)
    assert np.linalg.norm(annotation["up_xyz"]) == pytest.approx(1.0, abs=1e-4)
    assert "ear_attachment" in solved["ears"]["left"]["targets"]

    deleted = solve_ear_anchors(
        tmp_path,
        delete_annotations={"left": ["ear_attachment"]},
    )
    assert "ear_attachment" not in deleted["ears"]["left"]["targets"]


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_builds_short_and_ear_clear_long_hair():
    template = GnmTemplateAdapter()
    head = template.generate_mesh()

    short = build_hair_mesh(head, "short")
    long = build_hair_mesh(head, "long", hair_rgb=[28, 24, 22])

    assert len(short.faces) > 100
    assert len(long.faces) > len(short.faces)
    assert list(long.visual.material.baseColorFactor[:3]) == [28, 24, 22]
    assert long.visual.material.roughnessFactor == 0.65
    assert long.visual.material.metallicFactor == 0.0
    hair_surface_distances = cKDTree(head.vertices).query(long.vertices)[0]
    assert hair_surface_distances.min() < 0.2
    assert 4.0 < hair_surface_distances.max() < 5.2
    assert long.is_watertight
    centers = long.triangles_center
    ear_front = centers[
        (np.abs(centers[:, 0]) > 56)
        & (centers[:, 1] > -45)
        & (centers[:, 1] < 30)
        & (centers[:, 2] > -75)
    ]
    assert len(ear_front) == 0


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_is_selected_as_the_primary_template():
    from pipeline.templates.flame_adapter import get_active_template

    assert isinstance(get_active_template(), GNMHeadAdapter)
