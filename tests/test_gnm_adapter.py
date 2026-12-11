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
    assert list(short.visual.material.baseColorFactor[:3]) == [22, 20, 20]
    assert long.visual.material.roughnessFactor == 0.68
    assert long.visual.material.metallicFactor == 0.0
    hair_surface_distances = cKDTree(head.vertices).query(long.vertices)[0]
    assert hair_surface_distances.min() < 0.2
    assert 6.5 < hair_surface_distances.max() < 9.5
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


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_builds_male_and_female_studio_busts():
    template = GnmTemplateAdapter()
    head = template.generate_mesh()
    male = template.generate_studio_bust("male", head_mesh=head)
    female = template.generate_studio_bust("female", head_mesh=head)

    assert {"studio_bust", "studio_shirt_collar"} <= set(male)
    assert {"studio_bust", "studio_shirt_collar"} <= set(female)
    assert male["studio_bust"].bounds[1, 0] > female["studio_bust"].bounds[1, 0]
    assert np.allclose(
        male["studio_bust"].visual.material.baseColorFactor[:3],
        [30, 36, 52],
    )
    assert np.allclose(
        female["studio_bust"].visual.material.baseColorFactor[:3],
        [225, 216, 204],
    )


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_multiview_perspective_ba_and_nose_ear_anchors():
    import cv2
    from scipy.spatial.transform import Rotation
    from pipeline.templates.gnm_landmarks_map import (
        EXTRA_SURFACE_LANDMARKS,
        HEAD_SPARSE_68_INDICES,
        HEAD_SPARSE_68_WEIGHTS,
    )

    template = GnmTemplateAdapter()
    rng = np.random.default_rng(7)
    gt_identity = np.zeros(len(template._model["identity_names"]), dtype=np.float64)
    gt_identity[:8] = [0.9, -0.6, 0.4, -0.5, 0.3, -0.2, 0.25, -0.15]
    gt_verts = template._generate_vertices(gt_identity)

    # Project 478 MediaPipe-compatible landmarks into 3 perspective views
    re_c = gt_verts[template._group("right_eye") > 0.5].mean(axis=0)
    le_c = gt_verts[template._group("left_eye") > 0.5].mean(axis=0)
    lm68 = np.einsum("kw,kwc->kc", HEAD_SPARSE_68_WEIGHTS, gt_verts[HEAD_SPARSE_68_INDICES])

    from pipeline.templates.gnm_landmarks_map import _SPARSE_68_MEDIAPIPE_SPEC

    W, H = 640, 480
    f = 680.0
    K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]])
    norm_views = []
    for yaw_deg in (0.0, -35.0, 35.0):
        R = Rotation.from_euler("yx", [yaw_deg, 180.0], degrees=True).as_matrix()
        t = np.array([0.0, 295.0, 620.0]) - R @ np.array([0.0, 295.0, 0.0])
        t = np.array([0.0, 0.0, 650.0]) - R @ np.array([0.0, 290.0, 100.0])
        # Build synthetic 478 normalized coords matching the spec
        norm = np.full((478, 3), 0.5, dtype=np.float64)
        for idx_68, spec in enumerate(_SPARSE_68_MEDIAPIPE_SPEC):
            cam = R @ lm68[idx_68] + t
            u = (f * cam[0] / cam[2] + W * 0.5) / W
            v = (f * cam[1] / cam[2] + H * 0.5) / H
            targets = list(spec) if isinstance(spec, tuple) else [spec]
            for mp_i in targets:
                norm[mp_i] = [u, v, 0.0]
        for mp_i, pt_3d in ((468, re_c), (473, le_c)):
            cam = R @ pt_3d + t
            norm[mp_i] = [(f * cam[0] / cam[2] + W * 0.5) / W, (f * cam[1] / cam[2] + H * 0.5) / H, 0.0]
        for mp_i, gnm_vi, _ in EXTRA_SURFACE_LANDMARKS:
            cam = R @ gt_verts[gnm_vi] + t
            norm[mp_i] = [(f * cam[0] / cam[2] + W * 0.5) / W, (f * cam[1] / cam[2] + H * 0.5) / H, 0.0]
        norm_views.append(norm)

    mesh = template.generate_mesh(
        {
            "normalized_landmarks_views": norm_views,
            "image_sizes_views": [(W, H)] * 3,
            "view_names_views": ["front", "left_45", "right_45"],
        }
    )
    assert template.last_fit_metrics["fitting_mode"] == "multiview_perspective_ba"
    assert template.last_fit_metrics["mean_reprojection_error_px"] < 2.5
    assert "gnm_uvs" in mesh.metadata
    assert len(template.last_view_cameras) == 3

    ear_anchors = template.ear_landmarks_for_mesh(mesh, offset_mm=0.3)
    nose_anchors = template.nose_anchors_for_mesh(mesh, offset_mm=0.25)
    assert {"nose_pin_left", "nose_pin_right", "nose_septum"} == set(nose_anchors)
    for side in ("left", "right"):
        assert ear_anchors[side]["lobe_tip"]["normal_xyz"][0] * (-1.0 if side == "left" else 1.0) > 0.5


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_gnm_eye_recess_and_shading_materials():
    template = GnmTemplateAdapter()
    head = template.generate_mesh()
    eyes = template.generate_eye_meshes()
    assert set(eyes) == {"eyeballs", "irises", "pupils"}

    sclera_mat = eyes["eyeballs"].visual.material
    iris_mat = eyes["irises"].visual.material
    assert list(sclera_mat.baseColorFactor[:3]) == [189, 182, 174]
    assert sclera_mat.roughnessFactor == 0.45
    assert sclera_mat.metallicFactor == 0.0
    assert list(iris_mat.baseColorFactor[:3]) == [35, 24, 17]

    # Eyeballs sit recessed (~6.2 mm max Z vs >7.0 mm prior to -1.5 mm recess) inside the sockets
    assert float(eyes["eyeballs"].vertices[:, 2].max()) < 6.5
    assert float(eyes["eyeballs"].vertices[:, 2].max()) > 4.5
    assert float(head.vertices[:, 2].max()) > 35.0


