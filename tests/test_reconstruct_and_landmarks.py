from __future__ import annotations

import json
import numpy as np
import struct
import trimesh
from pathlib import Path
from PIL import Image
import pytest

from pipeline.ingest import ingest_media
from pipeline.landmarks.ear_anchors import solve_ear_anchors
from pipeline.landmarks.face_mesh import (
    FACE_OVAL_INDICES,
    FaceLandmarkObservation,
    _face_mesh_triangles,
)
from pipeline.reconstruct.face_texture import (
    _vertex_image_uvs,
    apply_face_texture,
    clamp_glb_texture_wrapping,
)
from pipeline.reconstruct.neural_fallback import NeuralFallbackBackend
from scripts.generate_synthetic_data import generate_synthetic_dataset
from pipeline.templates.parametric_proxy import ParametricHeadEarProxy


def _face_landmarks():
    angles = np.linspace(0.0, 2.0 * np.pi, 478, endpoint=False)
    points = np.column_stack(
        (55.0 * np.cos(angles), 23.0 + 72.0 * np.sin(angles), 8.0 * np.cos(angles))
    )
    for ordinal, index in enumerate(FACE_OVAL_INDICES):
        angle = 2.0 * np.pi * ordinal / len(FACE_OVAL_INDICES)
        points[index] = [
            55.0 * np.cos(angle),
            23.0 + 72.0 * np.sin(angle),
            8.0 * np.cos(angle),
        ]
    points[33] = [-31.5, 23.0, 0.0]
    points[263] = [31.5, 23.0, 0.0]
    points[1] = [0.0, 2.0, 18.0]
    return points


def _face_observation(image_path: Path):
    import mediapipe as mp

    normalized = np.zeros((478, 3), dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * np.pi, 478, endpoint=False)
    points = np.column_stack(
        (
            55.0 * np.cos(angles),
            55.0 * np.sin(angles),
            8.0 * np.sin(2.0 * angles),
        )
    )
    points[10] = [0.0, 57.0, 0.0]
    points[152] = [0.0, -57.0, 0.0]
    points[33] = [-31.5, 15.0, 0.0]
    points[263] = [31.5, 15.0, 0.0]
    points[133] = [-14.0, 15.0, 0.0]
    points[362] = [14.0, 15.0, 0.0]
    points[468] = [-22.0, 15.0, 1.0]
    points[473] = [22.0, 15.0, 1.0]
    normalized[:, 0] = 0.5 + points[:, 0] / 150.0
    normalized[:, 1] = 0.5 - points[:, 1] / 150.0
    normalized[:, 2] = -points[:, 2] / 150.0
    for ordinal, index in enumerate(FACE_OVAL_INDICES):
        angle = np.pi / 2.0 - ordinal * 2.0 * np.pi / (len(FACE_OVAL_INDICES) - 1)
        normalized[index, :2] = [0.5 + 0.24 * np.cos(angle), 0.5 - 0.34 * np.sin(angle)]
        points[index, 0] = (normalized[index, 0] - 0.5) * 150.0
        points[index, 1] = (0.5 - normalized[index, 1]) * 150.0

    image_width, image_height = Image.open(image_path).size
    eye_center_px = (image_width * 0.5, image_height * 0.42)
    eye_distance_px = image_width * 0.16
    scale = 63.0 / eye_distance_px
    return FaceLandmarkObservation(
        image_path=image_path,
        points_xyz=points,
        normalized_xyz=normalized,
        triangles=_face_mesh_triangles(mp),
        eye_center_px=eye_center_px,
        pixels_per_mm_x=1.0 / scale,
        pixels_per_mm_y=1.0 / scale,
    )


def test_detailed_proxy_deforms_to_478_face_landmarks():
    proxy = ParametricHeadEarProxy()
    base_mesh = proxy.generate_mesh()
    fitted_mesh = proxy.generate_mesh({"face_landmarks_xyz": _face_landmarks()})

    assert proxy.template_name == "detailed_parametric_head_ear_v2"
    assert len(base_mesh.vertices) > 5000
    assert len(fitted_mesh.vertices) == len(base_mesh.vertices)
    assert np.max(np.abs(fitted_mesh.bounds - base_mesh.bounds)) > 1.0


def test_mediapipe_tessellation_covers_face_landmark_indices():
    import mediapipe as mp

    triangles = _face_mesh_triangles(mp)

    assert triangles.ndim == 2
    assert triangles.shape[1] == 3
    assert len(triangles) >= 800
    assert triangles.min() >= 0
    assert triangles.max() < 478


def test_face_texture_is_unified_upright_and_embeds_full_head_texture(tmp_path):
    photo_path = tmp_path / "face.png"
    Image.new("RGB", (256, 256), color=(150, 100, 90)).save(photo_path)
    observation = _face_observation(photo_path)
    shell_mesh = ParametricHeadEarProxy().generate_mesh(
        {"face_landmarks_xyz": observation.points_xyz}
    )
    texture_path = tmp_path / "face_texture.png"

    scene = apply_face_texture(
        shell_mesh,
        observation,
        skin_rgb=[168, 120, 100],
        texture_path=texture_path,
    )
    head = scene.geometry["head_skin"]

    assert set(scene.geometry) == {"head_skin", "eyeballs"}
    assert head.visual.material.baseColorTexture is not None
    assert len(head.visual.uv) == len(head.vertices)
    assert np.all((head.visual.uv > 0.0) & (head.visual.uv < 1.0))
    assert texture_path.is_file()
    texture = np.asarray(Image.open(texture_path))
    assert texture.shape == (1024, 1024, 3)
    assert np.allclose(texture[0, 0], [168, 120, 100])
    front_indices = np.flatnonzero(
        (shell_mesh.vertices[:, 2] > -15.0) & (np.abs(shell_mesh.vertices[:, 0]) < 80.0)
    )
    top_index = int(front_indices[np.argmax(shell_mesh.vertices[front_indices, 1])])
    bottom_index = int(front_indices[np.argmin(shell_mesh.vertices[front_indices, 1])])
    image_uvs = _vertex_image_uvs(shell_mesh.vertices, observation)
    forehead_pixel_y = image_uvs[top_index, 1] * 1024
    chin_pixel_y = image_uvs[bottom_index, 1] * 1024
    assert forehead_pixel_y < 1024 * 0.45
    assert chin_pixel_y > 1024 * 0.55
    skin_only = (shell_mesh.vertices[:, 2] < -35.0) | (np.abs(shell_mesh.vertices[:, 0]) > 90.0)
    assert np.allclose(image_uvs[skin_only], [0.002, 0.002])

    glb_path = tmp_path / "textured_head.glb"
    scene.export(glb_path)
    clamp_glb_texture_wrapping(glb_path)
    data = glb_path.read_bytes()
    json_length, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == 0x4E4F534A
    gltf = json.loads(data[20 : 20 + json_length].decode("utf-8").rstrip(" \0"))
    assert all(
        sampler["wrapS"] == 33071 and sampler["wrapT"] == 33071
        for sampler in gltf["samplers"]
    )
    loaded = trimesh.load(glb_path, force="scene")
    assert set(loaded.geometry) == {"head_skin", "eyeballs"}
    loaded_head = loaded.geometry["head_skin"]
    assert loaded_head.visual.material.baseColorTexture is not None


def test_neural_fallback_uses_detected_face_landmarks(tmp_path, monkeypatch):
    from pipeline.reconstruct import neural_fallback

    views_dir = tmp_path / "selected_views"
    views_dir.mkdir()
    image_path = views_dir / "view.png"
    Image.new("RGB", (96, 96), color=(120, 110, 100)).save(image_path)
    monkeypatch.setattr(
        neural_fallback,
        "detect_face_observation",
        lambda _paths: _face_observation(image_path),
    )

    result = NeuralFallbackBackend().reconstruct(tmp_path)

    assert result.backend_name == "mediapipe_face_mesh"
    assert result.point_count > 5000
    assert Path(result.mesh_glb_path).is_file()
    loaded = trimesh.load(result.mesh_glb_path, force="scene")
    assert {"head_skin", "eyeballs", "irises", "pupils", "hair_mesh"} <= set(loaded.geometry)
    assert "mediapipe_face" not in loaded.geometry
    assert loaded.geometry["head_skin"].visual.material.baseColorTexture is not None
    with Image.open(tmp_path / "face_texture.png") as face_texture:
        assert face_texture.size == (1024, 1024)
        assert np.asarray(face_texture).std() > 0
    hair_material = loaded.geometry["hair_mesh"].visual.material
    assert hair_material.roughnessFactor == 0.65
    assert hair_material.metallicFactor == 0.0
    assert not np.array_equal(
        loaded.geometry["eyeballs"].visual.material.baseColorFactor[:3],
        [166, 171, 179],
    )
    appearance = json.loads((tmp_path / "appearance.json").read_text(encoding="utf-8"))
    assert appearance["reference_image_name"] == image_path.name
    assert len(appearance["photo_projection"]) == 4
    assert 0.0 < appearance["face_width_norm"] <= 1.0
    assert appearance["visible_ear"] in {"left", "right", "both"}
    assert set(appearance["photo_anchors_2d"]) == {"left", "right"}
    assert appearance["photo_anchors_2d"]["left"]["lobe"][1] > appearance["photo_anchors_2d"]["left"]["helix"][1]
    solved_anchors = solve_ear_anchors(tmp_path)
    assert solved_anchors["photo_anchors_2d"] == appearance["photo_anchors_2d"]
    assert {"nose_pin_left", "nose_pin_right", "nose_septum"} <= set(solved_anchors["nose"])
    assert len(solved_anchors["neck"]["neck_chain_curve"]) == 24
    manual_position = [-75.0, -40.0, 0.0]
    manually_solved = solve_ear_anchors(
        tmp_path,
        manual_overrides={"left": {"lobe_tip": {"position_xyz": manual_position}}},
    )
    projection = np.asarray(appearance["photo_projection"])
    expected_uv = np.array([manual_position + [1.0]]) @ projection
    assert np.allclose(
        manually_solved["photo_anchors_2d"]["left"]["lobe"],
        np.clip(expected_uv[0], 0.01, 0.99),
    )
    exported = Path(result.mesh_glb_path).read_bytes()
    json_length, _ = struct.unpack_from("<II", exported, 12)
    gltf = json.loads(exported[20 : 20 + json_length].decode("utf-8").rstrip(" \0"))
    assert gltf.get("images")


def test_neural_fallback_rejects_uploads_without_a_face(tmp_path, monkeypatch):
    from pipeline.reconstruct import neural_fallback

    views_dir = tmp_path / "selected_views"
    views_dir.mkdir()
    Image.new("RGB", (96, 96), color=(120, 110, 100)).save(views_dir / "view.png")
    monkeypatch.setattr(neural_fallback, "detect_face_observation", lambda _paths: None)

    with pytest.raises(ValueError, match="No face was detected"):
        NeuralFallbackBackend().reconstruct(tmp_path)


def test_synthetic_proxy_reconstruction_and_anchor_accuracy(tmp_path, monkeypatch):
    synth_dir = tmp_path / "synth"
    generate_synthetic_dataset(synth_dir, num_views=12)

    run_dir = tmp_path / "run"
    ingest_media(synth_dir, run_dir, max_frames=12, max_dim=1024)

    backend = NeuralFallbackBackend()
    rec = backend.reconstruct(run_dir, max_image_size=1024)
    assert rec.point_count > 100
    loaded = trimesh.load(rec.mesh_glb_path)
    if isinstance(loaded, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            tuple(geometry for geometry in loaded.geometry.values())
        )
    else:
        mesh = loaded
    assert len(mesh.vertices) > 100

    from pipeline.landmarks import ear_annotation

    monkeypatch.setattr(
        ear_annotation,
        "get_active_template",
        ParametricHeadEarProxy,
    )
    solved = solve_ear_anchors(run_dir)
    gt = json.loads((synth_dir / "ground_truth_anchors.json").read_text(encoding="utf-8"))

    for side in ("left", "right"):
        lobe = solved["ears"][side]["targets"]["lobe"]
        gt_lobe = gt[side]["lobe_tip"]
        err_mm = float(np.linalg.norm(np.array(lobe["position_xyz"]) - np.array(gt_lobe["position_xyz"])))
        assert err_mm < 3.0

        # Check orthonormal attachment vectors
        n = np.array(lobe["normal_xyz"])
        u = np.array(lobe["up_xyz"])
        assert abs(np.linalg.norm(n) - 1.0) < 1e-4
        assert abs(np.linalg.norm(u) - 1.0) < 1e-4
        assert abs(np.dot(n, u)) < 1e-4
