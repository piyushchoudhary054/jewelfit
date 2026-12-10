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
    SKIN_SAMPLE_INDICES,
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


def _inside_polygon(points, polygon):
    inside = np.zeros(len(points), dtype=bool)
    previous = polygon[-1]
    for current in polygon:
        crosses_y = (current[1] > points[:, 1]) != (previous[1] > points[:, 1])
        crossing_x = (
            (previous[0] - current[0])
            * (points[:, 1] - current[1])
            / (previous[1] - current[1] + np.finfo(float).eps)
            + current[0]
        )
        inside ^= crosses_y & (points[:, 0] < crossing_x)
        previous = current
    return inside


def _face_observation(image_path: Path):
    import mediapipe as mp

    normalized = np.zeros((478, 3), dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * np.pi, 478, endpoint=False)
    normalized[:, 0] = 0.5 + 0.2 * np.cos(angles)
    normalized[:, 1] = 0.48 + 0.3 * np.sin(angles)
    for ordinal, index in enumerate(FACE_OVAL_INDICES):
        angle = 2.0 * np.pi * ordinal / len(FACE_OVAL_INDICES)
        normalized[index, :2] = [0.5 + 0.22 * np.cos(angle), 0.48 + 0.34 * np.sin(angle)]
    normalized[123, :2] = [0.41, 0.52]
    normalized[352, :2] = [0.59, 0.52]
    normalized[205, :2] = [0.42, 0.56]
    normalized[425, :2] = [0.58, 0.56]

    image_width, image_height = Image.open(image_path).size
    eye_center_px = (image_width * 0.5, image_height * 0.42)
    eye_distance_px = image_width * 0.16
    scale = 63.0 / eye_distance_px
    return FaceLandmarkObservation(
        image_path=image_path,
        points_xyz=_face_landmarks(),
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
    assert len(fitted_mesh.vertices) < len(base_mesh.vertices)
    assert np.max(np.abs(fitted_mesh.bounds - base_mesh.bounds)) > 1.0


def test_mediapipe_tessellation_covers_face_landmark_indices():
    import mediapipe as mp

    triangles = _face_mesh_triangles(mp)

    assert triangles.ndim == 2
    assert triangles.shape[1] == 3
    assert len(triangles) >= 800
    assert triangles.min() >= 0
    assert triangles.max() < 478


def test_face_texture_projects_photo_and_closes_feature_openings(tmp_path):
    photo_path = tmp_path / "face.png"
    Image.new("RGB", (256, 256), color=(150, 100, 90)).save(photo_path)
    observation = _face_observation(photo_path)
    photo_pixels = np.asarray(Image.open(photo_path)).copy()
    sample_colors = (
        (200, 100, 80),
        (180, 100, 80),
        (160, 100, 80),
        (140, 100, 80),
        (120, 100, 80),
    )
    for index, color in zip(SKIN_SAMPLE_INDICES, sample_colors):
        x = int(observation.normalized_xyz[index, 0] * photo_pixels.shape[1])
        y = int(observation.normalized_xyz[index, 1] * photo_pixels.shape[0])
        photo_pixels[y - 2 : y + 3, x - 2 : x + 3] = color
    Image.fromarray(photo_pixels).save(photo_path)
    shell_mesh = ParametricHeadEarProxy().generate_mesh(
        {"face_landmarks_xyz": observation.points_xyz}
    )

    scene = apply_face_texture(shell_mesh, observation)
    shell = scene.geometry["skin_head_ears"]
    face = scene.geometry["mediapipe_face"]

    assert np.allclose(face.visual.uv, observation.normalized_xyz[:, :2])
    assert np.all((face.visual.uv >= 0.0) & (face.visual.uv <= 1.0))
    assert np.allclose(
        face.vertices - observation.points_xyz,
        np.tile([0.0, 0.0, 3.0], (len(face.vertices), 1)),
    )
    assert "face_shell_blend" not in scene.geometry
    assert sum(name.startswith("eye_cap") for name in scene.geometry) == 2
    assert any(name.startswith("mouth_cap") for name in scene.geometry)
    assert np.allclose(shell.visual.material.baseColorFactor[:3], [166, 92, 74])
    for geometry in scene.geometry.values():
        geometry_uvs = getattr(geometry.visual, "uv", None)
        if geometry_uvs is not None:
            assert np.all((geometry_uvs >= 0.0) & (geometry_uvs <= 1.0))

    shell_triangles = shell.vertices[shell.faces]
    face_oval = observation.points_xyz[np.asarray(FACE_OVAL_INDICES), :2]
    trim_contour = face_oval
    shell_centers = shell_triangles[:, :, :2].mean(axis=1)
    in_front_face = (
        (shell_triangles[:, :, 2].max(axis=1) > 10.0)
        & _inside_polygon(shell_centers, trim_contour)
    )
    assert not np.any(in_front_face)
    assert np.any(shell_triangles[:, :, 2].max(axis=1) > 10.0)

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
    loaded_face = loaded.geometry["mediapipe_face"]
    loaded_shell = loaded.geometry["skin_head_ears"]
    assert loaded_face.visual.material.baseColorTexture is not None
    assert np.allclose(loaded_face.visual.uv, observation.normalized_xyz[:, :2])
    assert np.allclose(loaded_shell.visual.material.baseColorFactor[:3], [166, 92, 74])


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
    assert "mediapipe_face" in loaded.geometry
    assert loaded.geometry["mediapipe_face"].visual.material.baseColorTexture is not None
    exported = Path(result.mesh_glb_path).read_bytes()
    json_length, _ = struct.unpack_from("<II", exported, 12)
    gltf = json.loads(exported[20 : 20 + json_length].decode("utf-8").rstrip(" \0"))
    assert all(
        sampler["wrapS"] == 33071 and sampler["wrapT"] == 33071
        for sampler in gltf["samplers"]
    )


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

    from pipeline.landmarks import ear_anchors

    monkeypatch.setattr(
        ear_anchors,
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
