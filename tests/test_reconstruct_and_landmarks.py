from __future__ import annotations

import json
import numpy as np
import trimesh
from pathlib import Path
from PIL import Image
import pytest

from pipeline.ingest import ingest_media
from pipeline.landmarks.ear_anchors import solve_ear_anchors
from pipeline.reconstruct.neural_fallback import NeuralFallbackBackend
from scripts.generate_synthetic_data import generate_synthetic_dataset
from pipeline.templates.parametric_proxy import ParametricHeadEarProxy


def _face_landmarks():
    angles = np.linspace(0.0, 2.0 * np.pi, 478, endpoint=False)
    points = np.column_stack(
        (55.0 * np.cos(angles), 23.0 + 72.0 * np.sin(angles), 8.0 * np.cos(angles))
    )
    points[33] = [-31.5, 23.0, 0.0]
    points[263] = [31.5, 23.0, 0.0]
    points[1] = [0.0, 2.0, 18.0]
    return points


def test_detailed_proxy_deforms_to_478_face_landmarks():
    proxy = ParametricHeadEarProxy()
    base_mesh = proxy.generate_mesh()
    fitted_mesh = proxy.generate_mesh({"face_landmarks_xyz": _face_landmarks()})

    assert proxy.template_name == "detailed_parametric_head_ear_v2"
    assert len(base_mesh.vertices) > 5000
    assert np.max(np.abs(fitted_mesh.vertices - base_mesh.vertices)) > 1.0


def test_neural_fallback_uses_detected_face_landmarks(tmp_path, monkeypatch):
    from pipeline.reconstruct import neural_fallback

    views_dir = tmp_path / "selected_views"
    views_dir.mkdir()
    Image.new("RGB", (96, 96), color=(120, 110, 100)).save(views_dir / "view.png")
    monkeypatch.setattr(
        neural_fallback,
        "detect_face_landmarks_3d",
        lambda _paths: _face_landmarks(),
    )

    result = NeuralFallbackBackend().reconstruct(tmp_path)

    assert result.backend_name == "mediapipe_face_mesh"
    assert result.point_count > 5000
    assert Path(result.mesh_glb_path).is_file()


def test_neural_fallback_rejects_uploads_without_a_face(tmp_path, monkeypatch):
    from pipeline.reconstruct import neural_fallback

    views_dir = tmp_path / "selected_views"
    views_dir.mkdir()
    Image.new("RGB", (96, 96), color=(120, 110, 100)).save(views_dir / "view.png")
    monkeypatch.setattr(neural_fallback, "detect_face_landmarks_3d", lambda _paths: None)

    with pytest.raises(ValueError, match="No face was detected"):
        NeuralFallbackBackend().reconstruct(tmp_path)


def test_reconstruction_and_anchor_accuracy(tmp_path):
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
