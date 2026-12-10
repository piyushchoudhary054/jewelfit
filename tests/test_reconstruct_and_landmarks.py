from __future__ import annotations

import json
import numpy as np
import trimesh

from pipeline.ingest import ingest_media
from pipeline.landmarks.ear_anchors import solve_ear_anchors
from pipeline.reconstruct.neural_fallback import NeuralFallbackBackend
from scripts.generate_synthetic_data import generate_synthetic_dataset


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
