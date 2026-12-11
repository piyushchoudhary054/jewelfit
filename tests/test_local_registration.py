from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from pipeline.reconstruct.local_registration import (
    MAX_PINNA_OFFSET_MM,
    _render_local_reference,
    canonical_local_camera,
    register_local_closeup_view,
    run_local_closeup_registration,
)
from pipeline.templates.gnm_adapter import DEFAULT_MODEL_PATH, GnmTemplateAdapter


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_local_registration_succeeds_on_textured_ear_closeup_and_refines_pinna(tmp_path) -> None:
    adapter = GnmTemplateAdapter()
    head = adapter.generate_mesh()
    topo_faces_before = np.asarray(head.faces).copy()
    topo_vert_count_before = len(head.vertices)

    # Create a deterministic high-frequency texture so SIFT/ORB finds crisp 2D-3D ear landmarks
    rng = np.random.default_rng(42)
    tex_arr = rng.integers(75, 205, size=(512, 512, 3), dtype=np.uint8)
    tex_img = Image.fromarray(tex_arr, mode="RGB")

    cam_true = canonical_local_camera("left_ear_closeup", head, 384, 384, template=adapter)
    ear_crop_rgb, _, _ = _render_local_reference(head, tex_img, cam_true, 384, 384)
    ear_path = tmp_path / "left_ear_closeup.png"
    Image.fromarray(ear_crop_rgb, mode="RGB").save(ear_path, format="PNG")

    diags, registered = run_local_closeup_registration(
        [ear_path],
        {"left_ear_closeup.png": "left_ear_closeup"},
        head,
        template=adapter,
        ref_texture=tex_img,
    )

    left_diag = diags["left_ear_closeup"]
    assert left_diag["attempted"] is True
    assert left_diag["success"] is True
    assert left_diag["detector"] in {"SIFT", "ORB"}
    assert left_diag["match_count"] >= 10
    assert left_diag["inlier_count"] >= 8
    assert left_diag["inlier_ratio"] >= 0.25
    assert left_diag["reprojection_rmse_px"] is not None
    assert left_diag["reprojection_rmse_px"] <= 10.0
    assert left_diag["estimated_camera_pose"] is not None
    assert len(registered) == 1

    # Pinna refinement strictly preserves mesh topology and bounds displacement
    assert len(head.vertices) == topo_vert_count_before
    assert np.array_equal(head.faces, topo_faces_before)
    pinna = left_diag.get("pinna_refinement", {})
    if pinna.get("applied"):
        assert pinna["max_displacement_mm"] <= MAX_PINNA_OFFSET_MM + 1e-6

    # Unsupplied views report honestly
    assert diags["right_ear_closeup"]["attempted"] is False
    assert diags["right_ear_closeup"]["refinement_status"] == "not_supplied"
    assert diags["neck_upper_chest"]["attempted"] is False


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="GNM model weights are optional")
def test_local_registration_rejects_blank_or_unmatched_closeup_without_fabricating(tmp_path) -> None:
    adapter = GnmTemplateAdapter()
    head = adapter.generate_mesh()
    verts_before = np.asarray(head.vertices, dtype=np.float64).copy()

    blank_path = tmp_path / "right_ear_closeup.png"
    Image.new("RGB", (320, 320), color=(90, 90, 90)).save(blank_path, format="PNG")

    res = register_local_closeup_view(
        "right_ear_closeup",
        blank_path,
        head,
        template=adapter,
    )
    assert res["attempted"] is True
    assert res["success"] is False
    assert res["camera_info"] is None
    assert res["inlier_count"] == 0
    assert res["refinement_status"].startswith("failed_")
    assert np.allclose(head.vertices, verts_before)
