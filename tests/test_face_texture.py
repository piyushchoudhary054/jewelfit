from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from pipeline.landmarks.face_mesh import FaceLandmarkObservation
from pipeline.reconstruct.face_texture import _classify_texel_clothing, apply_face_texture


def test_classify_texel_clothing_rejects_jacket_and_keeps_neck_skin() -> None:
    profile = {
        "med_L": 145.0,
        "med_a": 142.0,
        "sigma_a": 10.0,
        "med_b": 144.0,
        "sigma_b": 10.0,
        "med_cr": 148.0,
        "sigma_cr": 10.0,
        "med_cb": 110.0,
        "sigma_cb": 10.0,
        "is_uniform_synthetic": 0.0,
    }
    sampled_rgb = np.asarray(
        [
            [185, 138, 112],  # cheek skin (protected face zone)
            [162, 120, 96],   # clean neck skin (upper neck)
            [24, 31, 48],     # dark navy jacket collar on neck
            [238, 240, 244],  # crisp white shirt collar on neck
            [170, 125, 100],  # below neckline cutoff (-160 mm without closeup)
        ],
        dtype=np.float32,
    )
    tex_pts = np.asarray(
        [
            [0.0, 10.0, 30.0],
            [0.0, -118.0, -10.0],
            [15.0, -125.0, -15.0],
            [-15.0, -125.0, -15.0],
            [0.0, -162.0, -25.0],
        ],
        dtype=np.float32,
    )
    visible = np.ones(len(sampled_rgb), dtype=bool)
    keep_skin, rejected = _classify_texel_clothing(
        sampled_rgb,
        tex_pts,
        visible,
        profile,
        has_neck_closeup=False,
    )
    assert list(keep_skin) == [True, True, False, False, False]
    assert list(rejected) == [False, False, True, True, True]


def test_apply_face_texture_saves_debug_artifacts_and_sigma_30_feather(tmp_path) -> None:
    photo_path = tmp_path / "front.png"
    rng = np.random.default_rng(7)
    img = np.zeros((160, 160, 3), dtype=np.uint8)
    skin_patch = np.clip(
        np.asarray([182, 136, 110], dtype=np.int16) + rng.integers(-6, 7, size=(110, 160, 3)),
        0,
        255,
    ).astype(np.uint8)
    img[:110, :] = skin_patch
    img[110:, :] = [20, 28, 46]  # dark jacket at bottom of photo
    Image.fromarray(img, mode="RGB").save(photo_path, format="PNG")

    norm_landmarks = np.zeros((478, 3), dtype=np.float64)
    norm_landmarks[:, 0] = rng.uniform(0.3, 0.7, 478)
    norm_landmarks[:, 1] = rng.uniform(0.2, 0.58, 478)
    norm_landmarks[10, :2] = [0.5, 0.22]
    norm_landmarks[152, :2] = [0.5, 0.62]
    norm_landmarks[234, :2] = [0.32, 0.45]
    norm_landmarks[454, :2] = [0.68, 0.45]

    points = (norm_landmarks - 0.5) * 140.0
    obs = FaceLandmarkObservation(
        image_path=photo_path,
        view_name="front",
        yaw_deg=0.0,
        normalized_xyz=norm_landmarks,
        points_xyz=points,
        triangles=np.zeros((1, 3), dtype=np.int64),
        eye_center_px=np.asarray([80.0, 68.0], dtype=np.float64),
        pixels_per_mm_x=1.2,
        pixels_per_mm_y=1.2,
    )

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=75.0)
    verts = np.asarray(sphere.vertices, dtype=np.float64)
    # Shift vertices downward so some lie in neck/collar region (y < -100)
    verts[:, 1] -= 55.0
    uv = np.column_stack(
        [
            np.clip((verts[:, 0] / 160.0) + 0.5, 0.05, 0.95),
            np.clip((verts[:, 1] + 135.0) / 160.0, 0.05, 0.95),
        ]
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=sphere.faces, process=False)
    mesh.metadata["gnm_uvs"] = uv
    cam = {
        "R": np.eye(3).tolist(),
        "t": [0.0, 40.0, 320.0],
        "f": 240.0,
        "W": 160,
        "H": 160,
    }
    mesh.metadata["gnm_view_cameras"] = [cam]

    metrics: dict = {}
    tex_path = tmp_path / "face_texture.png"
    apply_face_texture(
        mesh,
        obs,
        skin_rgb=[182, 136, 110],
        include_eyeballs=False,
        texture_path=tex_path,
        observations=[obs],
        view_cameras=[cam],
        bake_metrics_out=metrics,
    )

    assert tex_path.is_file()
    assert metrics["feather_sigma_px"] == 30.0
    debug_paths = metrics.get("texture_debug_paths", {})
    assert set(debug_paths) == {
        "original_projected_texture",
        "skin_segmentation_mask",
        "clothing_rejection_mask",
        "corrected_texture",
        "final_neck_chest_texture",
    }
    for path_str in debug_paths.values():
        assert Path(path_str).is_file()
