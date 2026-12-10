"""Phase 2 Deterministic Synthetic Multi-View Head + Ear Generator.

Creates:
- ground_truth.glb: Parametric 3D head + left/right ear mesh in metric millimeters.
- ground_truth_anchors.json: Exact 3D coordinates & surface normals for 5 anatomical
  landmarks on both left and right ears (`lobe_tip`, `tragus`, `helix_apex`,
  `antihelix`, `concha_center`).
- cameras.json: 24 calibrated pinhole camera intrinsics & 4x4 world-to-camera extrinsics.
- views/frame_000.png .. frame_023.png: Clean multi-view renders with depth-shaded ear
  contours and fiducial shading so feature matching & visual inspection work offline.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import trimesh


def build_head_and_ears() -> tuple[trimesh.Trimesh, dict]:
    """Construct a metric-scaled (mm) head + sculpted left/right ear mesh."""
    # Ellipsoidal cranium (~150mm wide x 205mm tall x 190mm deep)
    head = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    head.vertices[:, 0] *= 75.0   # X: left (-75) to right (+75)
    head.vertices[:, 1] *= 102.0  # Y: chin (-102) to crown (+102)
    head.vertices[:, 2] *= 92.0   # Z: back (-92) to nose (+92)

    meshes = [head]
    anchors_gt: dict[str, dict] = {"left": {}, "right": {}}

    for side, sign in [("left", -1.0), ("right", 1.0)]:
        # Outer ear pinna shell positioned at X = +-76mm, Y = -5mm, Z = -8mm
        ear = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        ear.vertices[:, 0] *= 7.5
        ear.vertices[:, 1] *= 31.0  # ~62mm ear height
        ear.vertices[:, 2] *= 17.0  # ~34mm ear width

        # Slight outward flare (~18 deg)
        flare = trimesh.transformations.rotation_matrix(
            math.radians(sign * 18.0), [0, 1, 0]
        )
        ear.apply_transform(flare)
        ear.apply_translation([sign * 76.0, -5.0, -8.0])
        meshes.append(ear)

        # Tragus nodule
        tragus_mesh = trimesh.creation.icosphere(subdivisions=2, radius=4.2)
        tragus_pos = np.array([sign * 79.5, -8.0, 5.5])
        tragus_mesh.apply_translation(tragus_pos)
        meshes.append(tragus_mesh)

        # Anatomical landmark ground truth (in mm)
        lobe_pos = np.array([sign * 77.5, -33.0, -4.0])
        helix_pos = np.array([sign * 81.5, 22.0, -10.0])
        antihelix_pos = np.array([sign * 80.5, 4.0, -6.0])
        concha_pos = np.array([sign * 78.5, -6.0, -2.0])

        outward_normal = np.array([sign * 0.94, -0.08, 0.33])
        outward_normal /= np.linalg.norm(outward_normal)

        anchors_gt[side] = {
            "lobe_tip": {
                "position_xyz": np.round(lobe_pos, 3).tolist(),
                "normal_xyz": np.round(outward_normal, 4).tolist(),
                "up_xyz": [0.0, 1.0, 0.0],
            },
            "tragus": {
                "position_xyz": np.round(tragus_pos, 3).tolist(),
                "normal_xyz": np.round(outward_normal, 4).tolist(),
                "up_xyz": [0.0, 1.0, 0.0],
            },
            "helix_apex": {
                "position_xyz": np.round(helix_pos, 3).tolist(),
                "normal_xyz": np.round(outward_normal, 4).tolist(),
                "up_xyz": [0.0, 1.0, 0.0],
            },
            "antihelix": {
                "position_xyz": np.round(antihelix_pos, 3).tolist(),
                "normal_xyz": np.round(outward_normal, 4).tolist(),
                "up_xyz": [0.0, 1.0, 0.0],
            },
            "concha_center": {
                "position_xyz": np.round(concha_pos, 3).tolist(),
                "normal_xyz": np.round(outward_normal, 4).tolist(),
                "up_xyz": [0.0, 1.0, 0.0],
            },
        }

    combined = trimesh.util.concatenate(meshes)
    return combined, anchors_gt


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)

    w2c = np.eye(4, dtype=np.float64)
    w2c[0, :3] = right
    w2c[1, :3] = -true_up
    w2c[2, :3] = forward
    w2c[:3, 3] = -w2c[:3, :3] @ eye
    return w2c


def generate_synthetic_dataset(out_dir: Path, num_views: int = 24) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    views_dir = out_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)

    mesh, anchors_gt = build_head_and_ears()
    glb_path = out_dir / "ground_truth.glb"
    mesh.export(glb_path)

    anchors_path = out_dir / "ground_truth_anchors.json"
    anchors_path.write_text(json.dumps(anchors_gt, indent=2), encoding="utf-8")

    width, height = 640, 480
    fx = fy = 580.0
    cx, cy = width / 2.0, height / 2.0

    cameras = {
        "intrinsics": {"width": width, "height": height, "fx": fx, "fy": fy, "cx": cx, "cy": cy},
        "frames": [],
    }

    verts = np.asarray(mesh.vertices)
    target = np.array([0.0, -5.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    radius = 360.0

    for idx in range(num_views):
        # Sweep from -105 deg (left ear) across front (0 deg) to +105 deg (right ear)
        az_deg = -105.0 + (210.0 * idx / max(1, num_views - 1))
        az = math.radians(az_deg)
        el = math.radians(6.0 * math.sin(idx * 0.5))

        eye = np.array([
            radius * math.sin(az) * math.cos(el),
            radius * math.sin(el) - 5.0,
            radius * math.cos(az) * math.cos(el),
        ])
        w2c = look_at(eye, target, up)

        # Project vertices for deterministic shaded render
        hom = np.hstack([verts, np.ones((len(verts), 1))])
        cam_pts = (w2c @ hom.T).T[:, :3]
        z = np.maximum(cam_pts[:, 2], 1.0)
        u = (fx * cam_pts[:, 0] / z + cx).astype(int)
        v = (fy * cam_pts[:, 1] / z + cy).astype(int)

        img = Image.new("RGB", (width, height), (28, 32, 38))
        draw = ImageDraw.Draw(img)

        # Sort back-to-front for painter's rendering
        order = np.argsort(-z)
        z_min, z_max = float(z.min()), float(z.max())
        span = max(z_max - z_min, 1e-3)

        for vi in order[::2]:
            px, py = int(u[vi]), int(v[vi])
            if 2 <= px < width - 2 and 2 <= py < height - 2:
                shade = int(225 - 95 * ((z[vi] - z_min) / span))
                color = (shade, int(shade * 0.80), int(shade * 0.70))
                draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=color)

        # Draw crisp fiducial markers at visible ear anchors to aid feature extractors
        for side in ("left", "right"):
            for name, data in anchors_gt[side].items():
                pt = np.append(data["position_xyz"], 1.0)
                cpt = (w2c @ pt)[:3]
                if cpt[2] > 1.0:
                    pu = int(fx * cpt[0] / cpt[2] + cx)
                    pv = int(fy * cpt[1] / cpt[2] + cy)
                    if 4 <= pu < width - 4 and 4 <= pv < height - 4:
                        draw.rectangle([pu - 2, pv - 2, pu + 2, pv + 2], outline=(90, 210, 175))

        frame_rel = f"views/frame_{idx:03d}.png"
        img.save(out_dir / frame_rel)
        cameras["frames"].append({
            "frame_id": idx,
            "file_path": frame_rel,
            "azimuth_deg": round(az_deg, 2),
            "w2c": np.round(w2c, 6).tolist(),
        })

    cameras_path = out_dir / "cameras.json"
    cameras_path.write_text(json.dumps(cameras, indent=2), encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "mesh_glb": str(glb_path),
        "anchors_json": str(anchors_path),
        "cameras_json": str(cameras_path),
        "num_views": num_views,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic multi-view head/ear dataset")
    parser.add_argument("--out", type=Path, default=Path("storage/runs/synthetic_demo"))
    parser.add_argument("--views", type=int, default=24)
    args = parser.parse_args()
    res = generate_synthetic_dataset(args.out, num_views=args.views)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
