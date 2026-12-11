"""Lightweight perspective software renderer for verifying JewelFit GLB scenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import trimesh


def _sample_base_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    visual = mesh.visual
    v_count = len(mesh.vertices)
    mat = getattr(visual, "material", None)
    tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
    uv = getattr(visual, "uv", None)
    if tex is not None and uv is not None and len(uv) == v_count:
        tex_arr = np.asarray(tex.convert("RGB"), dtype=np.float32)
        h, w = tex_arr.shape[:2]
        u = np.clip(uv[:, 0], 0.0, 1.0) * (w - 1)
        v = (1.0 - np.clip(uv[:, 1], 0.0, 1.0)) * (h - 1)
        u0 = np.floor(u).astype(np.int32)
        v0 = np.floor(v).astype(np.int32)
        return tex_arr[v0, u0]
    factor = getattr(mat, "baseColorFactor", None) if mat is not None else None
    if factor is not None:
        rgb = np.asarray(factor[:3], dtype=np.float32)
        return np.tile(rgb, (v_count, 1))
    vc = getattr(visual, "vertex_colors", None)
    if vc is not None and len(vc) == v_count:
        return np.asarray(vc[:, :3], dtype=np.float32)
    return np.full((v_count, 3), 180.0, dtype=np.float32)


def render_view(
    scene: trimesh.Scene,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    target: tuple[float, float, float] = (0.0, 0.0, -35.0),
    distance: float = 420.0,
    focal: float = 820.0,
    size: int = 512,
    jewelry_mesh: trimesh.Trimesh | None = None,
) -> Image.Image:
    ry = np.deg2rad(yaw_deg)
    rx = np.deg2rad(pitch_deg)
    rot_y = np.asarray(
        [[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]],
        dtype=np.float64,
    )
    rot_x = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, np.cos(rx), -np.sin(rx)], [0.0, np.sin(rx), np.cos(rx)]],
        dtype=np.float64,
    )
    rot = rot_x @ rot_y

    zbuf = np.full((size, size), np.inf, dtype=np.float32)
    cbuf = np.full((size, size, 3), 30.0, dtype=np.float32)
    cx = cy = size * 0.5
    light_dir = np.asarray([0.28, 0.45, 0.85], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    geoms = list(scene.geometry.items())
    if jewelry_mesh is not None:
        geoms.append(("jewelry", jewelry_mesh))

    tgt = np.asarray(target, dtype=np.float64)
    for name, geom in geoms:
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        verts_rot = (np.asarray(geom.vertices, dtype=np.float64) - tgt) @ rot.T
        # Camera at (0, 0, distance) looking down -Z: depth forward is distance - z_rot
        verts = verts_rot.copy()
        verts[:, 1] *= -1.0  # image +y down
        verts[:, 2] = distance - verts_rot[:, 2]
        normals = np.asarray(geom.vertex_normals, dtype=np.float64) @ rot.T

        mat = getattr(geom.visual, "material", None)
        rough = float(getattr(mat, "roughnessFactor", 0.7) or 0.7) if mat is not None else 0.7
        tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
        uv = getattr(geom.visual, "uv", None)
        base_v = _sample_base_colors(geom)
        tex_arr = np.asarray(tex.convert("RGB"), dtype=np.float32) if tex is not None else None

        faces = np.asarray(geom.faces, dtype=np.int64)
        z = verts[:, 2]
        valid = z > 10.0
        u = focal * (verts[:, 0] / np.maximum(z, 10.0)) + cx
        v = focal * (verts[:, 1] / np.maximum(z, 10.0)) + cy

        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
        # True 3D camera-space front-face test (+Z points toward camera in verts_rot)
        v10 = verts_rot[f1] - verts_rot[f0]
        v20 = verts_rot[f2] - verts_rot[f0]
        face_nz = v10[:, 0] * v20[:, 1] - v10[:, 1] * v20[:, 0]
        in_view = (
            valid[f0] & valid[f1] & valid[f2]
            & (face_nz > 0.0)
            & (np.maximum.reduce([u[f0], u[f1], u[f2]]) >= 0)
            & (np.minimum.reduce([u[f0], u[f1], u[f2]]) < size)
            & (np.maximum.reduce([v[f0], v[f1], v[f2]]) >= 0)
            & (np.minimum.reduce([v[f0], v[f1], v[f2]]) < size)
        )
        for fi in np.flatnonzero(in_view):
            i0, i1, i2 = int(f0[fi]), int(f1[fi]), int(f2[fi])
            x0, y0, x1, y1, x2, y2 = float(u[i0]), float(v[i0]), float(u[i1]), float(v[i1]), float(u[i2]), float(v[i2])
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) <= 1e-4:
                continue
            minx, maxx = max(0, int(np.floor(min(x0, x1, x2)))), min(size - 1, int(np.ceil(max(x0, x1, x2))))
            miny, maxy = max(0, int(np.floor(min(y0, y1, y2)))), min(size - 1, int(np.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue
            gx = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
            gy = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
            w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
            w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
            w2 = 1.0 - w0 - w1
            m = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not np.any(m):
                continue
            depth = w0 * float(z[i0]) + w1 * float(z[i1]) + w2 * float(z[i2])
            pz = zbuf[miny : maxy + 1, minx : maxx + 1]
            upd = m & (depth < pz)
            if not np.any(upd):
                continue

            if tex_arr is not None and uv is not None:
                th, tw = tex_arr.shape[:2]
                uu = np.clip(w0[upd] * uv[i0, 0] + w1[upd] * uv[i1, 0] + w2[upd] * uv[i2, 0], 0.0, 1.0) * (tw - 1)
                vv = (1.0 - np.clip(w0[upd] * uv[i0, 1] + w1[upd] * uv[i1, 1] + w2[upd] * uv[i2, 1], 0.0, 1.0)) * (th - 1)
                alb = tex_arr[np.rint(vv).astype(np.int32), np.rint(uu).astype(np.int32)]
            else:
                alb = w0[upd, None] * base_v[i0] + w1[upd, None] * base_v[i1] + w2[upd, None] * base_v[i2]

            n = (
                w0[upd, None] * normals[i0]
                + w1[upd, None] * normals[i1]
                + w2[upd, None] * normals[i2]
            )
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
            diff = np.clip(np.sum(n * np.asarray([0.28, 0.35, 0.85]), axis=1), 0.0, 1.0)
            ambient = 0.28 if name in {"hair_mesh", "eyeballs", "irises", "pupils"} else 0.38
            spec_str = max(0.0, 1.0 - rough) * (0.08 if name == "hair_mesh" else 0.12)
            shaded = alb * (ambient + (1.0 - ambient) * 0.90 * diff[:, None]) + 255.0 * spec_str * (diff[:, None] ** 8)
            pz[upd] = depth[upd]
            cbuf[miny : maxy + 1, minx : maxx + 1][upd] = np.clip(shaded, 0.0, 255.0)

    return Image.fromarray(np.rint(cbuf).clip(0, 255).astype(np.uint8), mode="RGB")


def _transform_jewelry_mesh(
    glb_path: Path,
    anchor: dict,
    default_scale_mm: float,
    outward_mm: float = 0.45,
) -> trimesh.Trimesh:
    j_scene = trimesh.load(glb_path, force="scene")
    combined = j_scene.to_geometry() if hasattr(j_scene, "to_geometry") else trimesh.util.concatenate(list(j_scene.geometry.values()))
    bounds = combined.bounds
    size = bounds[1] - bounds[0]
    measured = max(float(size.max()), 1e-6)
    scale = float(default_scale_mm) / measured
    combined.apply_scale(scale)

    normal = np.asarray(anchor["normal_xyz"], dtype=np.float64)
    normal /= max(float(np.linalg.norm(normal)), 1e-8)
    raw_up = np.asarray(anchor["up_xyz"], dtype=np.float64)
    raw_up /= max(float(np.linalg.norm(raw_up)), 1e-8)
    gravity_up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    up = raw_up * 0.28 + gravity_up * 0.72
    up /= max(float(np.linalg.norm(up)), 1e-8)
    right = np.cross(up, normal)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    ortho_up = np.cross(normal, right)
    ortho_up /= max(float(np.linalg.norm(ortho_up)), 1e-8)
    rot_mat = np.column_stack((right, ortho_up, normal))
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = rot_mat
    pos = np.asarray(anchor["position_xyz"], dtype=np.float64) + normal * outward_mm
    t_mat[:3, 3] = pos
    combined.apply_transform(t_mat)
    combined.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            name="gold_jewelry",
            baseColorFactor=[245, 201, 107, 255],
            metallicFactor=0.92,
            roughnessFactor=0.2,
        )
    )
    return combined


def _transform_necklace_mesh(glb_path: Path, neck_curve: list[dict]) -> trimesh.Trimesh:
    j_scene = trimesh.load(glb_path, force="scene")
    combined = j_scene.to_geometry() if hasattr(j_scene, "to_geometry") else trimesh.util.concatenate(list(j_scene.geometry.values()))
    bounds = combined.bounds
    size = bounds[1] - bounds[0]
    pts = np.asarray([f["position_xyz"] for f in neck_curve], dtype=np.float64)
    curve_w = float(pts[:, 0].max() - pts[:, 0].min())
    curve_d = float(pts[:, 2].max() - pts[:, 2].min())
    center_x = float(0.5 * (pts[:, 0].max() + pts[:, 0].min()))
    center_y = float(pts[:, 1].mean())
    center_z = float(0.5 * (pts[:, 2].max() + pts[:, 2].min()))
    max_local_y = float(bounds[1, 1])
    local_ring_depth = min(float(size[1]), 53.22)
    ring_center_local_y = max_local_y - local_ring_depth * 0.5
    sx = (curve_w * 1.08) / max(float(size[0]), 1e-6)
    sy = (curve_d * 1.08) / max(local_ring_depth, 1e-6)
    combined.apply_scale([sx, sy, sx])
    rx = np.deg2rad(-78.0)
    rot = np.asarray([[1.0, 0.0, 0.0], [0.0, np.cos(rx), -np.sin(rx)], [0.0, np.sin(rx), np.cos(rx)]], dtype=np.float64)
    rot_off_y = ring_center_local_y * sy * float(np.cos(rx))
    rot_off_z = ring_center_local_y * sy * float(np.sin(rx))
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = rot
    t_mat[:3, 3] = [center_x, center_y + 2.0 - rot_off_y, center_z + 3.0 - rot_off_z]
    combined.apply_transform(t_mat)
    combined.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            name="gold_necklace",
            baseColorFactor=[245, 201, 107, 255],
            metallicFactor=0.92,
            roughnessFactor=0.2,
        )
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--glb", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=False, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load(args.glb, force="scene")
    presets = {
        "front.png": (0.0, 0.0, (0.0, -25.0, -30.0), 470.0),
        "left_profile.png": (90.0, 0.0, (0.0, -20.0, -45.0), 470.0),
        "right_profile.png": (-90.0, 0.0, (0.0, -20.0, -45.0), 470.0),
        "top.png": (0.0, 75.0, (0.0, 25.0, -55.0), 450.0),
        "three_quarter.png": (36.0, 6.0, (0.0, -10.0, -30.0), 360.0),
        "left_ear.png": (82.0, -2.0, (72.0, -32.0, -62.0), 330.0),
        "right_ear.png": (-82.0, -2.0, (-72.0, -32.0, -62.0), 330.0),
        "neck_chest.png": (0.0, 4.0, (0.0, -110.0, -35.0), 360.0),
    }
    for fname, (yaw, pitch, tgt, dist) in presets.items():
        render_view(scene, yaw_deg=yaw, pitch_deg=pitch, target=tgt, distance=dist).save(args.out / fname)
    if args.anchors is not None and args.anchors.is_file():
        anchors = json.loads(args.anchors.read_text(encoding="utf-8"))
        assets_dir = Path("storage/assets")
        jewels: list[trimesh.Trimesh] = []
        jhumka = assets_dir / "royal_jhumka.glb"
        if jhumka.is_file():
            jewels.append(_transform_jewelry_mesh(jhumka, anchors["ears"]["left"]["targets"]["lobe"], 24.0, 0.45))
            jewels.append(_transform_jewelry_mesh(jhumka, anchors["ears"]["right"]["targets"]["lobe"], 24.0, 0.45))
        nose_pin = assets_dir / "diamond_nose_pin.glb"
        if nose_pin.is_file() and "nose_pin_left" in anchors.get("nose", {}):
            jewels.append(_transform_jewelry_mesh(nose_pin, anchors["nose"]["nose_pin_left"], 4.0, 0.55))
        necklace = assets_dir / "pendant_necklace.glb"
        if necklace.is_file() and anchors.get("neck", {}).get("neck_chain_curve"):
            jewels.append(_transform_necklace_mesh(necklace, anchors["neck"]["neck_chain_curve"]))
        if jewels:
            render_view(
                scene,
                yaw_deg=18.0,
                pitch_deg=4.0,
                target=(0.0, -45.0, -30.0),
                distance=450.0,
                jewelry_mesh=trimesh.util.concatenate(jewels),
            ).save(args.out / "jewellery.png")


if __name__ == "__main__":
    main()
