"""Zero-training MediaPipe anatomical try-on mask and angle-matched 3D jewelry reference renderer."""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
import trimesh

from pipeline.landmarks.face_mesh import FaceLandmarkObservation, detect_face_observation

METAL_PALETTES: dict[str, dict] = {
    "yellow_gold": {"rgb": np.asarray([245.0, 198.0, 96.0], dtype=np.float32), "spec": 0.65, "shininess": 28.0},
    "18k_yellow_gold": {"rgb": np.asarray([245.0, 198.0, 96.0], dtype=np.float32), "spec": 0.65, "shininess": 28.0},
    "22k_yellow_gold": {"rgb": np.asarray([252.0, 204.0, 82.0], dtype=np.float32), "spec": 0.68, "shininess": 32.0},
    "white_gold": {"rgb": np.asarray([228.0, 234.0, 242.0], dtype=np.float32), "spec": 0.78, "shininess": 36.0},
    "rose_gold": {"rgb": np.asarray([232.0, 164.0, 148.0], dtype=np.float32), "spec": 0.62, "shininess": 26.0},
    "18k_rose_gold": {"rgb": np.asarray([232.0, 164.0, 148.0], dtype=np.float32), "spec": 0.62, "shininess": 26.0},
}


def normalize_slot_name(slot: str) -> str:
    value = slot.strip().lower()
    if value in {"ear", "left_ear", "right_ear", "lobe", "helix"}:
        if value == "ear":
            return "left_ear"
        return value
    if value in {"nose", "nose_pin", "nose_pin_left", "nose_pin_right"}:
        if value == "nose":
            return "nose_pin"
        return value
    if value in {"nose_ring", "nose_septum"}:
        return value
    if value in {"neck_chain", "neck_chain_curve", "necklace", "pendant"}:
        return "neck_chain"
    raise ValueError(f"Unsupported try-on slot: {slot}")


def extract_photo_landmarks_and_pose(
    image_path: Path,
    landmarks_json_path: Path | None = None,
) -> tuple[FaceLandmarkObservation, dict[str, float]]:
    """Extract 478 MediaPipe landmarks and head pose without training."""
    if landmarks_json_path is not None and landmarks_json_path.is_file():
        doc = json.loads(landmarks_json_path.read_text(encoding="utf-8"))
        for view in doc.get("views", []):
            if view.get("image_name") == image_path.name or view.get("view_name") == "front":
                norm = np.asarray(view["normalized_xyz"], dtype=np.float64)
                pts = np.asarray(view["points_xyz"], dtype=np.float64)
                if norm.shape == (478, 3) and pts.shape == (478, 3):
                    with Image.open(image_path) as img:
                        w, h = img.size
                    obs = FaceLandmarkObservation(
                        image_path=image_path,
                        points_xyz=pts,
                        normalized_xyz=norm,
                        triangles=np.zeros((0, 3), dtype=np.int32),
                        eye_center_px=(float(w) * 0.5, float(h) * 0.45),
                        pixels_per_mm_x=max(float(w) / 140.0, 1.0),
                        pixels_per_mm_y=max(float(h) / 140.0, 1.0),
                        yaw_deg=float(view.get("yaw_deg", 0.0)),
                        pitch_deg=float(view.get("pitch_deg", 0.0)),
                        roll_deg=float(view.get("roll_deg", 0.0)),
                        view_name=view.get("view_name"),
                    )
                    pose = _pose_from_landmarks(norm, obs.yaw_deg, obs.pitch_deg, obs.roll_deg)
                    return obs, pose

    obs = detect_face_observation([image_path])
    if obs is None:
        raise ValueError(f"No face detected in photo: {image_path.name}")
    pose = _pose_from_landmarks(obs.normalized_xyz, obs.yaw_deg, obs.pitch_deg, obs.roll_deg)
    return obs, pose


def _pose_from_landmarks(
    landmarks: NDArray[np.float64],
    yaw_hint: float = 0.0,
    pitch_hint: float = 0.0,
    roll_hint: float = 0.0,
) -> dict[str, float]:
    left_eye = landmarks[33, :2]
    right_eye = landmarks[263, :2]
    roll = -float(np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])))
    if abs(yaw_hint) > 1e-3:
        yaw = float(yaw_hint)
    else:
        left_span = max(float(landmarks[1, 0] - landmarks[234, 0]), 1e-6)
        right_span = max(float(landmarks[454, 0] - landmarks[1, 0]), 1e-6)
        yaw = float(np.clip((left_span - right_span) / (left_span + right_span) * 70.0, -75.0, 75.0))
    if abs(pitch_hint) > 1e-3:
        pitch = float(pitch_hint)
    else:
        eye_y = float((landmarks[33, 1] + landmarks[263, 1]) * 0.5)
        mouth_y = float((landmarks[13, 1] + landmarks[14, 1]) * 0.5)
        nose_y = float(landmarks[1, 1])
        vertical_ratio = (nose_y - eye_y) / max(mouth_y - eye_y, 1e-6)
        pitch = float(np.clip((vertical_ratio - 0.5) * 80.0, -30.0, 30.0))
    return {
        "yaw_deg": round(yaw, 2),
        "pitch_deg": round(pitch, 2),
        "roll_deg": round(roll if abs(roll_hint) <= 1e-3 else float(roll_hint), 2),
    }


def _apply_slot_mask(
    mask: NDArray[np.uint8],
    slot: str,
    landmarks: NDArray[np.float64],
    head_pose: dict[str, float],
    width: int,
    height: int,
    size_scale: float,
    mask_center_uv: tuple[float, float] | None,
) -> tuple[float, float]:
    scale = float(np.clip(size_scale, 0.55, 1.85))
    face_w = max(abs(float(landmarks[234, 0] - landmarks[454, 0])) * width, 0.14 * width)
    face_h = max(abs(float(landmarks[10, 1] - landmarks[152, 1])) * height, 0.18 * height)

    if slot in {"left_ear", "right_ear", "lobe", "helix"}:
        # Match viewer side convention from appearance_analyzer: left = viewer left (234, 132, 177)
        use_right_side = slot == "right_ear"
        if slot in {"lobe", "helix"} and float(head_pose.get("yaw_deg", 0.0)) > 12.0:
            use_right_side = False
        elif slot in {"lobe", "helix"} and float(head_pose.get("yaw_deg", 0.0)) < -12.0:
            use_right_side = True
        indices = (454, 361, 401) if use_right_side else (234, 132, 177)
        outward_sign = 1.0 if use_right_side else -1.0
        origin = np.median(landmarks[list(indices), :2], axis=0)
        cx = float(origin[0]) * width + outward_sign * face_w * 0.11
        cy = float(origin[1]) * height + face_h * 0.14
        if mask_center_uv is not None:
            cx, cy = float(mask_center_uv[0]) * width, float(mask_center_uv[1]) * height
        rx = max(int(round(face_w * 0.16 * scale)), 12)
        ry = max(int(round(face_h * 0.28 * scale)), 18)
        cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (rx, ry), 0.0, 0.0, 360.0, 255, -1)
        return cx / width, cy / height

    if slot in {"nose_pin", "nose_pin_left", "nose_pin_right"}:
        idx = 327 if slot == "nose_pin_right" else 98
        cx = float(landmarks[idx, 0]) * width
        cy = float(landmarks[idx, 1]) * height
        if mask_center_uv is not None:
            cx, cy = float(mask_center_uv[0]) * width, float(mask_center_uv[1]) * height
        rad = max(int(round(face_w * 0.08 * scale)), 8)
        cv2.circle(mask, (int(round(cx)), int(round(cy))), rad, 255, -1)
        return cx / width, cy / height

    if slot in {"nose_ring", "nose_septum"}:
        cx = float(landmarks[2, 0]) * width
        cy = float(landmarks[2, 1]) * height + face_h * 0.03
        if mask_center_uv is not None:
            cx, cy = float(mask_center_uv[0]) * width, float(mask_center_uv[1]) * height
        rx = max(int(round(face_w * 0.11 * scale)), 10)
        ry = max(int(round(face_h * 0.11 * scale)), 10)
        cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (rx, ry), 0.0, 0.0, 360.0, 255, -1)
        return cx / width, cy / height

    # Curved collarbone / upper-chest necklace mask below chin
    chin_x = float(landmarks[152, 0]) * width
    chin_y = float(landmarks[152, 1]) * height
    default_cx = chin_x
    default_cy = chin_y + face_h * 0.34
    shift_x = (float(mask_center_uv[0]) * width - default_cx) if mask_center_uv is not None else 0.0
    shift_y = (float(mask_center_uv[1]) * height - default_cy) if mask_center_uv is not None else 0.0

    half_w = face_w * 0.64 * scale
    top_drop = face_h * 0.11
    bot_drop = face_h * 0.56 * scale
    angles = np.linspace(0.0, np.pi, 19)
    outer_pts = np.column_stack(
        (
            default_cx + shift_x - half_w * np.cos(angles),
            chin_y + shift_y + top_drop + bot_drop * np.sin(angles),
        )
    )
    inner_pts = np.column_stack(
        (
            default_cx + shift_x + half_w * 0.58 * np.cos(angles),
            chin_y + shift_y + top_drop * 0.7 + bot_drop * 0.36 * np.sin(angles[::-1]),
        )
    )
    poly = np.rint(np.vstack((outer_pts, inner_pts))).astype(np.int32)
    poly[:, 0] = np.clip(poly[:, 0], 0, width - 1)
    poly[:, 1] = np.clip(poly[:, 1], 0, height - 1)
    cv2.fillPoly(mask, [poly], 255)
    return (default_cx + shift_x) / width, (default_cy + shift_y) / height


def build_tryon_mask(
    image_size: tuple[int, int],
    landmarks: NDArray[np.float64],
    head_pose: dict[str, float],
    slot: str,
    size_scale: float = 1.0,
    mask_center_uv: tuple[float, float] | None = None,
) -> tuple[Image.Image, dict]:
    """Generate a soft-feathered target region mask localized strictly to the jewelry slot."""
    width, height = int(image_size[0]), int(image_size[1])
    canonical_slot = normalize_slot_name(slot)
    raw = np.zeros((height, width), dtype=np.uint8)
    cx_uv, cy_uv = _apply_slot_mask(
        raw,
        canonical_slot,
        landmarks,
        head_pose,
        width,
        height,
        size_scale,
        mask_center_uv,
    )
    feather_sigma = max(4.0, round(0.014 * max(width, height), 1))
    soft = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
    soft_u8 = np.rint(np.clip(soft, 0.0, 255.0)).astype(np.uint8)
    ys, xs = np.nonzero(soft_u8 > 12)
    bbox = (
        [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        if len(xs)
        else [0, 0, 0, 0]
    )
    coverage_ratio = float(np.count_nonzero(soft_u8 > 25) / max(width * height, 1))
    meta = {
        "slot": canonical_slot,
        "center_uv": [round(float(np.clip(cx_uv, 0.0, 1.0)), 4), round(float(np.clip(cy_uv, 0.0, 1.0)), 4)],
        "bbox_xyxy": bbox,
        "coverage_ratio": round(coverage_ratio, 4),
        "feather_sigma_px": feather_sigma,
    }
    return Image.fromarray(soft_u8, mode="L"), meta


def _rot_x(deg: float) -> NDArray[np.float64]:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> NDArray[np.float64]:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> NDArray[np.float64]:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def render_angle_matched_jewelry_ref(
    glb_path: Path,
    slot: str,
    metal_finish: str,
    head_pose: dict[str, float],
    size_scale: float = 1.0,
    output_size: int = 512,
) -> Image.Image:
    """Render an angle-matched transparent studio RGBA reference PNG from a 3D .glb asset."""
    canonical_slot = normalize_slot_name(slot)
    palette = METAL_PALETTES.get(metal_finish.lower(), METAL_PALETTES["yellow_gold"])
    scene = trimesh.load(glb_path, force="scene")
    if not scene.geometry:
        raise ValueError(f"No renderable geometry in GLB: {glb_path}")

    yaw = float(head_pose.get("yaw_deg", 0.0))
    pitch = float(head_pose.get("pitch_deg", 0.0))
    roll = float(head_pose.get("roll_deg", 0.0))

    # Base category presentation orientation before matching customer head pose
    if canonical_slot == "neck_chain":
        base_rot = _rot_x(-62.0)
    elif canonical_slot in {"left_ear", "right_ear", "lobe", "helix"}:
        # Show slight 3/4 filigree face when user faces front; follow natural head yaw/roll
        side_bias = -16.0 if canonical_slot == "left_ear" else 16.0
        base_rot = _rot_y(side_bias)
    elif canonical_slot in {"nose_pin", "nose_pin_left", "nose_pin_right", "nose_ring", "nose_septum"}:
        base_rot = _rot_y(-10.0) @ _rot_x(8.0)
    else:
        base_rot = np.eye(3, dtype=np.float64)

    pose_rot = _rot_z(roll * 0.5) @ _rot_x(pitch * 0.45) @ _rot_y(-yaw * 0.75) @ base_rot

    parts: list[tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float32], float, float]] = []
    all_pts: list[NDArray[np.float64]] = []
    for geom_name, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        verts = np.asarray(geom.vertices, dtype=np.float64) @ pose_rot.T
        norms = np.asarray(geom.vertex_normals, dtype=np.float64) @ pose_rot.T
        is_gem = geom_name.lower().startswith("gem_")
        is_pearl = geom_name.lower().startswith("pearl_")
        if is_gem:
            rgb = np.asarray([244.0, 248.0, 255.0], dtype=np.float32)
            spec, shininess = 0.92, 48.0
        elif is_pearl:
            rgb = np.asarray([255.0, 246.0, 232.0], dtype=np.float32)
            spec, shininess = 0.55, 22.0
        else:
            rgb = palette["rgb"]
            spec, shininess = float(palette["spec"]), float(palette["shininess"])
        parts.append((verts, np.asarray(geom.faces, dtype=np.int64), norms, rgb, spec, shininess))
        all_pts.append(verts)

    merged = np.vstack(all_pts)
    bmin, bmax = merged.min(axis=0), merged.max(axis=0)
    center = 0.5 * (bmin + bmax)
    span = max(float((bmax - bmin).max()), 1e-4)
    fill_scale = (output_size * 0.68 * float(np.clip(size_scale, 0.75, 1.3))) / span
    cx = cy = output_size * 0.5

    zbuf = np.full((output_size, output_size), -np.inf, dtype=np.float32)
    rgba = np.zeros((output_size, output_size, 4), dtype=np.uint8)
    l1 = np.asarray([0.38, 0.55, 0.74], dtype=np.float32)
    l1 /= np.linalg.norm(l1)
    l2 = np.asarray([-0.48, 0.25, 0.84], dtype=np.float32)
    l2 /= np.linalg.norm(l2)
    view_v = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    h1 = (l1 + view_v) / np.linalg.norm(l1 + view_v)

    for verts, faces, norms, base_rgb, spec, shininess in parts:
        shifted = (verts - center) * fill_scale
        u = shifted[:, 0] + cx
        v = -shifted[:, 1] + cy
        z = shifted[:, 2]
        for f0, f1, f2 in faces:
            x0, y0 = float(u[f0]), float(v[f0])
            x1, y1 = float(u[f1]), float(v[f1])
            x2, y2 = float(u[f2]), float(v[f2])
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) <= 1e-4:
                continue
            minx = max(0, int(np.floor(min(x0, x1, x2))))
            maxx = min(output_size - 1, int(np.ceil(max(x0, x1, x2))))
            miny = max(0, int(np.floor(min(y0, y1, y2))))
            maxy = min(output_size - 1, int(np.ceil(max(y0, y1, y2))))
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
            depth = (w0 * z[f0] + w1 * z[f1] + w2 * z[f2]).astype(np.float32)
            pz = zbuf[miny : maxy + 1, minx : maxx + 1]
            upd = m & (depth > pz)
            if not np.any(upd):
                continue
            n = w0[upd, None] * norms[f0] + w1[upd, None] * norms[f1] + w2[upd, None] * norms[f2]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
            diff1 = np.clip(np.sum(n * l1, axis=1), 0.0, 1.0)
            diff2 = np.clip(np.sum(n * l2, axis=1), 0.0, 1.0)
            ndh = np.clip(np.sum(n * h1, axis=1), 0.0, 1.0)
            lit = base_rgb * (0.34 + 0.58 * diff1[:, None] + 0.24 * diff2[:, None])
            lit += 255.0 * spec * ((ndh[:, None]) ** shininess)
            pz[upd] = depth[upd]
            patch_rgba = rgba[miny : maxy + 1, minx : maxx + 1]
            patch_rgba[upd, :3] = np.rint(np.clip(lit, 0.0, 255.0)).astype(np.uint8)
            patch_rgba[upd, 3] = 255

    return Image.fromarray(rgba, mode="RGBA")


def prepare_tryon_inputs(
    image_path: Path,
    glb_path: Path,
    out_dir: Path,
    slot: str,
    metal_finish: str = "yellow_gold",
    size_scale: float = 1.0,
    mask_center_uv: tuple[float, float] | None = None,
    landmarks_json_path: Path | None = None,
) -> dict:
    """Detect landmarks & pose, generate tryon_mask.png and angle-matched jewel_ref.png."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    obs, head_pose = extract_photo_landmarks_and_pose(image_path, landmarks_json_path=landmarks_json_path)
    with Image.open(image_path) as src:
        orig_size = src.size

    mask_img, mask_meta = build_tryon_mask(
        orig_size,
        obs.normalized_xyz,
        head_pose,
        slot=slot,
        size_scale=size_scale,
        mask_center_uv=mask_center_uv,
    )
    mask_path = out_dir / "tryon_mask.png"
    mask_img.save(mask_path, format="PNG")

    ref_img = render_angle_matched_jewelry_ref(
        glb_path,
        slot=slot,
        metal_finish=metal_finish,
        head_pose=head_pose,
        size_scale=size_scale,
    )
    ref_path = out_dir / "jewel_ref.png"
    ref_img.save(ref_path, format="PNG")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "mask_path": mask_path,
        "ref_path": ref_path,
        "head_pose": head_pose,
        "mask_meta": mask_meta,
        "orig_size": list(orig_size),
        "elapsed_ms": elapsed_ms,
    }
