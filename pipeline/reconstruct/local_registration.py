"""Local SIFT/ORB + solvePnPRansac registration for close-up ear and neck captures."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.spatial import cKDTree
import trimesh

from pipeline.landmarks.face_mesh import FaceLandmarkObservation

CLOSEUP_VIEW_NAMES = ("left_ear_closeup", "right_ear_closeup", "neck_upper_chest")
MIN_MATCH_COUNT = 10
MIN_INLIER_COUNT = 8
MIN_INLIER_RATIO = 0.25
MAX_REPROJECTION_RMSE_PX = 10.0
MAX_POSE_ROTATION_DEV_DEG = 45.0
MAX_PINNA_OFFSET_MM = 2.2


def _opencv_look_at(cam_pos: NDArray[np.float64], target: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build OpenCV camera extrinsics (R, t) with +Z forward and +Y down."""
    forward = target - cam_pos
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    world_down = np.asarray([0.0, -1.0, 0.0], dtype=np.float64)
    right = np.cross(world_down, forward)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    right /= float(np.linalg.norm(right))
    down = np.cross(forward, right)
    down /= max(float(np.linalg.norm(down)), 1e-8)
    rot = np.vstack((right, down, forward))
    trans = -rot @ cam_pos
    return rot, trans


def _ear_side_vertex_indices(
    head_mesh: trimesh.Trimesh,
    template: object,
    side: str,
) -> NDArray[np.int64]:
    verts = np.asarray(head_mesh.vertices, dtype=np.float64)
    split_vi = head_mesh.metadata.get("gnm_skin_vertex_indices")
    raw_to_split = head_mesh.metadata.get("gnm_raw_to_split")
    has_group = callable(getattr(template, "_group", None))
    if has_group and split_vi is not None and raw_to_split is not None:
        raw_ears = np.asarray(template._group("ears"), dtype=np.float64) > 0.5
        gnm_side_name = "right" if side == "left" else "left"
        raw_side = np.asarray(template._group(gnm_side_name), dtype=np.float64) > 0.5
        mesh_mask = (raw_ears & raw_side)[np.asarray(split_vi, dtype=np.int64)]
        idx = np.flatnonzero(mesh_mask)
        if len(idx) >= 15:
            return idx
    # Geometric ear zone fallback if metadata/template unavailable
    sign = 1.0 if side == "left" else -1.0
    mask = (
        (verts[:, 0] * sign > 52.0)
        & (verts[:, 1] > -68.0)
        & (verts[:, 1] < 24.0)
        & (verts[:, 2] < -18.0)
    )
    return np.flatnonzero(mask)


def canonical_local_camera(
    view_name: str,
    head_mesh: trimesh.Trimesh,
    width: int,
    height: int,
    template: object = None,
) -> dict:
    """Return initial OpenCV camera intrinsics and extrinsics for a close-up region."""
    verts = np.asarray(head_mesh.vertices, dtype=np.float64)
    if view_name == "left_ear_closeup":
        ear_idx = _ear_side_vertex_indices(head_mesh, template, "left")
        target = verts[ear_idx].mean(axis=0) if len(ear_idx) else np.asarray([74.0, -28.0, -64.0])
        cam_pos = target + np.asarray([135.0, 2.0, 26.0], dtype=np.float64)
    elif view_name == "right_ear_closeup":
        ear_idx = _ear_side_vertex_indices(head_mesh, template, "right")
        target = verts[ear_idx].mean(axis=0) if len(ear_idx) else np.asarray([-74.0, -28.0, -64.0])
        cam_pos = target + np.asarray([-135.0, 2.0, 26.0], dtype=np.float64)
    elif view_name == "neck_upper_chest":
        neck_mask = verts[:, 1] < -112.0
        target = verts[neck_mask].mean(axis=0) if np.any(neck_mask) else np.asarray([0.0, -155.0, -22.0])
        cam_pos = target + np.asarray([0.0, 12.0, 250.0], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported close-up view name: {view_name}")

    rot, trans = _opencv_look_at(cam_pos, target)
    focal = 1.2 * float(max(width, height))
    return {
        "view_name": view_name,
        "R": rot,
        "t": trans,
        "f": float(focal),
        "W": int(width),
        "H": int(height),
        "target": target,
    }


def _render_local_reference(
    head_mesh: trimesh.Trimesh,
    texture: Image.Image | None,
    cam_info: dict,
    work_width: int,
    work_height: int,
) -> tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.bool_]]:
    """Rasterize the fitted GNM mesh region into canonical pose, returning RGB + 3D surface map."""
    scale_x = float(work_width) / float(cam_info["W"])
    scale_y = float(work_height) / float(cam_info["H"])
    focal = float(cam_info["f"]) * 0.5 * (scale_x + scale_y)
    cx, cy = work_width * 0.5, work_height * 0.5

    rot = np.asarray(cam_info["R"], dtype=np.float64)
    trans = np.asarray(cam_info["t"], dtype=np.float64)
    verts = np.asarray(head_mesh.vertices, dtype=np.float64)
    faces = np.asarray(head_mesh.faces, dtype=np.int64)
    normals = np.asarray(head_mesh.vertex_normals, dtype=np.float64)
    verts_cam = verts @ rot.T + trans
    normals_cam = normals @ rot.T

    uv = head_mesh.metadata.get("gnm_uvs")
    if uv is None and getattr(head_mesh.visual, "uv", None) is not None:
        uv = head_mesh.visual.uv
    tex_arr = np.asarray(texture.convert("RGB"), dtype=np.float32) if texture is not None else None

    z = verts_cam[:, 2]
    valid_v = z > 10.0
    safe_z = np.maximum(z, 10.0)
    u = focal * (verts_cam[:, 0] / safe_z) + cx
    v = focal * (verts_cam[:, 1] / safe_z) + cy

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    in_bounds = (
        valid_v[f0] & valid_v[f1] & valid_v[f2]
        & (np.maximum.reduce([u[f0], u[f1], u[f2]]) >= 0.0)
        & (np.minimum.reduce([u[f0], u[f1], u[f2]]) < float(work_width))
        & (np.maximum.reduce([v[f0], v[f1], v[f2]]) >= 0.0)
        & (np.minimum.reduce([v[f0], v[f1], v[f2]]) < float(work_height))
    )

    zbuf = np.full((work_height, work_width), np.inf, dtype=np.float32)
    rgb_buf = np.zeros((work_height, work_width, 3), dtype=np.uint8)
    xyz_buf = np.zeros((work_height, work_width, 3), dtype=np.float64)
    fg_mask = np.zeros((work_height, work_width), dtype=bool)

    for fi in np.flatnonzero(in_bounds):
        i0, i1, i2 = int(f0[fi]), int(f1[fi]), int(f2[fi])
        x0, y0 = float(u[i0]), float(v[i0])
        x1, y1 = float(u[i1]), float(v[i1])
        x2, y2 = float(u[i2]), float(v[i2])
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-4:
            continue
        minx = max(0, int(np.floor(min(x0, x1, x2))))
        maxx = min(work_width - 1, int(np.ceil(max(x0, x1, x2))))
        miny = max(0, int(np.floor(min(y0, y1, y2))))
        maxy = min(work_height - 1, int(np.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy:
            continue
        gx = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
        gy = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(mask):
            continue
        depth = (w0 * z[i0] + w1 * z[i1] + w2 * z[i2]).astype(np.float32)
        patch_z = zbuf[miny : maxy + 1, minx : maxx + 1]
        upd = mask & (depth < patch_z)
        if not np.any(upd):
            continue
        patch_z[upd] = depth[upd]
        fg_mask[miny : maxy + 1, minx : maxx + 1][upd] = True

        xyz_patch = (
            w0[upd, None] * verts[i0]
            + w1[upd, None] * verts[i1]
            + w2[upd, None] * verts[i2]
        )
        xyz_buf[miny : maxy + 1, minx : maxx + 1][upd] = xyz_patch

        n_patch = (
            w0[upd, None] * normals_cam[i0]
            + w1[upd, None] * normals_cam[i1]
            + w2[upd, None] * normals_cam[i2]
        )
        n_patch /= np.maximum(np.linalg.norm(n_patch, axis=1, keepdims=True), 1e-6)
        shade = 0.35 + 0.65 * np.clip(-n_patch[:, 2], 0.0, 1.0)
        if tex_arr is not None and uv is not None:
            th, tw = tex_arr.shape[:2]
            uu = np.clip(w0[upd] * uv[i0, 0] + w1[upd] * uv[i1, 0] + w2[upd] * uv[i2, 0], 0.0, 1.0) * (tw - 1)
            vv = (1.0 - np.clip(w0[upd] * uv[i0, 1] + w1[upd] * uv[i1, 1] + w2[upd] * uv[i2, 1], 0.0, 1.0)) * (th - 1)
            albedo = tex_arr[np.rint(vv).astype(np.int32), np.rint(uu).astype(np.int32)]
        else:
            albedo = np.full((len(n_patch), 3), 165.0, dtype=np.float32)
        rgb_buf[miny : maxy + 1, minx : maxx + 1][upd] = np.clip(
            albedo * (0.45 + 0.55 * shade[:, None]),
            0.0,
            255.0,
        ).astype(np.uint8)

    return rgb_buf, xyz_buf, fg_mask


def _match_sift_or_orb(
    ref_gray: NDArray[np.uint8],
    qry_gray: NDArray[np.uint8],
    fg_mask: NDArray[np.bool_],
) -> tuple[str | None, list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Run SIFT feature matching with automatic ORB fallback."""
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    ref_eq = clahe.apply(ref_gray)
    qry_eq = clahe.apply(qry_gray)

    attempts: list[tuple[str, object, int, float]] = []
    if hasattr(cv2, "SIFT_create"):
        attempts.append(("SIFT", cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.025), cv2.NORM_L2, 0.78))
    attempts.append(("ORB", cv2.ORB_create(nfeatures=1500, fastThreshold=7), cv2.NORM_HAMMING, 0.80))

    best_detector: str | None = None
    best_pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    h_ref, w_ref = fg_mask.shape[:2]

    for det_name, det, norm_type, ratio in attempts:
        kp_r, des_r = det.detectAndCompute(ref_eq, fg_mask.astype(np.uint8) * 255)
        kp_q, des_q = det.detectAndCompute(qry_eq, None)
        if des_r is None or des_q is None or len(kp_r) < 6 or len(kp_q) < 6:
            if best_detector is None:
                best_detector = det_name
            continue
        matcher = cv2.BFMatcher(norm_type, crossCheck=False)
        knn = matcher.knnMatch(des_r, des_q, k=2)
        pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for match_pair in knn:
            if len(match_pair) < 2:
                continue
            m, n = match_pair
            if m.distance >= ratio * n.distance:
                continue
            xr, yr = kp_r[m.queryIdx].pt
            xq, yq = kp_q[m.trainIdx].pt
            xi = int(np.clip(round(xr), 0, w_ref - 1))
            yi = int(np.clip(round(yr), 0, h_ref - 1))
            if fg_mask[yi, xi]:
                pairs.append(((float(xr), float(yr)), (float(xq), float(yq))))
        if len(pairs) > len(best_pairs):
            best_pairs = pairs
            best_detector = det_name
        if len(best_pairs) >= MIN_MATCH_COUNT and det_name == "SIFT":
            break

    return best_detector, best_pairs


def register_local_closeup_view(
    view_name: str,
    image_path: Path,
    head_mesh: trimesh.Trimesh,
    template: object = None,
    ref_texture: Image.Image | None = None,
) -> dict:
    """Register an ear or neck close-up view onto the fitted GNM avatar via SIFT/ORB + solvePnPRansac."""
    with Image.open(image_path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    orig_h, orig_w = rgb.shape[:2]
    cam_init = canonical_local_camera(view_name, head_mesh, orig_w, orig_h, template=template)

    work_max = 384.0
    scale = min(work_max / float(max(orig_w, orig_h)), 1.0)
    work_w = max(96, int(round(orig_w * scale)))
    work_h = max(96, int(round(orig_h * scale)))

    ref_rgb, xyz_buf, fg_mask = _render_local_reference(
        head_mesh,
        ref_texture,
        cam_init,
        work_w,
        work_h,
    )
    ref_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    qry_resized = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    qry_gray = cv2.cvtColor(qry_resized, cv2.COLOR_RGB2GRAY)

    detector, pairs = _match_sift_or_orb(ref_gray, qry_gray, fg_mask)
    match_count = len(pairs)

    base_diag = {
        "view_name": view_name,
        "attempted": True,
        "success": False,
        "detector": detector,
        "match_count": match_count,
        "inlier_count": 0,
        "inlier_ratio": 0.0,
        "reprojection_rmse_px": None,
        "estimated_camera_pose": None,
        "refinement_status": "not_refined",
        "camera_info": None,
        "image_path": str(image_path),
    }
    if match_count < MIN_MATCH_COUNT:
        base_diag["refinement_status"] = f"failed_insufficient_matches ({match_count} < {MIN_MATCH_COUNT})"
        return base_diag

    sx = float(orig_w) / float(work_w)
    sy = float(orig_h) / float(work_h)
    pts_3d: list[NDArray[np.float64]] = []
    pts_2d: list[list[float]] = []
    for (xr, yr), (xq, yq) in pairs:
        xi = int(np.clip(round(xr), 0, work_w - 1))
        yi = int(np.clip(round(yr), 0, work_h - 1))
        if not fg_mask[yi, xi]:
            continue
        p3 = xyz_buf[yi, xi]
        if not np.isfinite(p3).all():
            continue
        pts_3d.append(p3)
        pts_2d.append([xq * sx, yq * sy])

    if len(pts_3d) < MIN_MATCH_COUNT:
        base_diag["match_count"] = len(pts_3d)
        base_diag["refinement_status"] = "failed_insufficient_3d_correspondences"
        return base_diag

    obj_pts = np.asarray(pts_3d, dtype=np.float64)
    img_pts = np.asarray(pts_2d, dtype=np.float64)
    focal = float(cam_init["f"])
    cam_k = np.asarray(
        [[focal, 0.0, orig_w * 0.5], [0.0, focal, orig_h * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rvec_init, _ = cv2.Rodrigues(np.asarray(cam_init["R"], dtype=np.float64))
    tvec_init = np.asarray(cam_init["t"], dtype=np.float64).reshape(3, 1)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj_pts,
        img_pts,
        cam_k,
        None,
        rvec=rvec_init.copy(),
        tvec=tvec_init.copy(),
        useExtrinsicGuess=True,
        iterationsCount=300,
        reprojectionError=8.0,
        confidence=0.99,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if (not ok or inliers is None or len(inliers) < MIN_INLIER_COUNT) and len(obj_pts) >= MIN_INLIER_COUNT:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts,
            img_pts,
            cam_k,
            None,
            useExtrinsicGuess=False,
            iterationsCount=400,
            reprojectionError=8.0,
            confidence=0.99,
            flags=cv2.SOLVEPNP_EPNP,
        )

    if not ok or inliers is None or len(inliers) == 0:
        base_diag["refinement_status"] = "failed_pnp_ransac"
        return base_diag

    inlier_idx = inliers.ravel()
    inlier_count = int(len(inlier_idx))
    inlier_ratio = float(inlier_count / max(len(obj_pts), 1))
    projected, _ = cv2.projectPoints(obj_pts[inlier_idx], rvec, tvec, cam_k, None)
    errs = np.linalg.norm(projected.reshape(-1, 2) - img_pts[inlier_idx], axis=1)
    rmse_px = float(np.sqrt(np.mean(errs ** 2)))

    rot_est, _ = cv2.Rodrigues(rvec)
    rot_init = np.asarray(cam_init["R"], dtype=np.float64)
    rel_trace = float(np.clip((np.trace(rot_est @ rot_init.T) - 1.0) * 0.5, -1.0, 1.0))
    rot_dev_deg = float(np.rad2deg(np.arccos(rel_trace)))
    target_cam = rot_est @ np.asarray(cam_init["target"], dtype=np.float64) + tvec.ravel()

    base_diag["inlier_count"] = inlier_count
    base_diag["inlier_ratio"] = round(inlier_ratio, 4)
    base_diag["reprojection_rmse_px"] = round(rmse_px, 4)

    if inlier_count < MIN_INLIER_COUNT:
        base_diag["refinement_status"] = f"failed_low_inliers ({inlier_count} < {MIN_INLIER_COUNT})"
        return base_diag
    if inlier_ratio < MIN_INLIER_RATIO:
        base_diag["refinement_status"] = f"failed_low_inlier_ratio ({inlier_ratio:.3f} < {MIN_INLIER_RATIO})"
        return base_diag
    if rmse_px > MAX_REPROJECTION_RMSE_PX:
        base_diag["refinement_status"] = f"failed_high_reprojection_rmse ({rmse_px:.2f}px > {MAX_REPROJECTION_RMSE_PX}px)"
        return base_diag
    if rot_dev_deg > MAX_POSE_ROTATION_DEV_DEG or target_cam[2] < 35.0 or target_cam[2] > 900.0:
        base_diag["refinement_status"] = (
            f"failed_unstable_pose (rot_dev={rot_dev_deg:.1f}deg, depth={target_cam[2]:.1f}mm)"
        )
        return base_diag

    cam_info = {
        "view_name": view_name,
        "R": rot_est,
        "t": tvec.ravel(),
        "f": focal,
        "W": orig_w,
        "H": orig_h,
    }
    base_diag["success"] = True
    base_diag["estimated_camera_pose"] = {
        "rvec": [round(float(v), 5) for v in rvec.ravel()],
        "tvec_mm": [round(float(v), 3) for v in tvec.ravel()],
        "focal_px": round(focal, 2),
        "rotation_deviation_deg": round(rot_dev_deg, 2),
    }
    base_diag["refinement_status"] = "registered_pose_valid"
    base_diag["camera_info"] = cam_info
    return base_diag


def refine_ear_pinna_geometry(
    head_mesh: trimesh.Trimesh,
    side: str,
    closeup_image_path: Path,
    camera_info: dict,
    template: object = None,
    max_offset_mm: float = MAX_PINNA_OFFSET_MM,
) -> dict:
    """Apply bounded, topology-preserving ear pinna refinement from a registered ear close-up."""
    ear_idx = _ear_side_vertex_indices(head_mesh, template, side)
    if len(ear_idx) < 20:
        return {"applied": False, "reason": "insufficient_ear_vertices"}

    verts = np.asarray(head_mesh.vertices, dtype=np.float64).copy()
    normals = np.asarray(head_mesh.vertex_normals, dtype=np.float64)
    ear_mask = np.zeros(len(verts), dtype=bool)
    ear_mask[ear_idx] = True
    non_ear_verts = verts[~ear_mask]
    if len(non_ear_verts) == 0:
        return {"applied": False, "reason": "no_attachment_reference"}

    # Smooth base anchor weight so skull-to-ear seam never separates or self-intersects
    base_dists = cKDTree(non_ear_verts).query(verts[ear_idx])[0]
    mobility = np.clip((base_dists - 3.5) / 8.0, 0.0, 1.0)

    with Image.open(closeup_image_path) as img:
        gray = cv2.cvtColor(np.asarray(img.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    h_img, w_img = gray.shape[:2]
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(blurred, 45, 130)
    edge_y, edge_x = np.nonzero(edges)
    if len(edge_x) < 20:
        return {"applied": False, "reason": "insufficient_image_edges"}

    edge_tree = cKDTree(np.column_stack((edge_x, edge_y)).astype(np.float64))
    rot = np.asarray(camera_info["R"], dtype=np.float64)
    trans = np.asarray(camera_info["t"], dtype=np.float64)
    focal = float(camera_info["f"])
    cx, cy = w_img * 0.5, h_img * 0.5

    ear_pts = verts[ear_idx]
    cam_pts = ear_pts @ rot.T + trans
    safe_z = np.maximum(cam_pts[:, 2], 10.0)
    proj_uv = np.column_stack((focal * (cam_pts[:, 0] / safe_z) + cx, focal * (cam_pts[:, 1] / safe_z) + cy))

    # Only refine outer helical/pinna contour vertices whose depth is positive & in frame
    in_frame = (
        (cam_pts[:, 2] > 20.0)
        & (proj_uv[:, 0] >= 4.0) & (proj_uv[:, 0] < w_img - 4.0)
        & (proj_uv[:, 1] >= 4.0) & (proj_uv[:, 1] < h_img - 4.0)
    )
    dists_px, nn_edge = edge_tree.query(proj_uv)
    edge_pts = np.column_stack((edge_x[nn_edge], edge_y[nn_edge])).astype(np.float64)

    # Convert valid pixel shift into bounded 3D contour offset in local pinna plane (per-vertex <= max_offset_mm)
    raw_offsets = np.zeros_like(ear_pts)
    search_radius_px = max(8.0, 0.018 * float(max(w_img, h_img)))
    valid_shift = in_frame & (mobility > 0.05) & (dists_px <= search_radius_px)
    if not np.any(valid_shift):
        return {"applied": False, "reason": "no_matched_contour_edges"}

    mm_per_px = safe_z[valid_shift] / focal
    duv = edge_pts[valid_shift] - proj_uv[valid_shift]
    delta_cam = np.column_stack((duv[:, 0] * mm_per_px, duv[:, 1] * mm_per_px, np.zeros(np.count_nonzero(valid_shift))))
    delta_world = delta_cam @ rot
    # Damp by mobility & keep within safe pinna tolerance
    delta_norm = np.linalg.norm(delta_world, axis=1, keepdims=True)
    scale_cap = np.minimum(1.0, max_offset_mm / np.maximum(delta_norm, 1e-8))
    raw_offsets[valid_shift] = delta_world * scale_cap * 0.45 * mobility[valid_shift, None]

    # Laplacian smooth displacement across ear vertices to preserve smooth curvature
    ear_local_map = np.full(len(verts), -1, dtype=np.int64)
    ear_local_map[ear_idx] = np.arange(len(ear_idx), dtype=np.int64)
    adj: list[list[int]] = [[] for _ in range(len(ear_idx))]
    for f0, f1, f2 in np.asarray(head_mesh.faces, dtype=np.int64):
        loc = [int(ear_local_map[f0]), int(ear_local_map[f1]), int(ear_local_map[f2])]
        if all(idx >= 0 for idx in loc):
            for a, b in ((loc[0], loc[1]), (loc[1], loc[2]), (loc[2], loc[0])):
                if b not in adj[a]:
                    adj[a].append(b)
                if a not in adj[b]:
                    adj[b].append(a)
    smoothed = raw_offsets.copy()
    for _ in range(4):
        nxt = smoothed.copy()
        for i, nbrs in enumerate(adj):
            if nbrs and mobility[i] > 0.0:
                nxt[i] = (0.45 * smoothed[i] + 0.55 * smoothed[nbrs].mean(axis=0)) * mobility[i]
        smoothed = nxt

    norms_mm = np.linalg.norm(smoothed, axis=1)
    over = norms_mm > max_offset_mm
    if np.any(over):
        smoothed[over] *= (max_offset_mm / norms_mm[over])[:, None]

    verts[ear_idx] += smoothed
    head_mesh.vertices = verts
    head_mesh.fix_normals()
    final_norms = np.linalg.norm(smoothed, axis=1)
    return {
        "applied": True,
        "vertex_count": int(len(ear_idx)),
        "mean_displacement_mm": round(float(np.mean(final_norms)), 4),
        "max_displacement_mm": round(float(np.max(final_norms)), 4),
    }


def run_local_closeup_registration(
    view_files: Iterable[Path],
    view_names: dict[str, str],
    head_mesh: trimesh.Trimesh,
    template: object = None,
    ref_texture: Image.Image | None = None,
) -> tuple[dict[str, dict], list[tuple[str, Path, dict]]]:
    """Attempt SIFT/ORB + solvePnPRansac registration for any supplied ear/neck close-up views."""
    by_view_name: dict[str, Path] = {}
    for path in view_files:
        mapped = view_names.get(path.name) or path.stem
        if mapped in CLOSEUP_VIEW_NAMES:
            by_view_name[mapped] = path

    diagnostics: dict[str, dict] = {}
    registered_views: list[tuple[str, Path, dict]] = []
    for view_name in CLOSEUP_VIEW_NAMES:
        img_path = by_view_name.get(view_name)
        if img_path is None or not img_path.is_file():
            diagnostics[view_name] = {
                "view_name": view_name,
                "attempted": False,
                "success": False,
                "detector": None,
                "match_count": 0,
                "inlier_count": 0,
                "inlier_ratio": 0.0,
                "reprojection_rmse_px": None,
                "estimated_camera_pose": None,
                "refinement_status": "not_supplied",
            }
            continue

        reg = register_local_closeup_view(
            view_name,
            img_path,
            head_mesh,
            template=template,
            ref_texture=ref_texture,
        )
        cam_info = reg.pop("camera_info", None)
        reg.pop("image_path", None)
        if reg["success"] and cam_info is not None:
            registered_views.append((view_name, img_path, cam_info))
            if view_name in {"left_ear_closeup", "right_ear_closeup"}:
                side = "left" if view_name == "left_ear_closeup" else "right"
                pinna_stats = refine_ear_pinna_geometry(
                    head_mesh,
                    side,
                    img_path,
                    cam_info,
                    template=template,
                )
                reg["pinna_refinement"] = pinna_stats
                if pinna_stats.get("applied"):
                    reg["refinement_status"] = (
                        f"refined_pinna_{pinna_stats['max_displacement_mm']:.2f}mm"
                    )
                else:
                    reg["refinement_status"] = "registered_texture_only"
            else:
                reg["refinement_status"] = "registered_texture_only"
        diagnostics[view_name] = reg

    return diagnostics, registered_views
