"""Fallback Multi-View & Feed-Forward Geometry Backend (Phase 3).

Handles machines without CUDA COLMAP (e.g., Windows CPU-only pycolmap) and
low-texture skin/hair smartphone captures. Supports calibrated multi-view
back-projection and provides a pluggable hook for MASt3R / VGGT checkpoints
(gated by the >1 GB download rule in CLAUDE.md).
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from PIL import Image
import numpy as np
import trimesh

from pipeline.reconstruct.base import ReconstructionBackend, ReconstructionResult
from pipeline.landmarks.face_mesh import (
    FaceLandmarkObservation,
    detect_face_observation,
    detect_face_observations,
)
from pipeline.landmarks.appearance_analyzer import (
    analyze_appearance,
    default_appearance,
    save_appearance,
)
from pipeline.reconstruct.face_texture import apply_face_texture, apply_skin_material
from pipeline.capture_quality import analyze_capture_quality
from pipeline.templates.hair_builder import build_hair_mesh
from pipeline.templates.flame_adapter import get_active_template


class NeuralFallbackBackend(ReconstructionBackend):
    def is_available(self) -> bool:
        return True

    def _measure_vram_mb(self) -> float:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                torch.cuda.empty_cache()
                return round(float(mb), 2)
        except Exception:
            pass
        return 0.0

    def reconstruct(self, session_dir: Path, max_image_size: int = 1024) -> ReconstructionResult:
        t0 = time.perf_counter()
        views_dir = session_dir / "selected_views"
        view_files = sorted(views_dir.glob("*.png"))
        if not view_files:
            raise ValueError(f"No selected views found in {views_dir}")

        # Verify image dimensions respect 6 GB VRAM ceiling
        with Image.open(view_files[0]) as im:
            w, h = im.size
            if max(w, h) > max_image_size:
                raise ValueError(f"Image exceeds max_image_size={max_image_size}: {(w, h)}")

        cameras_file = session_dir / "cameras.json"
        observations: list[FaceLandmarkObservation] = []
        input_manifest_path = session_dir / "view_manifest.json"
        input_manifest = (
            json.loads(input_manifest_path.read_text(encoding="utf-8"))
            if input_manifest_path.is_file()
            else {}
        )
        view_names = {
            Path(view["selected_file"]).name: view["view_name"]
            for view in input_manifest.get("views", [])
            if isinstance(view, dict)
            and isinstance(view.get("selected_file"), str)
            and isinstance(view.get("view_name"), str)
        }
        if not cameras_file.exists():
            if len(view_files) == 1:
                single_observation = detect_face_observation(view_files)
                observations = [single_observation] if single_observation is not None else []
            else:
                observations = detect_face_observations(
                    view_files,
                    view_names=view_names,
                )
            if not observations:
                raise ValueError(
                    "No face was detected in the uploaded images. Use a clear, "
                    "front-facing photo or video with the face visible."
                )
            front_index = next(
                (index for index, item in enumerate(observations) if item.view_name == "front"),
                max(
                    range(len(observations)),
                    key=lambda index: observations[index].quality_score
                    / (1.0 + abs(observations[index].yaw_deg) / 45.0),
                ),
            )
            observations = [
                observations[front_index],
                *[
                    item
                    for index, item in enumerate(observations)
                    if index != front_index
                ],
            ]
        capture_quality = analyze_capture_quality(
            views_dir,
            input_manifest,
            observations,
        )
        (session_dir / "capture_quality.json").write_text(
            json.dumps(capture_quality, indent=2),
            encoding="utf-8",
        )
        face_observation = observations[0] if observations else None

        appearance = (
            analyze_appearance(face_observation)
            if face_observation is not None
            else default_appearance()
        )
        if face_observation is not None:
            brow_indices = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
            appearance["brow_top_y"] = float(
                np.max(face_observation.points_xyz[brow_indices, 1])
            )
        save_appearance(appearance, session_dir / "appearance.json")

        # Cap multi-view BA/baking at up to 7 yaw-diverse sharpest frames for 6GB/15GB efficiency
        fit_observations = observations
        if len(observations) > 7:
            selected_obs: list[FaceLandmarkObservation] = [observations[0]]
            remaining = sorted(
                observations[1:],
                key=lambda item: item.quality_score,
                reverse=True,
            )
            yaw_buckets: dict[int, FaceLandmarkObservation] = {}
            for item in remaining:
                bucket = int(round(item.yaw_deg / 15.0))
                if bucket not in yaw_buckets:
                    yaw_buckets[bucket] = item
                if len(yaw_buckets) >= 6:
                    break
            selected_obs.extend(yaw_buckets.values())
            fit_observations = selected_obs[:7]

        shape_params: dict = {}
        if face_observation is not None:
            image_sizes = []
            for item in fit_observations:
                with Image.open(item.image_path) as obs_img:
                    image_sizes.append(obs_img.size)
            shape_params = {
                "face_landmarks_xyz": face_observation.points_xyz,
                "face_type": appearance["face_type"],
                "face_ratios": appearance["face_ratios"],
                "body_template": appearance.get("body_template", "male"),
                "normalized_landmarks_views": [item.normalized_xyz for item in fit_observations],
                "image_sizes_views": image_sizes,
                "view_names_views": [item.view_name for item in fit_observations],
            }
            if len(fit_observations) > 1:
                shape_params["face_landmarks_views_xyz"] = [
                    item.points_xyz for item in fit_observations
                ]
                shape_params["front_view_index"] = 0

        template = get_active_template()
        generate_eye_meshes = getattr(template, "generate_eye_meshes", None)
        has_gnm_eyes = callable(generate_eye_meshes)
        mesh = template.generate_mesh(shape_params=shape_params)

        fit_metrics = getattr(template, "last_fit_metrics", {})
        reproj_err = fit_metrics.get("mean_reprojection_error_px")
        if reproj_err is None and face_observation is not None:
            with Image.open(face_observation.image_path) as reference_image:
                image_width, image_height = reference_image.size
            design = np.column_stack(
                (
                    face_observation.points_xyz,
                    np.ones(len(face_observation.points_xyz), dtype=np.float64),
                )
            )
            projected = design @ np.asarray(appearance["photo_projection"], dtype=np.float64)
            residual_px = (
                projected - face_observation.normalized_xyz[:, :2]
            ) * np.asarray([image_width, image_height], dtype=np.float64)
            reproj_err = float(
                np.mean(np.linalg.norm(residual_px, axis=1))
            )

        texture_path = session_dir / "face_texture.png"
        bake_metrics: dict = {}
        local_reg_diag: dict = {}
        registered_closeups: list[tuple[str, Path, dict]] = []
        if face_observation is not None:
            scene = apply_face_texture(
                mesh,
                face_observation,
                skin_rgb=appearance["skin_rgb"],
                include_eyeballs=not has_gnm_eyes,
                texture_path=texture_path,
                observations=fit_observations,
                view_transforms=getattr(template, "last_view_transforms", []),
                view_cameras=getattr(template, "last_view_cameras", []),
                hair_rgb=appearance["hair_color_rgb"],
                brow_top_y=appearance.get("brow_top_y"),
                has_neck_closeup=False,
                bake_metrics_out=bake_metrics,
            )
            from pipeline.reconstruct.local_registration import (
                CLOSEUP_VIEW_NAMES,
                run_local_closeup_registration,
            )

            has_supplied_closeups = any(
                (view_names.get(vf.name) or vf.stem) in CLOSEUP_VIEW_NAMES
                for vf in view_files
            )
            with Image.open(texture_path) as base_tex_img:
                ref_tex = base_tex_img.convert("RGB") if has_supplied_closeups else None
            local_reg_diag, registered_closeups = run_local_closeup_registration(
                view_files,
                view_names,
                mesh,
                template=template,
                ref_texture=ref_tex,
            )
            if registered_closeups:
                has_reg_neck = any(item[0] == "neck_upper_chest" for item in registered_closeups)
                scene = apply_face_texture(
                    mesh,
                    face_observation,
                    skin_rgb=appearance["skin_rgb"],
                    include_eyeballs=not has_gnm_eyes,
                    texture_path=texture_path,
                    observations=fit_observations,
                    view_transforms=getattr(template, "last_view_transforms", []),
                    view_cameras=getattr(template, "last_view_cameras", []),
                    hair_rgb=appearance["hair_color_rgb"],
                    brow_top_y=appearance.get("brow_top_y"),
                    has_neck_closeup=has_reg_neck,
                    bake_metrics_out=bake_metrics,
                    local_closeup_views=registered_closeups,
                )
        else:
            from pipeline.reconstruct.local_registration import run_local_closeup_registration

            local_reg_diag, registered_closeups = run_local_closeup_registration(
                (),
                {},
                mesh,
                template=template,
            )
            scene = apply_skin_material(mesh, appearance["skin_rgb"])
            Image.new("RGB", (1024, 1024), tuple(appearance["skin_rgb"])).save(
                texture_path,
                format="PNG",
            )
        capture_quality["local_registration"] = local_reg_diag
        (session_dir / "capture_quality.json").write_text(
            json.dumps(capture_quality, indent=2),
            encoding="utf-8",
        )
        if has_gnm_eyes:
            for eye_name, eye_mesh in generate_eye_meshes().items():
                scene.add_geometry(eye_mesh, node_name=eye_name, geom_name=eye_name)
        generate_studio_bust = getattr(template, "generate_studio_bust", None)
        if callable(generate_studio_bust):
            for bust_name, bust_mesh in generate_studio_bust(
                body_template=appearance.get("body_template", "male"),
                head_mesh=mesh,
            ).items():
                scene.add_geometry(
                    bust_mesh,
                    node_name=bust_name,
                    geom_name=bust_name,
                )
        raw_hair_rgb = list(appearance.get("hair_color_rgb") or [22, 20, 20])
        # Anchor natural dark/black hair to #161414 so highlight washout never makes black hair look pale grey
        hair_rgb = [22, 20, 20] if max(raw_hair_rgb) <= 50 and (max(raw_hair_rgb) - min(raw_hair_rgb)) <= 12 else raw_hair_rgb
        hair_mesh = build_hair_mesh(
            mesh,
            appearance["hair_length"],
            brow_top_y=appearance.get("brow_top_y"),
            hair_rgb=hair_rgb,
            hair_volume_mm=8.0,
            hairline_above_brow_mm=appearance.get("hairline_above_brow_mm"),
        )
        scene.add_geometry(hair_mesh, node_name="hair_mesh", geom_name="hair_mesh")

        out_glb = session_dir / "reconstructed.glb"
        scene.export(out_glb)
        from pipeline.reconstruct.face_texture import clamp_glb_texture_wrapping

        clamp_glb_texture_wrapping(out_glb)

        capture_mode = input_manifest.get(
            "capture_mode",
            "single_view_low_ear_confidence" if len(observations) <= 1 else "multi_view_upload",
        )
        landmarks_document = {
            "capture_mode": capture_mode,
            "views": [
                {
                    "view_name": item.view_name,
                    "image_name": item.image_path.name,
                    "yaw_deg": item.yaw_deg,
                    "quality_score": item.quality_score,
                    "points_xyz": item.points_xyz.round(4).tolist(),
                    "normalized_xyz": item.normalized_xyz.round(7).tolist(),
                }
                for item in observations
            ],
        }
        (session_dir / "landmarks.json").write_text(
            json.dumps(landmarks_document, indent=2),
            encoding="utf-8",
        )

        point_count = sum(len(geometry.vertices) for geometry in scene.geometry.values())
        elapsed = round(time.perf_counter() - t0, 3)
        fit_metrics = getattr(template, "last_fit_metrics", {})
        eye_distance_px = 0.0
        if face_observation is not None:
            with Image.open(face_observation.image_path) as reference_image:
                image_width, image_height = reference_image.size
            eye_distance_px = float(
                np.linalg.norm(
                    (face_observation.normalized_xyz[33, :2]
                     - face_observation.normalized_xyz[263, :2])
                    * np.asarray([image_width, image_height])
                )
            )
        ear_confidence = (
            min(0.95, 0.45 + 0.15 * max(0, len(observations) - 1))
            if len(observations) > 1
            else 0.3
        )
        metrics = {
            **fit_metrics,
            **bake_metrics,
            "capture_mode": capture_mode,
            "view_count": len(observations),
            "landmark_count": sum(len(item.points_xyz) for item in observations),
            "scale_confidence": round(min(1.0, eye_distance_px / 80.0), 4),
            "ear_visibility_confidence": round(ear_confidence, 4),
            "capture_quality": capture_quality,
            "local_registration": local_reg_diag,
        }
        return ReconstructionResult(
            mesh_glb_path=str(out_glb),
            point_count=int(point_count),
            mean_reprojection_error_px=reproj_err,
            backend_name="mediapipe_face_mesh" if face_observation is not None else "neural_fallback",
            runtime_sec=elapsed,
            peak_vram_mb=self._measure_vram_mb(),
            metrics=metrics,
        )
