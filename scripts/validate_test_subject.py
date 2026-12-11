"""Run the repeatable local-avatar validation pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.ingest import ingest_media
from pipeline.landmarks.ear_anchors import solve_ear_anchors
from pipeline.reconstruct.neural_fallback import NeuralFallbackBackend


def _anchor_surface_errors(
    head_mesh: trimesh.Trimesh,
    anchors: dict,
) -> dict:
    tree = cKDTree(np.asarray(head_mesh.vertices, dtype=np.float64))
    distances: list[float] = []
    frames: list[dict] = []
    for side in ("left", "right"):
        frames.extend(anchors.get("ears", {}).get(side, {}).get("landmarks", {}).values())
    frames.extend(anchors.get("nose", {}).values())
    frames.extend(anchors.get("neck", {}).get("neck_chain_curve", []))
    for frame in frames:
        position = np.asarray(frame.get("position_xyz", []), dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            continue
        distances.append(float(tree.query(position)[0]))
    return {
        "frame_count": len(distances),
        "max_error_mm": round(float(max(distances, default=0.0)), 6),
        "mean_error_mm": round(float(np.mean(distances)) if distances else 0.0, 6),
    }


def validate(input_dir: Path, output_dir: Path, max_image_size: int = 1024) -> dict:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    ingest_metrics = ingest_media(
        input_dir,
        output_dir,
        max_frames=32,
        max_dim=max_image_size,
    )
    result = NeuralFallbackBackend().reconstruct(
        output_dir,
        max_image_size=max_image_size,
    )
    anchors = solve_ear_anchors(output_dir)
    (output_dir / "anchors.json").write_text(
        json.dumps(anchors, indent=2),
        encoding="utf-8",
    )

    scene = trimesh.load(result.mesh_glb_path, force="scene")
    head = scene.geometry.get("head_skin")
    if head is None:
        raise ValueError("The reconstructed avatar has no head_skin mesh.")
    texture_path = output_dir / "face_texture.png"
    with Image.open(texture_path) as texture:
        texture_array = np.asarray(texture.convert("RGB"), dtype=np.uint8)

    capture_quality = result.metrics.get("capture_quality", {})
    rmse = float(result.metrics.get("landmark_fit_rmse_mm", 0.0))
    anchor_errors = _anchor_surface_errors(head, anchors)
    quality_report = {
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "capture_quality": capture_quality,
        "ingestion": ingest_metrics,
        "facial_identity": {
            "landmark_fit_rmse_mm": rmse,
            "per_view_rmse_mm": result.metrics.get("per_view_rmse_mm", []),
            "max_view_rmse_mm": result.metrics.get("max_view_rmse_mm"),
            "pass_under_3_5_mm": rmse < 3.5,
        },
        "mesh_completeness": {
            "geometry_names": sorted(scene.geometry),
            "head_vertex_count": int(len(head.vertices)),
            "head_face_count": int(len(head.faces)),
        },
        "texture": {
            "path": str(texture_path.resolve()),
            "size": list(texture_array.shape[:2]),
            "pixel_stddev": round(float(texture_array.std()), 4),
        },
        "local_registration": result.metrics.get("local_registration", {}),
        "anchors": {
            "surface_error": anchor_errors,
            "surface_error_pass_under_1_mm": anchor_errors["max_error_mm"] < 1.0,
        },
        "runtime": {
            "reconstruction_sec": result.runtime_sec,
            "peak_vram_mb": result.peak_vram_mb,
            "ram_consumption_measured": False,
        },
        "visual_comparison": {
            "measured": False,
            "reason": "A rendered before/after comparison requires a shared consented test capture and a renderer.",
        },
        "limitations": [
            "MediaPipe provides face landmarks, not anatomical ear landmarks.",
            "Camera intrinsics are not estimated from browser metadata.",
            "A 3-view legacy capture is explicitly low confidence.",
            "Manual ear annotations are the authoritative ear strategy in this phase.",
        ],
    }
    (output_dir / "quality_report.json").write_text(
        json.dumps(quality_report, indent=2),
        encoding="utf-8",
    )
    return quality_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-image-size", type=int, default=1024)
    args = parser.parse_args()
    report = validate(args.input_dir, args.output_dir, args.max_image_size)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
