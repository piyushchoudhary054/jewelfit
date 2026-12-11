"""Modular reconstruction benchmark and model evaluation suite."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
from pathlib import Path
import shutil
import time

import numpy as np
import trimesh

from pipeline.ingest import ingest_media
from pipeline.landmarks.ear_anchors import solve_ear_anchors
from pipeline.reconstruct.neural_fallback import NeuralFallbackBackend


def _process_memory_mb() -> float:
    """Return current process RSS / working set in MB."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.wintypes.DWORD]
        if fn(handle, ctypes.byref(counters), counters.cb):
            return round(float(counters.PeakWorkingSetSize) / (1024.0 ** 2), 2)
    except Exception:
        pass
    return 0.0


def evaluate_candidate_technologies() -> list[dict]:
    """Return local-machine feasibility & commercial-license evaluation matrix."""
    def _has_module(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False

    return [
        {
            "name": "Google GNM Head v3.0",
            "installed_locally": Path("models/gnm/gnm_head.npz").is_file(),
            "license": "Apache-2.0",
            "commercial_ok": True,
            "checkpoint_mb": 53.0,
            "vram_requirement_gb": 0.0,
            "role": "Primary parametric head/ear/nose/neck topology (253 identity PCA, native UVs)",
        },
        {
            "name": "MediaPipe Face Landmarker",
            "installed_locally": Path("models/face_landmarker.task").is_file(),
            "license": "Apache-2.0",
            "commercial_ok": True,
            "checkpoint_mb": 3.8,
            "vram_requirement_gb": 0.0,
            "role": "478 2D/3D face+iris landmarks for multi-view camera pose & identity BA",
        },
        {
            "name": "Open3D",
            "installed_locally": _has_module("open3d"),
            "license": "MIT",
            "commercial_ok": True,
            "checkpoint_mb": 0.0,
            "vram_requirement_gb": 0.0,
            "role": "Optional CPU geometry cleanup/registration (NumPy/SciPy/Trimesh handle core path)",
        },
        {
            "name": "DECA",
            "installed_locally": False,
            "license": "Non-commercial research + FLAME 2020 (non-commercial)",
            "commercial_ok": False,
            "checkpoint_mb": 200.0,
            "vram_requirement_gb": 2.0,
            "role": "Excluded: non-commercial license and registration-gated FLAME dependency",
        },
        {
            "name": "MICA",
            "installed_locally": False,
            "license": "Non-commercial FLAME 2020 + InsightFace weights",
            "commercial_ok": False,
            "checkpoint_mb": 750.0,
            "vram_requirement_gb": 2.5,
            "role": "Excluded: registration-gated FLAME 2020 non-commercial license",
        },
        {
            "name": "GAGAvatar",
            "installed_locally": False,
            "license": "MIT code + FLAME (non-commercial)",
            "commercial_ok": False,
            "checkpoint_mb": 800.0,
            "vram_requirement_gb": 2.5,
            "role": "Excluded: FLAME dependency and Gaussian Splat output lacks clean mesh surface normals",
        },
        {
            "name": "VGGT (1B)",
            "installed_locally": False,
            "license": "VGGT-1B-Commercial requires approval; >1GB checkpoint",
            "commercial_ok": False,
            "checkpoint_mb": 2000.0,
            "vram_requirement_gb": 16.0,
            "role": "Excluded: >1GB download gate and exceeds 6GB RTX 3050 VRAM ceiling",
        },
        {
            "name": "COLMAP",
            "installed_locally": shutil.which("colmap") is not None,
            "license": "BSD",
            "commercial_ok": True,
            "checkpoint_mb": 0.0,
            "vram_requirement_gb": 4.0,
            "role": "Not installed on Windows PATH; pycolmap Windows wheels lack CUDA patch_match_stereo",
        },
    ]


def benchmark_sample(sample_dir: Path, out_dir: Path) -> dict:
    """Run the improved reconstruction pipeline on a consented sample and measure metrics."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ingest_metrics = ingest_media(sample_dir, out_dir, max_frames=32, max_dim=1024)
    rec = NeuralFallbackBackend().reconstruct(out_dir, max_image_size=1024)
    anchors = solve_ear_anchors(out_dir)
    total_sec = round(time.perf_counter() - t0, 3)

    scene = trimesh.load(rec.mesh_glb_path, force="scene")
    head = scene.geometry["head_skin"]
    hair = scene.geometry["hair_mesh"]

    # Measure ear anchor symmetry and surface snap distances
    left_lobe = np.asarray(anchors["ears"]["left"]["targets"]["lobe"]["position_xyz"])
    right_lobe = np.asarray(anchors["ears"]["right"]["targets"]["lobe"]["position_xyz"])
    ear_snap_errs = []
    for side in ("left", "right"):
        for target_data in anchors["ears"][side]["targets"].values():
            pos = np.asarray(target_data["position_xyz"])
            ear_snap_errs.append(float(np.linalg.norm(head.vertices - pos, axis=1).min()))

    nose_snap_errs = [
        float(v.get("distance_to_target_mm", 0.0))
        for v in anchors.get("nose", {}).values()
    ]
    neck_snap_errs = [
        float(v.get("distance_to_target_mm", 0.0))
        for v in anchors.get("neck", {}).get("neck_chain_curve", [])
    ]

    metrics = rec.metrics or {}
    return {
        "sample_dir": str(sample_dir),
        "out_dir": str(out_dir),
        "fitting_mode": metrics.get("fitting_mode"),
        "texture_mode": metrics.get("texture_mode"),
        "view_count": metrics.get("view_count"),
        "mean_reprojection_error_px": rec.mean_reprojection_error_px,
        "per_view_reprojection_error_px": metrics.get("per_view_reprojection_error_px"),
        "identity_norm": metrics.get("identity_norm"),
        "texture_coverage": metrics.get("texture_coverage"),
        "head_vertex_count": len(head.vertices),
        "head_face_count": len(head.faces),
        "hair_watertight": bool(hair.is_watertight),
        "ear_anchor_mean_surface_dist_mm": round(float(np.mean(ear_snap_errs)), 4),
        "ear_lobe_left_right_y_diff_mm": round(abs(float(left_lobe[1] - right_lobe[1])), 3),
        "nose_anchor_mean_surface_dist_mm": round(float(np.mean(nose_snap_errs)) if nose_snap_errs else 0.0, 4),
        "neck_anchor_mean_surface_dist_mm": round(float(np.mean(neck_snap_errs)) if neck_snap_errs else 0.0, 4),
        "runtime_sec": total_sec,
        "peak_ram_mb": _process_memory_mb(),
        "peak_vram_mb": rec.peak_vram_mb,
        "ingest_accepted": ingest_metrics["accepted_count"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark JewelFit reconstruction pipeline")
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "benchmark": benchmark_sample(args.sample, args.out),
        "technologies": evaluate_candidate_technologies(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
