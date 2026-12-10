"""Prebuilt CUDA COLMAP CLI Backend (Phase 3).

Guards against Windows CPU-only `pycolmap` wheels by checking for a system
`colmap` executable with CUDA `patch_match_stereo` support before running.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import time

from pipeline.reconstruct.base import ReconstructionBackend, ReconstructionResult


class ColmapCudaBackend(ReconstructionBackend):
    def __init__(self, colmap_bin: str | None = None) -> None:
        self.colmap_bin = colmap_bin or shutil.which("colmap")

    def is_available(self) -> bool:
        if not self.colmap_bin:
            return False
        try:
            proc = subprocess.run(
                [self.colmap_bin, "patch_match_stereo", "-h"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=10,
                check=False,
            )
            return proc.returncode == 0 and (
                "gpu_index" in proc.stdout.lower() or "cuda" in proc.stdout.lower()
            )
        except Exception:
            return False

    def reconstruct(self, session_dir: Path, max_image_size: int = 1024) -> ReconstructionResult:
        if not self.is_available():
            raise RuntimeError(
                "CUDA-enabled COLMAP binary is not available on this machine. "
                "Use NeuralFallbackBackend instead."
            )

        t0 = time.perf_counter()
        ws = session_dir / "colmap_ws"
        ws.mkdir(parents=True, exist_ok=True)
        db_path = ws / "database.db"
        img_dir = session_dir / "selected_views"
        sparse_dir = ws / "sparse"
        dense_dir = ws / "dense"
        sparse_dir.mkdir(exist_ok=True)
        dense_dir.mkdir(exist_ok=True)

        assert self.colmap_bin is not None
        cmds = [
            [
                self.colmap_bin,
                "feature_extractor",
                "--database_path",
                str(db_path),
                "--image_path",
                str(img_dir),
                "--SiftExtraction.max_image_size",
                str(max_image_size),
            ],
            [self.colmap_bin, "exhaustive_matcher", "--database_path", str(db_path)],
            [
                self.colmap_bin,
                "mapper",
                "--database_path",
                str(db_path),
                "--image_path",
                str(img_dir),
                "--output_path",
                str(sparse_dir),
            ],
            [
                self.colmap_bin,
                "image_undistorter",
                "--image_path",
                str(img_dir),
                "--input_path",
                str(sparse_dir / "0"),
                "--output_path",
                str(dense_dir),
            ],
            [
                self.colmap_bin,
                "patch_match_stereo",
                "--workspace_path",
                str(dense_dir),
                "--PatchMatchStereo.max_image_size",
                str(max_image_size),
            ],
            [
                self.colmap_bin,
                "stereo_fusion",
                "--workspace_path",
                str(dense_dir),
                "--output_path",
                str(dense_dir / "fused.ply"),
            ],
        ]
        for cmd in cmds:
            subprocess.run(cmd, check=True)

        import trimesh

        fused = trimesh.load(dense_dir / "fused.ply")
        mesh = fused.convex_hull if hasattr(fused, "convex_hull") else fused
        out_glb = session_dir / "reconstructed.glb"
        mesh.export(out_glb)

        elapsed = round(time.perf_counter() - t0, 3)
        pt_count = len(getattr(fused, "vertices", []))
        return ReconstructionResult(
            mesh_glb_path=str(out_glb),
            point_count=pt_count,
            mean_reprojection_error_px=None,
            backend_name="colmap_cuda",
            runtime_sec=elapsed,
        )
