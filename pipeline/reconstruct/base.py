"""Abstract Reconstruction Backend Interface (Phase 3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ReconstructionResult:
    mesh_glb_path: str
    point_count: int
    mean_reprojection_error_px: float | None
    backend_name: str
    runtime_sec: float
    peak_vram_mb: float = 0.0
    metrics: dict | None = None


class ReconstructionBackend(ABC):
    @abstractmethod
    def is_available(self) -> bool:
        """Return True if required binaries/hardware are available."""

    @abstractmethod
    def reconstruct(self, session_dir: Path, max_image_size: int = 1024) -> ReconstructionResult:
        """Run 3D reconstruction on ingested views and export a metric .glb mesh."""
