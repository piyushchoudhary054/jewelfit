"""Template-Agnostic Head/Ear Interface (Phase 4).

Decouples JewelFit from FLAME so the pipeline runs end-to-end with a
license-free parametric proxy and seamlessly upgrades if the user manually
places FLAME files in `models/flame/`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import trimesh


class HeadEarTemplateInterface(ABC):
    @property
    @abstractmethod
    def template_name(self) -> str:
        """Identifier of the active mesh template."""

    @abstractmethod
    def generate_mesh(self, shape_params: dict | None = None) -> trimesh.Trimesh:
        """Generate a metric-scaled (mm) head + left/right ear mesh."""

    @abstractmethod
    def default_ear_landmarks(self) -> dict:
        """Return canonical 3D ear landmark coordinates in template space (mm)."""
