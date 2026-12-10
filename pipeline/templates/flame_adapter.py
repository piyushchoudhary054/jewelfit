"""Optional FLAME Template Adapter (Phase 4).

Automatically activates ONLY if the user has registered for FLAME and manually
placed `generic_model.pkl` inside `models/flame/`. Never downloads FLAME.
"""

from __future__ import annotations

from pathlib import Path
import trimesh

from pipeline.templates.base import HeadEarTemplateInterface
from pipeline.templates.gnm_adapter import GnmTemplateAdapter
from pipeline.templates.parametric_proxy import ParametricHeadEarProxy


class FlameTemplateAdapter(HeadEarTemplateInterface):
    def __init__(self, model_path: Path = Path("models/flame/generic_model.pkl")) -> None:
        self.model_path = model_path
        self._fallback = ParametricHeadEarProxy()

    @classmethod
    def is_installed(cls, model_path: Path = Path("models/flame/generic_model.pkl")) -> bool:
        return model_path.exists() and model_path.is_file()

    @property
    def template_name(self) -> str:
        return "flame_2020" if self.is_installed(self.model_path) else "parametric_proxy_fallback"

    def generate_mesh(self, shape_params: dict | None = None) -> trimesh.Trimesh:
        if not self.is_installed(self.model_path):
            return self._fallback.generate_mesh(shape_params)
        import pickle
        import numpy as np

        with open(self.model_path, "rb") as f:
            data = pickle.load(f, encoding="latin1")
        verts = np.asarray(data["v_template"], dtype=np.float64) * 1000.0  # m -> mm
        faces = np.asarray(data["f"], dtype=np.int64)
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    def default_ear_landmarks(self) -> dict:
        return self._fallback.default_ear_landmarks()


def get_active_template() -> HeadEarTemplateInterface:
    if GnmTemplateAdapter.is_installed():
        return GnmTemplateAdapter()
    if FlameTemplateAdapter.is_installed():
        return FlameTemplateAdapter()
    return ParametricHeadEarProxy()
