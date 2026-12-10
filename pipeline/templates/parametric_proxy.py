"""Built-in License-Free Parametric Head & Ear Proxy (Phase 4)."""

from __future__ import annotations

import trimesh
from pipeline.templates.base import HeadEarTemplateInterface
from scripts.generate_synthetic_data import build_head_and_ears


class ParametricHeadEarProxy(HeadEarTemplateInterface):
    @property
    def template_name(self) -> str:
        return "parametric_proxy_v1"

    def generate_mesh(self, shape_params: dict | None = None) -> trimesh.Trimesh:
        mesh, _ = build_head_and_ears()
        if shape_params and "scale" in shape_params:
            mesh.apply_scale(float(shape_params["scale"]))
        return mesh

    def default_ear_landmarks(self) -> dict:
        _, anchors = build_head_and_ears()
        return anchors
