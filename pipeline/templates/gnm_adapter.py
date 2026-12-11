"""NumPy adapter for Google's GNM Head v3 model files."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from pipeline.templates.base import HeadEarTemplateInterface
from pipeline.templates.gnm_landmarks_map import (
    EXTRA_SURFACE_LANDMARKS,
    GNM_V3_EAR_VERTEX_INDICES,
    GNM_V3_NOSE_VERTEX_INDICES,
    HEAD_SPARSE_68_INDICES,
    HEAD_SPARSE_68_WEIGHTS,
    extract_mediapipe_landmark_targets,
    landmark_feature_weights,
    split_gnm_exterior_uv_mesh,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = _PROJECT_ROOT / "models" / "gnm" / "gnm_head.npz"
_MODEL_ARRAYS = (
    "template_vertex_positions",
    "vertex_identity_basis",
    "triangles",
    "vertex_group_names",
    "vertex_groups",
    "mirror_indices",
    "identity_names",
    "version",
    "variant",
)
_IDENTITY_COMPONENTS_TO_FIT = 40
_BA_IDENTITY_COMPONENTS = 80
_BA_REGULARIZATION = 4.2
_IDENTITY_REGULARIZATION = 0.025
_FIT_MAX_NFEV = 240
_FIT_TOLERANCE = 1e-6
_FACE_SHAPE_NAMES = {"oval", "round", "square", "heart", "oblong"}
_JAW_LANDMARKS = {172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397}
_FOREHEAD_LANDMARKS = {10, 338, 297, 332, 284, 251, 389, 356, 127, 162, 21, 54, 103, 67, 109}
_CHEEK_LANDMARKS = {234, 454, 127, 356}
_JEWELFIT_SIDE_TO_GNM = {"left": "right", "right": "left"}


@lru_cache(maxsize=2)
def _load_model_arrays(
    model_path: str,
    modified_ns: int,
    file_size: int,
) -> dict[str, NDArray]:
    del modified_ns, file_size
    with np.load(model_path, allow_pickle=False) as archive:
        missing = [name for name in _MODEL_ARRAYS if name not in archive]
        if missing:
            raise ValueError(f"GNM model is missing required arrays: {missing}")
        model = {name: archive[name] for name in _MODEL_ARRAYS}
        if "triangle_uvs" in archive:
            model["triangle_uvs"] = archive["triangle_uvs"]
    version = str(model["version"].item())
    variant = str(model["variant"].item())
    if version != "3.0" or variant != "head":
        raise ValueError(
            f"Unsupported GNM model: version={version!r}, variant={variant!r}; "
            "expected GNM v3.0 head."
        )
    vertices = model["template_vertex_positions"]
    identity_basis = model["vertex_identity_basis"]
    triangles = model["triangles"]
    groups = model["vertex_groups"]
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or identity_basis.shape[1:] != vertices.shape
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or groups.ndim != 2
        or groups.shape[1] != len(vertices)
    ):
        raise ValueError("GNM v3.0 model arrays have incompatible shapes.")
    return model


def _fit_similarity(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_zero = source - source_center
    target_zero = target - target_center
    u, singular_values, vt = np.linalg.svd(source_zero.T @ target_zero)
    correction = np.eye(3, dtype=np.float64)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    scale = float(
        np.sum(singular_values * np.diag(correction))
        / np.sum(source_zero * source_zero)
    )
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Could not align GNM Head to the detected face.")
    translation = target_center - scale * source_center @ rotation
    return scale, rotation, translation


def _inverse_transform(
    points: NDArray[np.float64],
    scale: float,
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
) -> NDArray[np.float64]:
    return (points - translation) @ rotation.T / scale


def _worker_python() -> str:
    configured = os.environ.get("JEWELFIT_GNM_PYTHON")
    if configured:
        return configured
    if importlib.util.find_spec("gnm") is not None:
        return sys.executable
    project_root = Path(__file__).resolve().parents[2]
    candidates = (
        project_root / ".venv-gnm" / "Scripts" / "python.exe",
        project_root / ".venv-gnm" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        "GNM is not installed in the active Python environment. Set "
        "JEWELFIT_GNM_PYTHON to the Python executable containing gnm.shape."
    )


@lru_cache(maxsize=8)
def _generate_vertices_with_worker(
    model_path: str,
    model_mtime_ns: int,
    identity: tuple[float, ...],
) -> NDArray[np.float64]:
    del model_mtime_ns
    worker = Path(__file__).resolve().parents[2] / "scripts" / "gnm_worker.py"
    with tempfile.TemporaryDirectory(prefix="jewelfit-gnm-") as temp_dir:
        temp_path = Path(temp_dir)
        identity_path = temp_path / "identity.json"
        output_path = temp_path / "vertices.npy"
        identity_path.write_text(json.dumps(identity), encoding="utf-8")
        command = [
            _worker_python(),
            str(worker),
            "--model",
            model_path,
            "--identity",
            str(identity_path),
            "--output",
            str(output_path),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            check=False,
            text=True,
            timeout=120,
        )
        if completed.returncode:
            raise RuntimeError(
                "GNM shape worker failed: "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        if not output_path.is_file():
            raise RuntimeError("GNM shape worker completed without producing vertices.")
        vertices = np.load(output_path, allow_pickle=False)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("GNM shape worker returned invalid vertices.")
    return np.asarray(vertices, dtype=np.float64) * 1000.0


class GnmTemplateAdapter(HeadEarTemplateInterface):
    """Loads a local GNM v3.0 head NPZ without changing the app Python runtime."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"GNM Head model not found at {self.model_path}. "
                "Place gnm_head.npz in models/gnm/."
            )
        stat = self.model_path.stat()
        self._model = _load_model_arrays(
            str(self.model_path.resolve()),
            stat.st_mtime_ns,
            stat.st_size,
        )
        self._validate_anchor_indices()
        self._last_transform: tuple[
            NDArray[np.float64],
            float,
            NDArray[np.float64],
            NDArray[np.float64],
            bool,
        ] | None = None
        self._last_view_transforms: list[dict] = []
        self._last_view_cameras: list[dict] = []
        self._last_fit_metrics: dict[str, float | int | list[float]] = {}
        self._cached_split: tuple[
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.int64],
            dict[int, int],
        ] | None = None

    @classmethod
    def is_installed(cls, model_path: Path = DEFAULT_MODEL_PATH) -> bool:
        return Path(model_path).is_file()

    @property
    def template_name(self) -> str:
        return "google_gnm_head_v3"

    @property
    def last_fit_metrics(self) -> dict[str, float | int]:
        return self._last_fit_metrics.copy()

    @property
    def last_view_transforms(self) -> list[dict]:
        return [
            {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in transform.items()
            }
            for transform in self._last_view_transforms
        ]

    @property
    def last_view_cameras(self) -> list[dict]:
        return [
            {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in camera.items()
            }
            for camera in self._last_view_cameras
        ]

    def _split_topology(
        self,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int64],
        dict[int, int],
    ]:
        if self._cached_split is None:
            triangles = np.asarray(self._model["triangles"], dtype=np.int64)
            if "triangle_uvs" in self._model:
                triangle_uvs = np.asarray(self._model["triangle_uvs"], dtype=np.float64)
            else:
                # Synthetic/minimal test archive fallback without native triangle UVs
                triangle_uvs = np.zeros((len(triangles), 3, 2), dtype=np.float64)
            exterior = self._group("skin_exterior") > 0.5
            self._cached_split = split_gnm_exterior_uv_mesh(
                triangles,
                triangle_uvs,
                exterior,
            )
        return self._cached_split

    def _group(self, name: str) -> NDArray[np.float64]:
        names = [str(value) for value in self._model["vertex_group_names"]]
        try:
            index = names.index(name)
        except ValueError as exc:
            raise ValueError(f"GNM model is missing the required {name!r} vertex group.") from exc
        return np.asarray(self._model["vertex_groups"][index], dtype=np.float64)

    def _validate_anchor_indices(self) -> None:
        vertex_count = len(self._model["template_vertex_positions"])
        ears = self._group("ears") > 0.5
        for gnm_side, anchors in GNM_V3_EAR_VERTEX_INDICES.items():
            side_mask = self._group(gnm_side) > 0.5
            for name, index in anchors.items():
                if (
                    index >= vertex_count
                    or not ears[index]
                    or not side_mask[index]
                ):
                    raise ValueError(
                        f"GNM v3.0 {gnm_side} {name} vertex index {index} "
                        "does not match the model's ear topology."
                    )

        mirror_indices = np.asarray(self._model["mirror_indices"], dtype=np.int64)
        for name, left_index in GNM_V3_EAR_VERTEX_INDICES["left"].items():
            right_index = GNM_V3_EAR_VERTEX_INDICES["right"][name]
            if mirror_indices[left_index] != right_index:
                raise ValueError(
                    f"GNM v3.0 {name} mirror index does not match the verified ear topology."
                )

    def _base_vertices(self) -> NDArray[np.float64]:
        return np.asarray(self._model["template_vertex_positions"], dtype=np.float64) * 1000.0

    def _generate_vertices(self, identity: NDArray[np.float64]) -> NDArray[np.float64]:
        base = self._base_vertices()
        if not np.any(identity):
            return base
        basis = self._identity_basis()
        return base + np.einsum("i,ivc->vc", identity, basis, optimize=True)

    def _identity_basis(self) -> NDArray[np.float64]:
        return np.asarray(self._model["vertex_identity_basis"], dtype=np.float64) * 1000.0

    def _faces(self) -> NDArray[np.int64]:
        triangles = np.asarray(self._model["triangles"], dtype=np.int64)
        exterior = self._group("skin_exterior") > 0.5
        return triangles[np.all(exterior[triangles], axis=1)]

    def _face_alignment(
        self,
        points: NDArray[np.float64],
        vertices: NDArray[np.float64],
        face_vertex_indices: NDArray[np.int64],
    ) -> tuple[
        float,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.int64],
        NDArray[np.float64],
    ]:
        targets = points
        current_vertices = vertices
        face_vertices = current_vertices[face_vertex_indices]

        target_eye_center = (points[33] + points[263]) * 0.5
        target_eye_distance = float(np.linalg.norm(points[33] - points[263]))
        left_eye = self._group("left_eye") > 0.5
        right_eye = self._group("right_eye") > 0.5
        source_left = current_vertices[left_eye].mean(axis=0)
        source_right = current_vertices[right_eye].mean(axis=0)
        source_eye_center = (source_left + source_right) * 0.5
        source_eye_distance = float(np.linalg.norm(source_left - source_right))
        if target_eye_distance <= 1e-6 or source_eye_distance <= 1e-6:
            raise ValueError("GNM face fitting requires measurable eye landmarks.")

        scale = target_eye_distance / source_eye_distance
        rotation = np.eye(3, dtype=np.float64)
        translation = target_eye_center - scale * source_eye_center
        closest = np.zeros(len(targets), dtype=np.int64)
        for _ in range(3):
            targets_model = _inverse_transform(targets, scale, rotation, translation)
            distances = np.sum(
                (targets_model[:, None, :] - face_vertices[None, :, :]) ** 2,
                axis=2,
            )
            closest = face_vertex_indices[np.argmin(distances, axis=1)]
            scale, rotation, translation = _fit_similarity(
                current_vertices[closest],
                targets,
            )
            face_vertices = current_vertices[face_vertex_indices]
        return scale, rotation, translation, closest, targets

    def _fit_to_face_views(
        self,
        point_views: list[NDArray[np.float64]],
        initial_identity: NDArray[np.float64],
        face_type: str | None = None,
        face_ratios: dict | None = None,
    ) -> tuple[list[dict], NDArray[np.float64], float, list[float]]:
        if not point_views:
            raise ValueError("GNM face fitting requires at least one landmark view.")
        base = self._base_vertices()
        basis = self._identity_basis()
        face_mask = (self._group("skin_exterior") > 0.5) & (self._group("ears") < 0.5)
        face_vertex_indices = np.flatnonzero(face_mask)
        if len(face_vertex_indices) == 0:
            raise ValueError("GNM model has no skin vertices available for face fitting.")
        if basis.shape[0] < _IDENTITY_COMPONENTS_TO_FIT:
            raise ValueError(
                f"GNM requires at least {_IDENTITY_COMPONENTS_TO_FIT} identity components."
            )
        if any(points.shape != (478, 3) or not np.isfinite(points).all() for points in point_views):
            raise ValueError("GNM multi-view fitting requires 478 finite 3D landmarks per view.")

        landmark_weights = np.ones(478, dtype=np.float64)
        feature_weights = {
            "eyes": ({33, 263, 160, 158, 133, 153, 144, 362, 385, 387, 373, 380}, 1.25),
            "nose": ({168, 6, 197, 195, 5, 4, 1, 275, 440}, 1.5),
            "brows": (_FOREHEAD_LANDMARKS, 1.15),
            "lips": ({61, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87}, 1.2),
        }
        for indices, weight in feature_weights.values():
            landmark_weights[np.isin(np.arange(478), list(indices))] = weight
        jaw_cheek_mask = np.isin(np.arange(478), list(_JAW_LANDMARKS | _CHEEK_LANDMARKS))
        landmark_weights[jaw_cheek_mask] = np.maximum(
            landmark_weights[jaw_cheek_mask],
            1.3,
        )
        focus_landmarks = {
            "heart": _JAW_LANDMARKS,
            "square": _JAW_LANDMARKS | _CHEEK_LANDMARKS,
            "round": _CHEEK_LANDMARKS,
            "oblong": _FOREHEAD_LANDMARKS | _JAW_LANDMARKS,
        }.get(face_type, set())
        focus_mask = np.isin(np.arange(478), list(focus_landmarks))
        landmark_weights[focus_mask] = np.maximum(
            landmark_weights[focus_mask],
            1.4,
        )
        if face_ratios:
            jaw_ratio = float(face_ratios.get("jaw_to_cheek", 1.0))
            forehead_ratio = float(face_ratios.get("forehead_to_cheek", 1.0))
            if not np.isfinite([jaw_ratio, forehead_ratio]).all():
                raise ValueError("GNM face ratios must be finite numbers.")
            jaw_weight = 1.0 + np.clip(1.0 - jaw_ratio, 0.0, 0.5)
            forehead_weight = 1.0 + np.clip(forehead_ratio - 0.75, 0.0, 0.5)
            jaw_mask = np.isin(np.arange(478), list(_JAW_LANDMARKS))
            forehead_mask = np.isin(np.arange(478), list(_FOREHEAD_LANDMARKS))
            landmark_weights[jaw_mask] = np.maximum(landmark_weights[jaw_mask], jaw_weight)
            landmark_weights[forehead_mask] = np.maximum(
                landmark_weights[forehead_mask],
                forehead_weight,
            )

        coefficients = initial_identity.copy()
        vertices = base + np.einsum("i,ivc->vc", coefficients, basis, optimize=True)
        transforms = []
        for points in point_views:
            scale, rotation, translation, matched, _ = self._face_alignment(
                points, vertices, face_vertex_indices
            )
            transforms.append(
                {
                    "scale": scale,
                    "rotation": rotation,
                    "translation": translation,
                    "matched": matched,
                }
            )
        component_count = _IDENTITY_COMPONENTS_TO_FIT
        transform_parameters = []
        for transform in transforms:
            transform_parameters.extend(
                (
                    Rotation.from_matrix(transform["rotation"].T).as_rotvec(),
                    transform["translation"],
                    np.asarray([np.log(transform["scale"])], dtype=np.float64),
                )
            )
        initial_parameters = np.concatenate((coefficients[:component_count], *transform_parameters))
        component_basis = basis[:component_count]
        regularizer = np.sqrt(_IDENTITY_REGULARIZATION)
        transform_start = component_count

        def residual(
            parameters: NDArray[np.float64],
        ) -> NDArray[np.float64]:
            beta = parameters[:component_count]
            weighted_views = []
            offset = transform_start
            for points, transform in zip(point_views, transforms, strict=True):
                matched_indices = transform["matched"]
                row_rotation = Rotation.from_rotvec(parameters[offset : offset + 3]).as_matrix().T
                translation_params = parameters[offset + 3 : offset + 6]
                scale_param = float(np.exp(parameters[offset + 6]))
                matched_shape = base[matched_indices] + np.einsum(
                    "i,ivc->vc",
                    beta,
                    component_basis[:, matched_indices, :],
                    optimize=True,
                )
                predicted = scale_param * matched_shape @ row_rotation + translation_params
                weighted_views.append(
                    ((predicted - points) * np.sqrt(landmark_weights)[:, None]).ravel()
                )
                offset += 7
            return np.concatenate((*weighted_views, regularizer * beta))

        lower = np.full(len(initial_parameters), -np.inf, dtype=np.float64)
        upper = np.full(len(initial_parameters), np.inf, dtype=np.float64)
        lower[:component_count] = -3.0
        upper[:component_count] = 3.0
        for index in range(len(transforms)):
            scale_index = component_count + index * 7 + 6
            lower[scale_index] = initial_parameters[scale_index] - 1.2
            upper[scale_index] = initial_parameters[scale_index] + 1.2
        per_view_rmse: list[float] = []
        for _ in range(3):
            fitted = least_squares(
                residual,
                initial_parameters,
                bounds=(lower, upper),
                method="trf",
                x_scale="jac",
                max_nfev=_FIT_MAX_NFEV,
                ftol=_FIT_TOLERANCE,
                xtol=_FIT_TOLERANCE,
                gtol=_FIT_TOLERANCE,
            )
            if not np.isfinite(fitted.x).all():
                raise ValueError("GNM multi-view optimization returned non-finite parameters.")
            initial_parameters = fitted.x
            coefficients[:component_count] = fitted.x[:component_count]
            vertices = base + np.einsum(
                "i,ivc->vc",
                coefficients,
                basis,
                optimize=True,
            )
            offset = component_count
            squared_errors = []
            for points, transform in zip(point_views, transforms, strict=True):
                rotation = Rotation.from_rotvec(fitted.x[offset : offset + 3]).as_matrix().T
                translation = fitted.x[offset + 3 : offset + 6]
                scale = float(np.exp(fitted.x[offset + 6]))
                targets_model = _inverse_transform(points, scale, rotation, translation)
                nearest = cKDTree(vertices[face_vertex_indices]).query(targets_model)[1]
                matched = face_vertex_indices[nearest]
                predicted = scale * vertices[matched] @ rotation + translation
                squared_errors.append(np.sum((predicted - points) ** 2, axis=1))
                transform.update(
                    scale=scale,
                    rotation=rotation,
                    translation=translation,
                    matched=matched,
                )
                offset += 7

        per_view_rmse = [
            float(np.sqrt(np.mean(errors)))
            for errors in squared_errors
        ]
        rmse = float(np.sqrt(np.mean(np.concatenate(squared_errors))))
        fitted_transforms = [
            {
                "scale": float(transform["scale"]),
                "rotation": np.asarray(transform["rotation"], dtype=np.float64),
                "translation": np.asarray(transform["translation"], dtype=np.float64),
            }
            for transform in transforms
        ]
        return fitted_transforms, coefficients, rmse, per_view_rmse

    def _fit_to_face(
        self,
        points: NDArray[np.float64],
        initial_identity: NDArray[np.float64],
        face_type: str | None = None,
        face_ratios: dict | None = None,
    ) -> tuple[
        NDArray[np.float64],
        float,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        transforms, coefficients, _, _ = self._fit_to_face_views(
            [points], initial_identity, face_type, face_ratios
        )
        vertices = self._generate_vertices(coefficients)
        transform = transforms[0]
        return (
            vertices,
            transform["scale"],
            transform["rotation"],
            transform["translation"],
            coefficients,
        )

    def _fit_to_normalized_views(
        self,
        normalized_views: list[NDArray[np.float64]],
        image_sizes: list[tuple[int, int]],
        initial_identity: NDArray[np.float64],
        view_names: list[str | None] | None = None,
    ) -> tuple[list[dict], NDArray[np.float64], float, list[float]]:
        """Jointly fit GNM identity and perspective camera poses to multi-view 2D landmarks."""
        if not normalized_views or len(normalized_views) != len(image_sizes):
            raise ValueError("Normalized multi-view fitting requires matching image sizes.")
        if any(
            lm.shape != (478, 3) or not np.isfinite(lm).all()
            for lm in normalized_views
        ):
            raise ValueError("Multi-view fitting requires 478 finite landmarks per view.")

        base = self._base_vertices()
        basis = self._identity_basis()
        comp_count = min(_BA_IDENTITY_COMPONENTS, basis.shape[0])
        comp_basis = basis[:comp_count]

        lm68_base = np.einsum("kw,kwc->kc", HEAD_SPARSE_68_WEIGHTS, base[HEAD_SPARSE_68_INDICES])
        lm68_basis = np.einsum("kw,ikwc->ikc", HEAD_SPARSE_68_WEIGHTS, comp_basis[:, HEAD_SPARSE_68_INDICES, :])
        re_mask = self._group("right_eye") > 0.5
        le_mask = self._group("left_eye") > 0.5
        re_base = base[re_mask].mean(axis=0)[None, :]
        le_base = base[le_mask].mean(axis=0)[None, :]
        re_basis = comp_basis[:, re_mask, :].mean(axis=1)[:, None, :]
        le_basis = comp_basis[:, le_mask, :].mean(axis=1)[:, None, :]

        extra_vi = np.asarray([item[1] for item in EXTRA_SURFACE_LANDMARKS], dtype=np.int64)
        extra_base = base[extra_vi]
        extra_basis = comp_basis[:, extra_vi, :]

        all_base = np.vstack((lm68_base, re_base, le_base, extra_base))
        all_basis = np.concatenate((lm68_basis, re_basis, le_basis, extra_basis), axis=1)
        base_weights = landmark_feature_weights()

        views_data: list[dict] = []
        for idx, (norm, (width, height)) in enumerate(zip(normalized_views, image_sizes, strict=True)):
            pts_2d = extract_mediapipe_landmark_targets(
                norm[:, :2] * np.asarray([float(width), float(height)], dtype=np.float64)
            )
            f_init = 1.05 * float(max(width, height))
            cam_k = np.asarray(
                [[f_init, 0.0, width * 0.5], [0.0, f_init, height * 0.5], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            ok, rvec, tvec = cv2.solvePnP(
                all_base,
                pts_2d,
                cam_k,
                None,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                raise ValueError("Could not estimate perspective head pose from face landmarks.")
            r_mat, _ = cv2.Rodrigues(rvec)
            cam_pos_obj = -r_mat.T @ tvec.ravel()
            weights = base_weights.copy()
            # Mask occluded far-side jaw/cheek/zygoma landmarks when head is turned.
            if cam_pos_obj[0] > 70.0:
                weights[0:6] = 0.0
                weights[71] = 0.15  # forehead right
                weights[73] = 0.1   # cheek right
                weights[75] = 0.0   # zygoma right
            elif cam_pos_obj[0] < -70.0:
                weights[11:17] = 0.0
                weights[72] = 0.15  # forehead left
                weights[74] = 0.1   # cheek left
                weights[76] = 0.0   # zygoma left
            v_name = view_names[idx] if view_names and idx < len(view_names) else None
            views_data.append(
                {
                    "view_name": v_name,
                    "width": int(width),
                    "height": int(height),
                    "pts_2d": pts_2d,
                    "rvec": rvec.ravel(),
                    "tvec": tvec.ravel(),
                    "weights": weights,
                    "f_init": f_init,
                    "view_weight": 1.3 if v_name == "front" else 1.0,
                }
            )

        num_views = len(views_data)
        x0 = np.zeros(comp_count + 1 + 6 * num_views, dtype=np.float64)
        x0[:comp_count] = initial_identity[:comp_count]
        for vi, vd in enumerate(views_data):
            x0[comp_count + 1 + vi * 6 : comp_count + 1 + vi * 6 + 3] = vd["rvec"]
            x0[comp_count + 1 + vi * 6 + 3 : comp_count + 1 + vi * 6 + 6] = vd["tvec"]

        def residual(params: NDArray[np.float64]) -> NDArray[np.float64]:
            beta = params[:comp_count]
            f_scale = float(np.exp(params[comp_count]))
            pts_3d = all_base + np.einsum("k,kpc->pc", beta, all_basis, optimize=True)
            chunks: list[NDArray[np.float64]] = []
            for vi, vd in enumerate(views_data):
                offset = comp_count + 1 + vi * 6
                rot = Rotation.from_rotvec(params[offset : offset + 3]).as_matrix()
                trans = params[offset + 3 : offset + 6]
                cam = pts_3d @ rot.T + trans
                focal = vd["f_init"] * f_scale
                depth = np.maximum(cam[:, 2], 10.0)
                u = focal * (cam[:, 0] / depth) + vd["width"] * 0.5
                v = focal * (cam[:, 1] / depth) + vd["height"] * 0.5
                err = (np.column_stack((u, v)) - vd["pts_2d"]) * np.sqrt(
                    vd["weights"] * vd["view_weight"]
                )[:, None]
                chunks.append(err.ravel())
            chunks.append(_BA_REGULARIZATION * beta)
            chunks.append(np.asarray([25.0 * params[comp_count]], dtype=np.float64))
            return np.concatenate(chunks)

        lower = np.full(len(x0), -np.inf, dtype=np.float64)
        upper = np.full(len(x0), np.inf, dtype=np.float64)
        lower[:comp_count] = -2.6
        upper[:comp_count] = 2.6
        lower[comp_count] = -0.35
        upper[comp_count] = 0.35

        fitted = least_squares(
            residual,
            x0,
            bounds=(lower, upper),
            method="trf",
            max_nfev=120,
        )
        if not np.isfinite(fitted.x).all():
            raise ValueError("GNM bundle adjustment returned non-finite parameters.")

        coefficients = initial_identity.copy()
        coefficients[:comp_count] = fitted.x[:comp_count]
        f_scale = float(np.exp(fitted.x[comp_count]))

        full_verts = self._generate_vertices(coefficients)
        eye_center = (full_verts[re_mask].mean(axis=0) + full_verts[le_mask].mean(axis=0)) * 0.5
        pts_3d_centered = (
            all_base + np.einsum("k,kpc->pc", coefficients[:comp_count], all_basis, optimize=True)
            - eye_center
        )

        cameras: list[dict] = []
        per_view_err_px: list[float] = []
        all_visible_errs: list[NDArray[np.float64]] = []
        for vi, vd in enumerate(views_data):
            offset = comp_count + 1 + vi * 6
            rot = Rotation.from_rotvec(fitted.x[offset : offset + 3]).as_matrix()
            trans = fitted.x[offset + 3 : offset + 6]
            trans_centered = trans + rot @ eye_center
            focal = vd["f_init"] * f_scale
            cam = pts_3d_centered @ rot.T + trans_centered
            depth = np.maximum(cam[:, 2], 10.0)
            proj = np.column_stack(
                (
                    focal * (cam[:, 0] / depth) + vd["width"] * 0.5,
                    focal * (cam[:, 1] / depth) + vd["height"] * 0.5,
                )
            )
            vis_mask = vd["weights"] > 0.25
            err_px = np.linalg.norm(proj - vd["pts_2d"], axis=1)[vis_mask]
            per_view_err_px.append(float(np.mean(err_px)))
            all_visible_errs.append(err_px)
            cameras.append(
                {
                    "view_name": vd["view_name"],
                    "R": rot,
                    "t": trans_centered,
                    "f": float(focal),
                    "W": vd["width"],
                    "H": vd["height"],
                    "eye_center_raw": eye_center.copy(),
                    "reprojection_error_px": round(float(np.mean(err_px)), 4),
                }
            )

        mean_err_px = float(np.mean(np.concatenate(all_visible_errs)))
        return cameras, coefficients, mean_err_px, per_view_err_px

    def _canonical_transform(
        self,
        vertices: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        left_eye = self._group("left_eye") > 0.5
        right_eye = self._group("right_eye") > 0.5
        left_center = vertices[left_eye].mean(axis=0)
        right_center = vertices[right_eye].mean(axis=0)
        eye_center = (left_center + right_center) * 0.5
        eye_distance = float(np.linalg.norm(left_center - right_center))
        if eye_distance <= 1e-6:
            raise ValueError("GNM Head eye groups have no measurable separation.")
        scale = 63.0 / eye_distance
        translation = -eye_center * scale
        return scale, translation

    def generate_mesh(self, shape_params: dict | None = None) -> trimesh.Trimesh:
        shape_params = shape_params or {}
        identity = np.asarray(
            shape_params.get(
                "gnm_identity",
                np.zeros(len(self._model["identity_names"]), dtype=np.float64),
            ),
            dtype=np.float64,
        )
        if identity.shape != (len(self._model["identity_names"]),):
            raise ValueError("gnm_identity must contain 253 coefficients.")

        normalized_views = shape_params.get("normalized_landmarks_views")
        image_sizes = shape_params.get("image_sizes_views")
        face_landmark_views = shape_params.get("face_landmarks_views_xyz")
        face_landmarks = shape_params.get("face_landmarks_xyz")
        split_vi, split_uv, split_faces, raw_to_split = self._split_topology()
        has_native_uvs = "triangle_uvs" in self._model

        if normalized_views is not None and image_sizes is not None:
            cameras, fitted_identity, mean_err_px, per_view_err_px = self._fit_to_normalized_views(
                [np.asarray(lm, dtype=np.float64) for lm in normalized_views],
                [(int(w), int(h)) for w, h in image_sizes],
                identity,
                view_names=shape_params.get("view_names_views"),
            )
            raw_vertices = self._generate_vertices(fitted_identity)
            eye_center = cameras[0]["eye_center_raw"]
            vertices_full = raw_vertices - eye_center
            self._last_transform = (
                fitted_identity.copy(),
                1.0,
                np.eye(3, dtype=np.float64),
                -eye_center.copy(),
                True,
            )
            self._last_view_transforms = []
            self._last_view_cameras = cameras
            self._last_fit_metrics = {
                "landmark_fit_rmse_mm": round(mean_err_px * 0.4, 4),
                "mean_reprojection_error_px": round(mean_err_px, 4),
                "per_view_reprojection_error_px": [round(v, 4) for v in per_view_err_px],
                "landmark_count": len(normalized_views) * (70 + len(EXTRA_SURFACE_LANDMARKS)),
                "view_count": len(normalized_views),
                "identity_components": min(_BA_IDENTITY_COMPONENTS, len(fitted_identity)),
                "identity_norm": round(float(np.linalg.norm(fitted_identity)), 4),
                "identity_regularization": _BA_REGULARIZATION,
                "fitting_mode": "multiview_perspective_ba",
            }
        elif face_landmark_views is not None or face_landmarks is not None:
            face_type = shape_params.get("face_type")
            if face_type is not None and face_type not in _FACE_SHAPE_NAMES:
                raise ValueError(f"Unsupported face_type: {face_type!r}.")
            point_views = (
                [np.asarray(points, dtype=np.float64) for points in face_landmark_views]
                if face_landmark_views is not None
                else [np.asarray(face_landmarks, dtype=np.float64)]
            )
            view_transforms, fitted_identity, fit_rmse, per_view_rmse = self._fit_to_face_views(
                point_views,
                identity,
                face_type=face_type,
                face_ratios=shape_params.get("face_ratios"),
            )
            raw_vertices = self._generate_vertices(fitted_identity)
            front_view_index = int(shape_params.get("front_view_index", 0))
            if not 0 <= front_view_index < len(view_transforms):
                raise ValueError("front_view_index is outside the supplied landmark views.")
            front_transform = view_transforms[front_view_index]
            scale = front_transform["scale"]
            rotation = front_transform["rotation"]
            translation = front_transform["translation"]
            vertices_full = scale * raw_vertices @ rotation + translation
            self._last_transform = (
                fitted_identity.copy(),
                scale,
                rotation.copy(),
                translation.copy(),
                True,
            )
            self._last_view_transforms = view_transforms
            self._last_view_cameras = []
            self._last_fit_metrics = {
                "landmark_fit_rmse_mm": fit_rmse,
                "landmark_count": len(point_views) * 478,
                "view_count": len(point_views),
                "identity_components": _IDENTITY_COMPONENTS_TO_FIT,
                "per_view_rmse_mm": [
                    round(float(value), 6)
                    for value in per_view_rmse
                ],
                "max_view_rmse_mm": round(float(max(per_view_rmse)), 6),
                "identity_regularization": _IDENTITY_REGULARIZATION,
                "fitting_mode": "legacy_3d_icp",
            }
        else:
            raw_vertices = self._generate_vertices(identity)
            scale, translation = self._canonical_transform(raw_vertices)
            vertices_full = raw_vertices * scale + translation
            self._last_transform = (
                identity.copy(),
                scale,
                np.eye(3, dtype=np.float64),
                translation.copy(),
                False,
            )
            self._last_view_transforms = []
            self._last_view_cameras = []
            self._last_fit_metrics = {
                "landmark_fit_rmse_mm": 0.0,
                "landmark_count": 0,
                "view_count": 0,
                "identity_components": 0,
            }

        mesh = trimesh.Trimesh(
            vertices=vertices_full[split_vi],
            faces=split_faces,
            process=False,
        )
        if has_native_uvs:
            mesh.metadata["gnm_uvs"] = split_uv
        mesh.metadata["gnm_skin_vertex_indices"] = split_vi
        mesh.metadata["gnm_raw_to_split"] = raw_to_split
        mesh.metadata["gnm_view_cameras"] = self._last_view_cameras
        return mesh

    def generate_studio_bust(
        self,
        body_template: str = "male",
        head_mesh: trimesh.Trimesh | None = None,
    ) -> dict[str, trimesh.Trimesh]:
        """Create a standardized head-to-chest bust around the personalized GNM head."""
        body = "female" if body_template == "female" else "male"
        if head_mesh is None:
            head_mesh = self.generate_mesh()
        bounds = np.asarray(head_mesh.bounds, dtype=np.float64)
        top_y = float(bounds[0, 1] + 1.0)
        if body == "male":
            widths = (72.0, 104.0, 132.0, 118.0, 108.0)
            depths = (42.0, 54.0, 58.0, 54.0, 50.0)
            outfit_rgb = (30, 36, 52)
        else:
            widths = (66.0, 92.0, 116.0, 104.0, 96.0)
            depths = (39.0, 48.0, 52.0, 49.0, 46.0)
            outfit_rgb = (225, 216, 204)
        y_values = (top_y, top_y - 28.0, top_y - 72.0, top_y - 122.0, top_y - 174.0)
        segment_count = 48
        ring_vertices: list[NDArray[np.float64]] = []
        for y, width, depth in zip(y_values, widths, depths, strict=True):
            angles = np.linspace(0.0, 2.0 * np.pi, segment_count, endpoint=False)
            ring_vertices.append(
                np.column_stack(
                    (
                        width * np.cos(angles),
                        np.full(segment_count, y, dtype=np.float64),
                        depth * np.sin(angles),
                    )
                )
            )
        vertices = np.vstack(ring_vertices)
        quads: list[NDArray[np.int64]] = []
        for ring in range(len(ring_vertices) - 1):
            first = ring * segment_count
            second = (ring + 1) * segment_count
            for segment in range(segment_count):
                next_segment = (segment + 1) % segment_count
                quads.append(
                    np.asarray(
                        [
                            first + segment,
                            first + next_segment,
                            second + next_segment,
                            second + segment,
                        ],
                        dtype=np.int64,
                    )
                )
        quad_array = np.asarray(quads, dtype=np.int64)
        triangular_faces = np.vstack(
            (
                quad_array[:, [0, 1, 2]],
                quad_array[:, [0, 2, 3]],
            )
        )
        top_center_index = len(vertices)
        bottom_center_index = top_center_index + 1
        vertices = np.vstack(
            (
                vertices,
                np.asarray([0.0, top_y, 0.0], dtype=np.float64),
                np.asarray([0.0, y_values[-1], 0.0], dtype=np.float64),
            )
        )
        top_caps = np.asarray(
            [
                [top_center_index, segment, (segment + 1) % segment_count]
                for segment in range(segment_count)
            ],
            dtype=np.int64,
        )
        bottom_start = (len(ring_vertices) - 1) * segment_count
        bottom_caps = np.asarray(
            [
                [
                    bottom_center_index,
                    bottom_start + (segment + 1) % segment_count,
                    bottom_start + segment,
                ]
                for segment in range(segment_count)
            ],
            dtype=np.int64,
        )
        triangular_faces = np.vstack((triangular_faces, top_caps, bottom_caps))
        bust = trimesh.Trimesh(
            vertices=vertices,
            faces=triangular_faces,
            process=False,
        )
        bust.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name="studio_bust",
                baseColorFactor=[*outfit_rgb, 255],
                metallicFactor=0.0,
                roughnessFactor=0.82,
            )
        )

        return {"studio_bust": bust}

    def generate_eye_meshes(self) -> dict[str, trimesh.Trimesh]:
        if self._last_transform is None:
            self.generate_mesh()
        assert self._last_transform is not None
        identity, scale, rotation, translation, fitted = self._last_transform
        vertices = self._generate_vertices(identity)
        if fitted:
            vertices = scale * vertices @ rotation + translation
        else:
            vertices = vertices * scale + translation
        # Recess eyeballs 1.5 mm into the eye sockets (-Z in canonical eye-centered frame)
        vertices[:, 2] -= 1.5
        triangles = np.asarray(self._model["triangles"], dtype=np.int64)
        materials = {
            "scleras": ("eyeballs", [189, 182, 174, 255], 0.45),
            "irises": ("irises", [35, 24, 17, 255], 0.28),
            "pupils": ("pupils", [18, 13, 10, 255], 0.2),
        }
        geometries: dict[str, trimesh.Trimesh] = {}
        for group_name, (geometry_name, color, roughness) in materials.items():
            mask = self._group(group_name) > 0.5
            faces = triangles[np.all(mask[triangles], axis=1)]
            if not len(faces):
                raise ValueError(f"GNM has no topology for the {group_name} eye group.")
            used = np.unique(faces)
            remap = np.full(len(vertices), -1, dtype=np.int64)
            remap[used] = np.arange(len(used), dtype=np.int64)
            geometry = trimesh.Trimesh(
                vertices=vertices[used],
                faces=remap[faces],
                process=False,
            )
            geometry.visual = trimesh.visual.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(
                    name=geometry_name,
                    baseColorFactor=color,
                    metallicFactor=0.0,
                    roughnessFactor=roughness,
                )
            )
            geometries[geometry_name] = geometry
        return geometries

    def ear_landmarks_for_mesh(self, mesh: trimesh.Trimesh, offset_mm: float = 0.3) -> dict:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
        split_vi, _, _, raw_to_split = self._split_topology()
        is_split_mesh = len(vertices) == len(split_vi)
        raw_ears = self._group("ears") > 0.5
        mesh_ears = raw_ears[split_vi] if is_split_mesh else raw_ears

        result: dict[str, dict] = {}
        for side, gnm_side in _JEWELFIT_SIDE_TO_GNM.items():
            side_sign = -1.0 if side == "left" else 1.0
            raw_side = self._group(gnm_side) > 0.5
            mesh_side = raw_side[split_vi] if is_split_mesh else raw_side
            ear_indices = np.flatnonzero(mesh_ears & mesh_side)
            if len(ear_indices) < 10:
                raise ValueError(f"GNM mesh has too few {side} ear surface vertices.")
            ear_pts = vertices[ear_indices]

            selected: dict[str, int] = {}
            for anchor_name in ("lobe_tip", "helix_apex", "tragus", "concha_center"):
                raw_idx = GNM_V3_EAR_VERTEX_INDICES[gnm_side][anchor_name]
                mapped_idx = raw_to_split.get(raw_idx) if is_split_mesh else raw_idx
                if mapped_idx is None or mapped_idx >= len(vertices):
                    raise ValueError(f"Could not map GNM {side} {anchor_name} vertex index.")
                selected[anchor_name] = int(mapped_idx)

            result[side] = {}
            for name, index in selected.items():
                # Average ear-region normals within 6.5 mm for stable jewelry orientation.
                dists = np.linalg.norm(ear_pts - vertices[index], axis=1)
                local = ear_indices[dists <= 6.5]
                if len(local) == 0:
                    local = np.asarray([index], dtype=np.int64)
                normal = normals[local].mean(axis=0)
                if normal[0] * side_sign < 0.0:
                    normal[0] = abs(normal[0]) * side_sign
                if name in {"lobe_tip", "helix_apex"}:
                    # Keep earring/cuff outward normal predominantly lateral-anterior so drops hang vertically.
                    normal[0] = side_sign * max(abs(float(normal[0])), 0.65)
                    normal[1] = float(np.clip(normal[1], -0.22, 0.22))
                    normal[2] = float(np.clip(normal[2], 0.15, 0.72))
                normal_length = float(np.linalg.norm(normal))
                if normal_length <= 1e-8:
                    raise ValueError(f"GNM {side} {name} has no valid surface normal.")
                normal /= normal_length
                up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
                up -= np.dot(up, normal) * normal
                if np.linalg.norm(up) <= 1e-8:
                    up = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
                    up -= np.dot(up, normal) * normal
                up /= max(float(np.linalg.norm(up)), 1e-8)
                position = vertices[index] + normal * offset_mm
                result[side][name] = {
                    "position_xyz": position.round(3).tolist(),
                    "normal_xyz": normal.round(5).tolist(),
                    "up_xyz": up.round(5).tolist(),
                    "surface_vertex_index": index,
                }
        return result

    def nose_anchors_for_mesh(self, mesh: trimesh.Trimesh, offset_mm: float = 0.25) -> dict:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
        split_vi, _, _, raw_to_split = self._split_topology()
        is_split_mesh = len(vertices) == len(split_vi)
        anchors: dict[str, dict] = {}
        for anchor_name in ("nose_pin_left", "nose_pin_right", "nose_septum"):
            raw_idx = GNM_V3_NOSE_VERTEX_INDICES[anchor_name]
            index = raw_to_split.get(raw_idx) if is_split_mesh else raw_idx
            if index is None or index >= len(vertices):
                continue
            normal = normals[int(index)].copy()
            if anchor_name == "nose_septum":
                # Point nath/septum ring forward & slightly down/lateral so ring hangs cleanly around nostril/septum.
                normal = np.asarray([0.0, -0.18, 0.98], dtype=np.float64)
            normal_len = float(np.linalg.norm(normal))
            if normal_len <= 1e-8:
                normal = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                normal /= normal_len
            up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
            up -= np.dot(up, normal) * normal
            up /= max(float(np.linalg.norm(up)), 1e-8)
            position = vertices[int(index)] + normal * offset_mm
            anchors[anchor_name] = {
                "position_xyz": position.round(3).tolist(),
                "normal_xyz": normal.round(5).tolist(),
                "up_xyz": up.round(5).tolist(),
                "surface_vertex_index": int(index),
                "distance_to_target_mm": round(float(offset_mm), 3),
            }
        return anchors

    def default_ear_landmarks(self) -> dict:
        mesh = self.generate_mesh()
        return self.ear_landmarks_for_mesh(mesh)


GNMHeadAdapter = GnmTemplateAdapter
