"""NumPy adapter for Google's GNM Head v3 model files."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import trimesh

from pipeline.landmarks.face_mesh import FACE_OVAL_INDICES
from pipeline.templates.base import HeadEarTemplateInterface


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
_MEDIAPIPE_68 = np.asarray(
    [
        234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379,
        365, 397, 70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 168, 6, 197,
        195, 5, 4, 1, 275, 440, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263,
        373, 380, 61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82,
        13, 312, 308, 317, 14, 87,
    ],
    dtype=np.int64,
)

# Verified against the official GNM v3.0 head model topology.
GNM_V3_EAR_VERTEX_INDICES = {
    "left": {
        "lobe_tip": 2485,
        "tragus": 2986,
        "helix_apex": 2930,
        "antihelix": 2998,
        "concha_center": 5026,
    },
    "right": {
        "lobe_tip": 8613,
        "tragus": 9114,
        "helix_apex": 9058,
        "antihelix": 9126,
        "concha_center": 11154,
    },
}
# Preserve the existing JewelFit anchor convention: x<0 is labeled "left".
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


def _points_inside_polygon(
    points: NDArray[np.float64],
    polygon: NDArray[np.float64],
) -> NDArray[np.bool_]:
    inside = np.zeros(len(points), dtype=bool)
    previous = polygon[-1]
    for current in polygon:
        crosses_y = (current[1] > points[:, 1]) != (previous[1] > points[:, 1])
        crossing_x = (
            (previous[0] - current[0])
            * (points[:, 1] - current[1])
            / (previous[1] - current[1] + np.finfo(np.float64).eps)
            + current[0]
        )
        inside ^= crosses_y & (points[:, 0] < crossing_x)
        previous = current
    return inside


def _remove_textured_face_region(
    mesh: trimesh.Trimesh,
    face_landmarks: NDArray[np.float64],
) -> None:
    triangles = np.asarray(mesh.vertices, dtype=np.float64)[mesh.faces]
    polygon = face_landmarks[np.asarray(FACE_OVAL_INDICES), :2]
    centers_inside = _points_inside_polygon(triangles[:, :, :2].mean(axis=1), polygon)
    vertices_inside = _points_inside_polygon(
        triangles[:, :, :2].reshape(-1, 2),
        polygon,
    ).reshape(-1, 3).any(axis=1)
    occluding = (triangles[:, :, 2].max(axis=1) > 10.0) & (
        centers_inside | vertices_inside
    )
    mesh.update_faces(~occluding)
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()


class GNMHeadAdapter(HeadEarTemplateInterface):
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

    @classmethod
    def is_installed(cls, model_path: Path = DEFAULT_MODEL_PATH) -> bool:
        return Path(model_path).is_file()

    @property
    def template_name(self) -> str:
        return "google_gnm_head_v3"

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
        targets = points[_MEDIAPIPE_68]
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

    def _fit_identity(
        self,
        target_model: NDArray[np.float64],
        matched_vertices: NDArray[np.int64],
        base_vertices: NDArray[np.float64],
        identity_basis: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        basis = identity_basis[:, matched_vertices, :]
        design = basis.transpose(1, 2, 0).reshape(-1, basis.shape[0])
        base = base_vertices[matched_vertices]
        residual = (target_model - base).reshape(-1)
        regularization = 0.35
        normal_matrix = design.T @ design
        normal_matrix.flat[:: len(normal_matrix) + 1] += regularization
        coefficients = np.linalg.solve(normal_matrix, design.T @ residual)
        return np.clip(coefficients, -3.0, 3.0)

    def _fit_to_face(
        self,
        points: NDArray[np.float64],
        initial_identity: NDArray[np.float64],
    ) -> tuple[
        NDArray[np.float64],
        float,
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        base = self._base_vertices()
        basis = self._identity_basis()
        face_mask = (self._group("skin_exterior") > 0.5) & (self._group("ears") < 0.5)
        face_vertex_indices = np.flatnonzero(face_mask)
        if len(face_vertex_indices) == 0:
            raise ValueError("GNM model has no skin vertices available for face fitting.")

        coefficients = initial_identity
        vertices = base + np.einsum("i,ivc->vc", coefficients, basis, optimize=True)
        for _ in range(2):
            scale, rotation, translation, matched, targets = self._face_alignment(
                points,
                vertices,
                face_vertex_indices,
            )
            target_model = _inverse_transform(targets, scale, rotation, translation)
            coefficients = self._fit_identity(
                target_model,
                matched,
                base,
                basis,
            )
            vertices = base + np.einsum(
                "i,ivc->vc",
                coefficients,
                basis,
                optimize=True,
            )

        scale, rotation, translation, _, _ = self._face_alignment(
            points,
            vertices,
            face_vertex_indices,
        )
        return vertices, scale, rotation, translation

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
        translation = np.asarray([0.0, 23.0, 0.0]) - eye_center * scale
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

        face_landmarks = shape_params.get("face_landmarks_xyz")
        if face_landmarks is not None:
            points = np.asarray(face_landmarks, dtype=np.float64)
            if points.shape != (478, 3) or not np.isfinite(points).all():
                raise ValueError("GNM face fitting requires 478 finite 3D landmarks.")
            vertices, scale, rotation, translation = self._fit_to_face(points, identity)
            vertices = scale * vertices @ rotation + translation
        else:
            vertices = self._base_vertices() + np.einsum(
                "i,ivc->vc",
                identity,
                self._identity_basis(),
                optimize=True,
            )
            scale, translation = self._canonical_transform(vertices)
            vertices = vertices * scale + translation

        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=self._faces(),
            process=False,
        )
        if face_landmarks is not None:
            _remove_textured_face_region(mesh, np.asarray(face_landmarks, dtype=np.float64))
        return mesh

    def default_ear_landmarks(self) -> dict:
        vertices = self._base_vertices()
        scale, translation = self._canonical_transform(vertices)
        faces = self._faces()
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
        result: dict[str, dict] = {}
        for side, gnm_side in _JEWELFIT_SIDE_TO_GNM.items():
            landmarks = GNM_V3_EAR_VERTEX_INDICES[gnm_side]
            side_sign = -1.0 if side == "left" else 1.0
            result[side] = {}
            for name, index in landmarks.items():
                normal = normals[index].copy()
                if normal[0] * side_sign < 0.0:
                    normal *= -1.0
                normal_length = float(np.linalg.norm(normal))
                if normal_length <= 1e-8:
                    raise ValueError(
                        f"GNM {side} {name} vertex has no valid surface normal."
                    )
                normal /= normal_length
                up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
                up -= np.dot(up, normal) * normal
                up_length = float(np.linalg.norm(up))
                if up_length <= 1e-8:
                    up = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
                    up -= np.dot(up, normal) * normal
                    up_length = float(np.linalg.norm(up))
                up /= up_length
                result[side][name] = {
                    "position_xyz": (vertices[index] * scale + translation).round(3).tolist(),
                    "normal_xyz": normal.round(5).tolist(),
                    "up_xyz": up.round(5).tolist(),
                }
        return result
