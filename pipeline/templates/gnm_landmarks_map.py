"""Verified GNM v3.0 landmark barycentric mappings, UV seam-splitting, and anatomical indices."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# Official GNM v3.0 HEAD_SPARSE_68 barycentric triangle vertices & weights (Apache-2.0).
HEAD_SPARSE_68_INDICES = np.asarray(
    [
        [8777, 8841, 11165], [9838, 9835, 9836], [10085, 10084, 9845], [8738, 8736, 8737],
        [6846, 6849, 8028], [10087, 10090, 9996], [9986, 9984, 9982], [9747, 9754, 9740],
        [9975, 12257, 12258], [3612, 3626, 3619], [3854, 3856, 3858], [3868, 3962, 3959],
        [1900, 721, 718], [2609, 2608, 2610], [3717, 3956, 3957], [3708, 3707, 3710],
        [5037, 2713, 2649], [7635, 7636, 7458], [7578, 7575, 7574], [7093, 7090, 7671],
        [7572, 7566, 7565], [7111, 7108, 7640], [1512, 980, 983], [1437, 1438, 1444],
        [1543, 962, 965], [1446, 1447, 1450], [1330, 1508, 1507], [12319, 9970, 9971],
        [12329, 6766, 6764], [12310, 10070, 10052], [12287, 12296, 10055], [10105, 10106, 9931],
        [9478, 10221, 10225], [12297, 12298, 10219], [3350, 3354, 4097], [3803, 3978, 3977],
        [7426, 7425, 6708], [7288, 7289, 7290], [7164, 7165, 7404], [11028, 11027, 6758],
        [6736, 6739, 7181], [6722, 7307, 7308], [630, 4899, 4900], [1276, 1037, 1036],
        [1162, 1161, 1160], [580, 1297, 1298], [1180, 1179, 594], [1053, 611, 608],
        [10683, 10653, 10652], [10720, 10719, 10673], [10732, 10731, 10672], [10711, 12276, 12279],
        [4544, 4603, 4604], [4545, 4591, 4592], [4524, 4525, 4555], [4685, 4598, 4599],
        [4691, 4593, 4594], [10702, 12270, 12284], [10722, 10721, 10819], [10727, 10726, 10813],
        [11285, 11286, 10694], [10805, 10806, 10801], [10709, 12285, 12272], [4673, 4678, 4677],
        [4566, 5158, 5157], [4689, 4690, 4687], [12271, 10704, 10703], [10815, 10818, 10817],
    ],
    dtype=np.int64,
)

HEAD_SPARSE_68_WEIGHTS = np.asarray(
    [
        [0.068, 0.079, 0.853], [0.151, 0.045, 0.804], [0.084, 0.057, 0.859], [0.084, 0.158, 0.758],
        [0.866, 0.102, 0.031], [0.099, 0.828, 0.074], [0.037, 0.216, 0.746], [0.146, 0.407, 0.447],
        [0.156, 0.138, 0.706], [0.447, 0.407, 0.146], [0.746, 0.216, 0.037], [0.074, 0.828, 0.099],
        [0.031, 0.102, 0.866], [0.758, 0.158, 0.084], [0.859, 0.057, 0.084], [0.804, 0.045, 0.151],
        [0.853, 0.079, 0.068], [0.443, 0.143, 0.414], [0.141, 0.065, 0.794], [0.226, 0.351, 0.423],
        [0.053, 0.041, 0.907], [0.004, 0.996, 0.0], [0.0, 0.996, 0.004], [0.907, 0.041, 0.053],
        [0.423, 0.351, 0.226], [0.794, 0.065, 0.141], [0.414, 0.143, 0.443], [0.995, 0.005, 0.0],
        [0.995, 0.004, 0.0], [0.996, 0.003, 0.0], [0.0, 0.997, 0.003], [0.995, 0.003, 0.002],
        [0.126, 0.355, 0.519], [0.0, 0.998, 0.002], [0.17, 0.588, 0.242], [0.002, 0.003, 0.995],
        [0.992, 0.002, 0.006], [0.996, 0.002, 0.003], [0.004, 0.001, 0.995], [0.008, 0.974, 0.017],
        [0.005, 0.988, 0.008], [0.002, 0.994, 0.004], [0.017, 0.974, 0.008], [0.995, 0.001, 0.004],
        [0.003, 0.002, 0.996], [0.006, 0.002, 0.992], [0.004, 0.994, 0.002], [0.008, 0.988, 0.005],
        [0.409, 0.584, 0.006], [0.0, 0.996, 0.004], [0.0, 0.997, 0.003], [0.002, 0.998, 0.0],
        [0.003, 0.997, 0.0], [0.004, 0.996, 0.0], [0.006, 0.584, 0.409], [0.003, 0.001, 0.996],
        [0.002, 0.995, 0.002], [0.0, 1.0, 0.0], [0.002, 0.995, 0.002], [0.996, 0.001, 0.003],
        [0.558, 0.312, 0.129], [0.997, 0.002, 0.0], [0.003, 0.997, 0.0], [0.0, 0.002, 0.997],
        [0.129, 0.312, 0.558], [0.998, 0.001, 0.001], [0.996, 0.004, 0.0], [0.001, 0.001, 0.998],
    ],
    dtype=np.float64,
)

# Verified anatomical vertex indices on GNM v3.0 head topology (17,821 vertices).
# Note: in GNM coordinates, +X is subject's anatomical left (JewelFit's "right" side),
# and -X is subject's anatomical right (JewelFit's "left" side).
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

# Verified nose piercing & septum vertices (JewelFit convention: x<0 is "left", x>0 is "right").
GNM_V3_NOSE_VERTEX_INDICES = {
    "nose_pin_left": 8107,
    "nose_pin_right": 1979,
    "nose_septum": 12286,
    "nose_tip": 12296,
}

# Mapping from GNM HEAD_SPARSE_68 indices -> MediaPipe 478 landmark indices (or pairs to average).
# Pairs average upper/lower eyebrow edges or adjacent lip points for exact anatomical alignment.
_SPARSE_68_MEDIAPIPE_SPEC: tuple[int | tuple[int, int], ...] = (
    # 0..16 jaw (17 pts)
    234, 93, 132, 58, 172, 136, 150, 176, 152, 400, 379, 365, 397, 288, 361, 323, 454,
    # 17..21 subject right brow ridge (upper/lower midpoint)
    (70, 46), (63, 53), (105, 52), (66, 65), (107, 55),
    # 22..26 subject left brow ridge (upper/lower midpoint)
    (336, 285), (296, 295), (334, 282), (293, 283), (300, 276),
    # 27..30 nose bridge (glabella/nasion -> tip)
    8, 6, 195, 4,
    # 31..35 nose base (ala -> subnasale -> ala)
    98, 97, 2, 326, 327,
    # 36..41 subject right eye
    33, 160, 158, 133, 153, 144,
    # 42..47 subject left eye
    362, 385, 387, 263, 373, 380,
    # 48..59 outer lips
    61, 39, 37, 0, 267, 269, 291, 321, 314, 17, 84, 91,
    # 60..67 inner lips
    78, 81, 13, 311, 308, 402, 14, 178,
)

# Additional symmetric facial vertices (forehead, cheeks, zygoma) verified on GNM v3.0.
EXTRA_SURFACE_LANDMARKS: tuple[tuple[int, int, float], ...] = (
    # (mediapipe_idx, gnm_vertex_idx, weight)
    (10, 12352, 1.05),    # forehead top center
    (109, 8145, 0.95),    # forehead right-mid
    (338, 2017, 0.95),    # forehead left-mid
    (50, 6817, 1.1),      # cheek right
    (280, 689, 1.1),      # cheek left
    (123, 10008, 0.9),    # zygoma right
    (352, 3880, 0.9),     # zygoma left
)


def extract_mediapipe_landmark_targets(
    coords: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Extract 68 iBUG + 2 iris + 7 forehead/cheek/zygoma targets (77 total) from MediaPipe 478."""
    points: list[NDArray[np.float64]] = []
    for spec in _SPARSE_68_MEDIAPIPE_SPEC:
        if isinstance(spec, tuple):
            points.append(0.5 * (coords[spec[0]] + coords[spec[1]]))
        else:
            points.append(coords[spec])
    points.append(coords[468])  # right iris
    points.append(coords[473])  # left iris
    for mp_idx, _, _ in EXTRA_SURFACE_LANDMARKS:
        points.append(coords[mp_idx])
    return np.asarray(points, dtype=np.float64)


def landmark_feature_weights() -> NDArray[np.float64]:
    """Per-landmark confidence weights for the 77 core GNM-MediaPipe landmarks."""
    weights = np.ones(70 + len(EXTRA_SURFACE_LANDMARKS), dtype=np.float64)
    weights[0:5] = 0.65
    weights[5:12] = 0.95
    weights[8] = 1.45    # chin
    weights[12:17] = 0.65
    weights[17:27] = 1.15  # brows
    weights[27:36] = 1.8   # nose
    weights[36:48] = 1.55  # eyes
    weights[48:68] = 1.2   # lips
    weights[68:70] = 1.7   # iris centers
    for offset, (_, _, weight) in enumerate(EXTRA_SURFACE_LANDMARKS):
        weights[70 + offset] = weight
    return weights


def split_gnm_exterior_uv_mesh(
    triangles: NDArray[np.int64],
    triangle_uvs: NDArray[np.float64],
    exterior_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64], dict[int, int]]:
    """Split UV seam vertices on GNM's exterior skin mesh so trimesh preserves native UVs."""
    ext_mask = np.all(exterior_mask[triangles], axis=1)
    ext_tri = np.asarray(triangles[ext_mask], dtype=np.int64)
    ext_uv = np.asarray(triangle_uvs[ext_mask], dtype=np.float64)
    flat_vi = ext_tri.reshape(-1)
    flat_uv = ext_uv.reshape(-1, 2)
    keys = np.column_stack((flat_vi, np.rint(flat_uv * 100000.0).astype(np.int64)))
    _, uniq_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    split_vi = flat_vi[uniq_idx]
    split_uv = flat_uv[uniq_idx]
    split_faces = inv.reshape(-1, 3)
    raw_to_split: dict[int, int] = {}
    for split_index, raw_index in enumerate(split_vi):
        raw_to_split.setdefault(int(raw_index), int(split_index))
    return split_vi, split_uv, split_faces, raw_to_split
