from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--identity", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    from gnm.shape import gnm_numpy

    gnm = gnm_numpy.GNM.from_custom_file(args.model)
    identity = np.asarray(json.loads(args.identity.read_text(encoding="utf-8")), dtype=np.float64)
    if identity.shape != (gnm.identity_dim,) or not np.isfinite(identity).all():
        raise ValueError(f"Expected {gnm.identity_dim} finite identity coefficients.")

    vertices = gnm(
        identity,
        np.zeros(gnm.expression_dim, dtype=np.float64),
        np.zeros((gnm.num_joints, 3), dtype=np.float64),
        np.zeros(3, dtype=np.float64),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, np.asarray(vertices, dtype=np.float64))


if __name__ == "__main__":
    main()
