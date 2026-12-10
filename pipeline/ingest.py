"""Phase 2 Video & Multi-View Frame Ingestion Pipeline.

Extracts frames from video or image directories, filters blurry/badly-exposed
frames via Laplacian variance and luma statistics, and downscales to max_dim<=1024
to respect the 6 GB VRAM ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


@dataclass
class FrameQuality:
    source_path: str
    sharpness_score: float
    mean_luma: float
    accepted: bool
    reason: str


def compute_sharpness_and_luma(img: Image.Image) -> tuple[float, float]:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    mean_luma = float(gray.mean())
    # Discrete 2D Laplacian kernel variance (works without requiring cv2)
    center = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )
    sharpness = float(lap.var())
    return sharpness, mean_luma


def resize_max_dim(img: Image.Image, max_dim: int = 1024) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / float(max(w, h))
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def ingest_media(
    input_path: Path,
    output_dir: Path,
    max_frames: int = 32,
    max_dim: int = 1024,
    min_sharpness: float = 15.0,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_dir = output_dir / "selected_views"
    selected_dir.mkdir(parents=True, exist_ok=True)

    candidate_images: list[Path] = []
    if input_path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        # Look inside input_path/views if structured like synthetic output, else directly
        search_root = input_path / "views" if (input_path / "views").is_dir() else input_path
        candidate_images = sorted(
            p for p in search_root.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
    elif input_path.is_file():
        image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
        if input_path.suffix.lower() in image_extensions:
            candidate_images = [input_path]
        else:
            try:
                import cv2  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "OpenCV (`opencv-python-headless`) is required for video input."
                ) from exc

            cap = cv2.VideoCapture(str(input_path))
            if not cap.isOpened():
                cap.release()
                raise ValueError(f"Could not read uploaded video: {input_path.name}")

            raw_dir = output_dir / "raw_video_frames"
            raw_dir.mkdir(parents=True, exist_ok=True)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count > 0:
                frame_indices = np.linspace(
                    0, frame_count - 1, min(frame_count, max_frames), dtype=int
                )
                for idx in frame_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    out_f = raw_dir / f"vid_{int(idx):05d}.png"
                    if cv2.imwrite(str(out_f), frame):
                        candidate_images.append(out_f)
            else:
                idx = 0
                while len(candidate_images) < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % 3 == 0:
                        out_f = raw_dir / f"vid_{idx:05d}.png"
                        if cv2.imwrite(str(out_f), frame):
                            candidate_images.append(out_f)
                    idx += 1
            cap.release()
            if not candidate_images:
                raise ValueError(f"No readable frames found in uploaded video: {input_path.name}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    evaluations: list[FrameQuality] = []
    accepted_paths: list[Path] = []

    for p in candidate_images:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            sharp, luma = compute_sharpness_and_luma(rgb)
            if sharp < min_sharpness:
                evaluations.append(FrameQuality(str(p), sharp, luma, False, "blurry"))
                continue
            if luma < 15.0 or luma > 245.0:
                evaluations.append(FrameQuality(str(p), sharp, luma, False, "bad_exposure"))
                continue
            evaluations.append(FrameQuality(str(p), sharp, luma, True, "ok"))
            accepted_paths.append(p)

    # Evenly subsample down to max_frames
    if len(accepted_paths) > max_frames:
        indices = np.linspace(0, len(accepted_paths) - 1, max_frames, dtype=int)
        accepted_paths = [accepted_paths[i] for i in indices]

    saved_files: list[str] = []
    for idx, src in enumerate(accepted_paths):
        with Image.open(src) as im:
            resized = resize_max_dim(im.convert("RGB"), max_dim=max_dim)
            dst = selected_dir / f"view_{idx:03d}.png"
            resized.save(dst)
            saved_files.append(str(dst))

    # Carry forward cameras.json if calibrated synthetic input was provided
    if input_path.is_dir() and (input_path / "cameras.json").exists():
        shutil.copy2(input_path / "cameras.json", output_dir / "cameras.json")

    return {
        "total_candidates": len(candidate_images),
        "accepted_count": len(saved_files),
        "rejected_count": len(candidate_images) - len(accepted_paths),
        "selected_views_dir": str(selected_dir),
        "selected_files": saved_files,
    }
