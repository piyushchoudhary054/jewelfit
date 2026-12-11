from __future__ import annotations

import numpy as np
from PIL import Image

from pipeline.ingest import ingest_media
from scripts.generate_synthetic_data import generate_synthetic_dataset


def test_synthetic_generation_and_blur_filtering(tmp_path):
    synth_dir = tmp_path / "synth"
    info = generate_synthetic_dataset(synth_dir, num_views=8)
    assert info["num_views"] == 8

    # Inject 2 completely uniform (zero-sharpness) blurry images
    for i in range(2):
        blur_img = Image.fromarray(np.full((480, 640, 3), 120, dtype=np.uint8))
        blur_img.save(synth_dir / "views" / f"frame_blur_{i}.png")

    out_dir = tmp_path / "ingested"
    metrics = ingest_media(synth_dir, out_dir, max_frames=32, max_dim=1024)
    assert metrics["total_candidates"] == 10
    assert metrics["accepted_count"] == 8
    assert metrics["rejected_count"] == 2


def test_ingest_accepts_a_single_photo(tmp_path):
    photo_path = tmp_path / "portrait.png"
    pixels = np.random.default_rng(42).integers(
        40, 210, size=(240, 320, 3), dtype=np.uint8
    )
    Image.fromarray(pixels).save(photo_path)

    metrics = ingest_media(photo_path, tmp_path / "photo_run", max_frames=8)

    assert metrics["total_candidates"] == 1
    assert metrics["accepted_count"] == 1
    assert (tmp_path / "photo_run" / "selected_views" / "view_000.png").is_file()


def test_ingest_rejects_duplicate_frames(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    pixels = np.random.default_rng(7).integers(
        30, 220, size=(180, 240, 3), dtype=np.uint8
    )
    Image.fromarray(pixels).save(source / "front.png")
    Image.fromarray(pixels).save(source / "left_45.png")

    metrics = ingest_media(source, tmp_path / "run", max_frames=8)

    assert metrics["accepted_count"] == 1
    assert metrics["rejected_count"] == 1
    frame_quality = (tmp_path / "run" / "view_manifest.json")
    assert '"reason": "duplicate"' in frame_quality.read_text(encoding="utf-8")
