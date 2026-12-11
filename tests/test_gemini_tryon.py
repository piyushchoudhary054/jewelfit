from __future__ import annotations

import os

import numpy as np
from PIL import Image
import pytest

from backend.app.config import settings
from backend.app.services.gemini_tryon import (
    _generate_studio_after_with_gemini,
    detect_image_model,
    generate_photorealistic_tryon,
    studio_after_path,
)
from pipeline.landmarks.tryon_masker import build_tryon_mask


def _landmarks() -> np.ndarray:
    landmarks = np.full((478, 3), 0.5, dtype=np.float64)
    landmarks[10, :2] = [0.50, 0.15]
    landmarks[152, :2] = [0.50, 0.82]
    landmarks[234, :2] = [0.25, 0.50]
    landmarks[454, :2] = [0.75, 0.50]
    landmarks[132, :2] = [0.28, 0.51]
    landmarks[177, :2] = [0.30, 0.56]
    landmarks[361, :2] = [0.72, 0.51]
    landmarks[401, :2] = [0.70, 0.56]
    landmarks[98, :2] = [0.43, 0.58]
    landmarks[327, :2] = [0.57, 0.58]
    landmarks[2, :2] = [0.50, 0.62]
    return landmarks


@pytest.mark.parametrize(
    ("slot", "yaw"),
    [
        ("left_ear", -35.0),
        ("right_ear", 35.0),
        ("nose", 0.0),
        ("neck_chain", 10.0),
    ],
)
def test_mask_generation_is_soft_local_and_zero_training(slot, yaw):
    mask, meta = build_tryon_mask(
        (512, 512),
        _landmarks(),
        {"yaw_deg": yaw, "pitch_deg": 0.0, "roll_deg": 0.0},
        slot,
    )

    array = np.asarray(mask)
    assert mask.size == (512, 512)
    assert array.dtype == np.uint8
    assert 0.0 < meta["coverage_ratio"] < 0.25
    assert array.max() >= 200
    assert np.any((array > 0) & (array < 255))
    assert meta["bbox_xyxy"][2] > meta["bbox_xyxy"][0]
    assert meta["bbox_xyxy"][3] > meta["bbox_xyxy"][1]


def test_model_detection_uses_supported_generate_content_models():
    class Model:
        def __init__(self, name, actions):
            self.name = name
            self.supported_actions = actions

    class Models:
        def list(self):
            return [
                Model("models/text-only", ["generateContent"]),
                Model("models/gemini-image-pro", ["generateContent"]),
                Model("models/gemini-image-flash", ["generateContent"]),
                Model("models/gemini-image-flash-lite", ["generateContent"]),
                Model("models/gemini-image-disabled", ["countTokens"]),
            ]

    class Client:
        models = Models()

    assert detect_image_model(Client()) == "models/gemini-image-flash-lite"


def test_studio_cache_hit_precedes_api(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    cache = studio_after_path(
        run_dir,
        "Gold Cuban Chain",
        "male",
        "yellow_gold",
        1.0,
    )
    cache.parent.mkdir(parents=True)
    Image.new("RGB", (64, 64), (120, 100, 80)).save(cache)
    monkeypatch.setattr(settings, "gemini_api_key", None)

    cached = generate_photorealistic_tryon(
        session_id="session",
        jewelry_id="asset",
        jewelry_name="Gold Cuban Chain",
        slot="neck_chain",
        metal_finish="yellow_gold",
        size_scale=1.0,
        source_image_path=tmp_path / "missing.png",
        glb_path=tmp_path / "missing.glb",
        run_dir=run_dir,
        cloud_consent=True,
        body_template="male",
        gemini_api_key=None,
    )
    assert cached["cache_hit"] is True
    assert cached["status"] == "cached"
    assert cached["body_template"] == "male"


def test_offline_studio_fallback_returns_images(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    reference = tmp_path / "reference.png"
    Image.new("RGB", (320, 180), (180, 130, 100)).save(source)
    Image.new("L", (320, 180), 128).save(mask)
    Image.new("RGBA", (512, 512), (245, 198, 96, 255)).save(reference)

    monkeypatch.setattr(
        "backend.app.services.gemini_tryon.build_offline_studio_before",
        lambda *_args: Image.new("RGB", (320, 180), (244, 241, 236)),
    )
    monkeypatch.setattr(
        "backend.app.services.gemini_tryon.prepare_tryon_inputs",
        lambda **_kwargs: {
            "mask_path": mask,
            "ref_path": reference,
            "head_pose": {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0},
            "mask_meta": {"coverage_ratio": 0.02},
        },
    )
    monkeypatch.setattr(
        "backend.app.services.gemini_tryon.build_offline_studio_after",
        lambda *_args: Image.new("RGB", (320, 180), (244, 241, 236)),
    )

    result = generate_photorealistic_tryon(
        session_id="session",
        jewelry_id="asset",
        jewelry_name="Gold Cuban Chain",
        slot="neck_chain",
        metal_finish="yellow_gold",
        size_scale=1.0,
        source_image_path=source,
        glb_path=tmp_path / "asset.glb",
        run_dir=tmp_path / "run",
        cloud_consent=False,
        body_template="male",
        gemini_api_key=None,
    )
    assert result["status"] == "offline"
    assert result["fallback"] is True
    assert result["image_url"] is not None
    assert (tmp_path / "run" / "studio_before.png").is_file()


def test_mocked_gemini_studio_output_dimensions_match_original(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    before = tmp_path / "studio_before.png"
    mask = tmp_path / "mask.png"
    reference = tmp_path / "reference.png"
    Image.new("RGB", (320, 180), (180, 130, 100)).save(source)
    Image.new("RGB", (320, 180), (244, 241, 236)).save(before)
    Image.new("L", (320, 180), 128).save(mask)
    Image.new("RGBA", (512, 512), (245, 198, 96, 255)).save(reference)

    monkeypatch.setattr(
        "backend.app.services.gemini_tryon._ensure_studio_before",
        lambda **_kwargs: (before, False),
    )
    monkeypatch.setattr(
        "backend.app.services.gemini_tryon.prepare_tryon_inputs",
        lambda **_kwargs: {
            "mask_path": mask,
            "ref_path": reference,
            "head_pose": {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0},
            "mask_meta": {"coverage_ratio": 0.02},
        },
    )
    monkeypatch.setattr(
        "backend.app.services.gemini_tryon._generate_studio_after_with_gemini",
        lambda *_args: Image.new("RGB", (128, 128), (80, 60, 40)),
    )

    result = generate_photorealistic_tryon(
        session_id="session",
        jewelry_id="asset",
        jewelry_name="Gold Cuban Chain",
        slot="neck_chain",
        metal_finish="yellow_gold",
        size_scale=1.0,
        source_image_path=source,
        glb_path=tmp_path / "asset.glb",
        run_dir=tmp_path / "run",
        cloud_consent=True,
        body_template="male",
        gemini_api_key="dummy",
        gemini_image_model="test-model",
    )
    assert result["status"] == "generated"
    output = studio_after_path(
        tmp_path / "run",
        "Gold Cuban Chain",
        "male",
        "yellow_gold",
        1.0,
    )
    with Image.open(output) as generated:
        assert generated.size == (320, 180)


def test_tryon_endpoint_returns_studio_result(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import config
    from backend.app.api import sessions as sessions_api
    from backend.app.main import app

    monkeypatch.setattr(config.settings, "storage_dir", tmp_path)
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 128), (180, 130, 100)).save(source)
    monkeypatch.setattr(
        sessions_api,
        "generate_photorealistic_tryon",
        lambda **_kwargs: {
            "status": "cached",
            "cache_hit": True,
            "image_url": "/storage/runs/session/studio_after.png",
            "studio_before_url": "/storage/runs/session/studio_before.png",
            "studio_after_url": "/storage/runs/session/studio_after.png",
            "fallback": False,
            "fallback_reason": None,
            "body_template": "male",
        },
    )

    with TestClient(app) as client:
        session = client.post(
            "/api/v1/sessions",
            json={
                "name": "Try-On Test",
                "source_type": "images",
                "input_path": str(source),
            },
        )
        assert session.status_code == 201
        assets = client.get("/api/v1/assets")
        asset_id = next(
            asset["id"]
            for asset in assets.json()
            if asset["name"] == "Gold Cuban Chain"
        )
        response = client.post(
            f"/api/v1/sessions/{session.json()['id']}/tryon-render",
            json={
                "jewelry_id": asset_id,
                "slot": "neck_chain",
                "metal_finish": "yellow_gold",
                "size_scale": 1.0,
                "cloud_consent": True,
                "body_template": "male",
            },
        )
        assert response.status_code == 200
        assert response.json()["studio_before_url"].endswith("studio_before.png")


@pytest.mark.skipif(
    os.getenv("JEWELFIT_LIVE_GEMINI_TEST") != "1" or not settings.gemini_api_key,
    reason="Set JEWELFIT_LIVE_GEMINI_TEST=1 with a configured key to run.",
)
def test_live_gemini_studio_response_dimensions():
    from google import genai

    client = genai.Client(api_key=settings.gemini_api_key)
    model = detect_image_model(client)
    generated = _generate_studio_after_with_gemini(
        studio_before=Image.new("RGB", (128, 128), (244, 241, 236)),
        mask_image=Image.new("L", (128, 128), 64),
        jewelry_reference=Image.new("RGBA", (128, 128), (245, 198, 96, 255)),
        model_name=model,
        api_key=settings.gemini_api_key,
    )
    assert generated.size == (128, 128)
