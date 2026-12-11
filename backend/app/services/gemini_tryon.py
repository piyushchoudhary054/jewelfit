"""Cache-first Gemini photorealistic try-on service."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
from typing import Any

from PIL import Image

from backend.app.config import settings
from pipeline.landmarks.tryon_masker import (
    normalize_slot_name,
    prepare_tryon_inputs,
)

PRESERVATION_PROMPT = (
    "Edit ONLY inside the target masked region to place the exact jewellery piece "
    "from the reference image onto the person's ear/nose/neck at realistic physical "
    "scale. Preserve 100% of the person's facial identity, skin texture, hair, beard, "
    "expression, clothing, and background unchanged. Match the photo's ambient lighting "
    "direction, add soft natural skin contact shadows beneath the jewellery, and apply "
    "natural hair, earlobe, or collar occlusion."
)


def _safe_component(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_") or "default"


def tryon_cache_path(
    run_dir: Path,
    jewelry_id: str,
    slot: str,
    metal_finish: str,
    size_scale: float,
) -> Path:
    canonical_slot = normalize_slot_name(slot)
    cache_name = (
        f"{_safe_component(jewelry_id)}_{_safe_component(canonical_slot)}"
        f"_{_safe_component(metal_finish)}_{float(size_scale):.2f}.png"
    )
    return Path(run_dir) / "tryon_cache" / cache_name


def _model_supports_generate_content(model: Any) -> bool:
    actions = getattr(model, "supported_actions", None) or []
    return "generateContent" in actions


def detect_image_models(client: Any) -> list[str]:
    """List available native image models without hardcoded model IDs."""
    candidates: list[tuple[int, str]] = []
    for model in client.models.list():
        name = str(getattr(model, "name", "") or "")
        if not _model_supports_generate_content(model):
            continue
        lower = name.lower()
        if "image" not in lower and "imagen" not in lower:
            continue
        rank = 0
        if "flash" in lower:
            rank -= 10
        if "lite" in lower:
            rank -= 2
        if "pro" in lower:
            rank += 5
        candidates.append((rank, name))
    if not candidates:
        raise RuntimeError(
            "No Gemini native image generation model supports generateContent."
        )
    return [name for _, name in sorted(candidates)]


def detect_image_model(client: Any) -> str:
    return detect_image_models(client)[0]


def _extract_generated_image(response: Any) -> Image.Image:
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline_data = getattr(part, "inline_data", None)
            data = getattr(inline_data, "data", None)
            mime_type = str(getattr(inline_data, "mime_type", "") or "")
            if data and (mime_type.startswith("image/") or not mime_type):
                if isinstance(data, str):
                    import base64

                    data = base64.b64decode(data)
                return Image.open(BytesIO(data)).convert("RGB")
    raise RuntimeError("Gemini returned no image content.")


def _generate_with_gemini(
    source_image: Image.Image,
    mask_image: Image.Image,
    jewelry_reference: Image.Image,
    model_name: str,
    api_key: str,
) -> Image.Image:
    try:
        from google import genai
        from google.genai import types
        from google.genai.errors import APIError
    except ImportError as exc:
        raise RuntimeError("google-genai is required for Gemini try-on.") from exc

    client = genai.Client(api_key=api_key)
    models = [model_name] if model_name else detect_image_models(client)
    last_error: APIError | None = None
    for model in models:
        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    PRESERVATION_PROMPT,
                    source_image,
                    mask_image,
                    jewelry_reference,
                ],
                config=types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                ),
            )
            return _extract_generated_image(response)
        except APIError as exc:
            last_error = exc
    raise RuntimeError(f"Gemini API request failed: {last_error}")


def generate_photorealistic_tryon(
    *,
    session_id: str,
    jewelry_id: str,
    slot: str,
    metal_finish: str,
    size_scale: float,
    source_image_path: Path,
    glb_path: Path,
    run_dir: Path,
    cloud_consent: bool,
    mask_center_uv: tuple[float, float] | None = None,
    gemini_api_key: str | None = None,
    gemini_image_model: str | None = None,
) -> dict:
    """Generate a cached Gemini try-on or return a clean local-3D fallback."""
    run_dir = Path(run_dir)
    cache_path = tryon_cache_path(
        run_dir,
        jewelry_id,
        slot,
        metal_finish,
        size_scale,
    )
    if cache_path.is_file():
        return {
            "status": "cached",
            "cache_hit": True,
            "image_url": f"/storage/runs/{session_id}/tryon_cache/{cache_path.name}",
            "fallback": False,
            "fallback_reason": None,
        }

    if not cloud_consent:
        return {
            "status": "fallback",
            "cache_hit": False,
            "image_url": None,
            "fallback": True,
            "fallback_reason": "Cloud AI consent is not enabled.",
        }
    api_key = gemini_api_key or settings.gemini_api_key
    if not api_key:
        return {
            "status": "fallback",
            "cache_hit": False,
            "image_url": None,
            "fallback": True,
            "fallback_reason": "GEMINI_API_KEY is not configured.",
        }

    try:
        inputs = prepare_tryon_inputs(
            image_path=source_image_path,
            glb_path=glb_path,
            out_dir=run_dir,
            slot=slot,
            metal_finish=metal_finish,
            size_scale=size_scale,
            mask_center_uv=mask_center_uv,
            landmarks_json_path=run_dir / "landmarks.json",
        )
        with Image.open(source_image_path) as source:
            original_size = source.size
        with Image.open(inputs["mask_path"]) as mask:
            mask_image = mask.convert("L")
        with Image.open(inputs["ref_path"]) as reference:
            jewelry_reference = reference.convert("RGBA")

        model_name = gemini_image_model or settings.gemini_image_model
        generated = _generate_with_gemini(
            source_image=Image.open(source_image_path).convert("RGB"),
            mask_image=mask_image,
            jewelry_reference=jewelry_reference,
            model_name=model_name,
            api_key=api_key,
        )
        if generated.size != original_size:
            generated = generated.resize(original_size, Image.Resampling.LANCZOS)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        generated.save(cache_path, format="PNG")
        return {
            "status": "generated",
            "cache_hit": False,
            "image_url": f"/storage/runs/{session_id}/tryon_cache/{cache_path.name}",
            "fallback": False,
            "fallback_reason": None,
            "mask_url": f"/storage/runs/{session_id}/tryon_mask.png",
            "jewel_ref_url": f"/storage/runs/{session_id}/jewel_ref.png",
            "head_pose": inputs["head_pose"],
            "mask_meta": inputs["mask_meta"],
            "model": model_name or "auto-detected",
        }
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return {
            "status": "fallback",
            "cache_hit": False,
            "image_url": None,
            "fallback": True,
            "fallback_reason": str(exc),
        }
