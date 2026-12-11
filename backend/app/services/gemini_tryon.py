"""Cache-first Gemini studio portrait and jewellery try-on service."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
from shutil import copyfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from backend.app.config import settings
from pipeline.landmarks.appearance_analyzer import sample_skin_color
from pipeline.landmarks.face_mesh import FACE_OVAL_INDICES
from pipeline.landmarks.tryon_masker import (
    normalize_slot_name,
    prepare_tryon_inputs,
)

STUDIO_BACKGROUND = "#F4F1EC"
STUDIO_BEFORE_PROMPT = (
    "Create a crystal-clear, high-resolution head-to-chest luxury studio portrait "
    "from the customer's photo. Preserve the customer's exact facial identity, eyes, "
    "eyebrows, nose, lips, true skin tone, beard/moustache if present, natural hairstyle, "
    "and expression. Place the customer on a standardized {body_template} head-to-chest "
    "studio body with {outfit}. Use a clean, bright, softly lit warm-alabaster studio "
    "background #F4F1EC with subtle falloff. Remove all room clutter, webcam artifacts, "
    "dark background, and color cast. Keep ears, neck, and collarbone unobstructed."
)
STUDIO_AFTER_PROMPT = (
    "Edit ONLY inside the target masked region to place the exact jewellery piece "
    "from the reference image onto the standardized studio portrait at realistic "
    "physical scale. Preserve 100% of the customer's facial identity, skin texture, "
    "hair, beard, expression, clothing, and background unchanged. Match the ambient "
    "studio lighting, add soft natural skin/fabric contact shadows, realistic metallic "
    "reflections, diamond sparkle, and natural hair, earlobe, or collar occlusion."
)


def _safe_component(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_") or "default"


def normalize_body_template(value: str) -> str:
    return "female" if str(value).strip().lower() == "female" else "male"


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


def studio_before_path(run_dir: Path, body_template: str) -> Path:
    body = normalize_body_template(body_template)
    return Path(run_dir) / f"studio_before_{body}.png"


def studio_after_path(
    run_dir: Path,
    jewelry_name: str,
    body_template: str,
    metal_finish: str,
    size_scale: float,
) -> Path:
    name = _safe_component(jewelry_name)
    body = normalize_body_template(body_template)
    return (
        Path(run_dir)
        / f"studio_after_{name}_{body}_{_safe_component(metal_finish)}_{float(size_scale):.2f}.png"
    )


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


def _call_gemini_image(
    contents: list[Any],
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
                contents=contents,
                config=types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                ),
            )
            return _extract_generated_image(response)
        except APIError as exc:
            last_error = exc
    raise RuntimeError(f"Gemini API request failed: {last_error}")


def _generate_studio_before_with_gemini(
    source_image: Image.Image,
    body_template: str,
    model_name: str,
    api_key: str,
) -> Image.Image:
    body = normalize_body_template(body_template)
    outfit = (
        "a clean, fitted solid charcoal/midnight-navy crew-neck or minimalist "
        "mandarin-collar top"
        if body == "male"
        else "a clean, solid warm-ivory or soft-taupe scoop/boat-neck top"
    )
    prompt = STUDIO_BEFORE_PROMPT.format(
        body_template=body,
        outfit=outfit,
    )
    return _call_gemini_image(
        [prompt, source_image],
        model_name=model_name,
        api_key=api_key,
    )


def _generate_studio_after_with_gemini(
    studio_before: Image.Image,
    mask_image: Image.Image,
    jewelry_reference: Image.Image,
    model_name: str,
    api_key: str,
) -> Image.Image:
    return _call_gemini_image(
        [STUDIO_AFTER_PROMPT, studio_before, mask_image, jewelry_reference],
        model_name=model_name,
        api_key=api_key,
    )


def build_offline_studio_before(
    source_image_path: Path,
    body_template: str,
) -> Image.Image:
    """Build a local standardized head-to-chest studio portrait without a cloud model."""
    from pipeline.landmarks.tryon_masker import extract_photo_landmarks_and_pose

    body = normalize_body_template(body_template)
    observation, _ = extract_photo_landmarks_and_pose(Path(source_image_path))
    with Image.open(source_image_path) as source:
        source_rgb = source.convert("RGB")
    width, height = source_rgb.size
    landmarks = np.asarray(observation.normalized_xyz, dtype=np.float64)
    skin_rgb = sample_skin_color(source_rgb, landmarks)

    face_mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(face_mask)
    polygon = [
        (
            int(np.clip(landmarks[index, 0], 0.0, 1.0) * (width - 1)),
            int(np.clip(landmarks[index, 1], 0.0, 1.0) * (height - 1)),
        )
        for index in FACE_OVAL_INDICES
    ]
    draw.polygon(polygon, fill=255)
    face_mask = face_mask.filter(ImageFilter.GaussianBlur(radius=max(3.0, width * 0.008)))
    bbox = face_mask.getbbox()
    if bbox is None:
        raise ValueError("Could not isolate the customer face for the offline studio portrait.")

    canvas = Image.new("RGB", (1024, 1024), STUDIO_BACKGROUND)
    canvas_draw = ImageDraw.Draw(canvas)
    if body == "male":
        outfit_color = (35, 40, 55)
        neck_color = tuple(int(value) for value in skin_rgb)
        canvas_draw.polygon(
            [(0, 1024), (0, 735), (270, 650), (420, 610), (604, 610), (754, 650), (1024, 735), (1024, 1024)],
            fill=outfit_color,
        )
    else:
        outfit_color = (225, 216, 204)
        neck_color = tuple(int(value) for value in skin_rgb)
        canvas_draw.polygon(
            [(0, 1024), (0, 755), (255, 680), (420, 625), (604, 625), (769, 680), (1024, 755), (1024, 1024)],
            fill=outfit_color,
        )
    canvas_draw.rectangle((422, 510, 602, 690), fill=neck_color)

    crop = source_rgb.crop(bbox)
    alpha = face_mask.crop(bbox)
    crop = crop.resize((540, 660), Image.Resampling.LANCZOS)
    alpha = alpha.resize((540, 660), Image.Resampling.LANCZOS)
    crop = ImageEnhance.Contrast(crop).enhance(1.04)
    crop = ImageEnhance.Color(crop).enhance(0.96)
    canvas.paste(crop, (242, 55), alpha)
    return canvas


def build_offline_studio_after(
    studio_before: Image.Image,
    mask_image: Image.Image,
    jewelry_reference: Image.Image,
    slot: str,
) -> Image.Image:
    """Composite the local angle-matched jewellery reference onto the studio portrait."""
    canonical_slot = normalize_slot_name(slot)
    mask_bbox = mask_image.getbbox()
    if mask_bbox is None:
        raise ValueError("The target region mask is empty.")
    left, top, right, bottom = mask_bbox
    target_width = max(12, right - left)
    target_height = max(12, bottom - top)
    reference = jewelry_reference.convert("RGBA")
    alpha_bbox = reference.getbbox()
    if alpha_bbox is None:
        raise ValueError("The jewellery reference is empty.")
    reference = reference.crop(alpha_bbox)
    if canonical_slot == "neck_chain":
        target = (int(target_width * 0.95), int(target_height * 0.42))
    else:
        target = (int(target_width * 0.92), int(target_height * 0.92))
    target = (
        max(12, target[0]),
        max(12, target[1]),
    )
    reference = reference.resize(target, Image.Resampling.LANCZOS)
    center_x = (left + right) * 0.5
    center_y = (top + bottom) * 0.5
    paste_x = int(center_x - target[0] * 0.5)
    paste_y = int(center_y - target[1] * 0.5)

    output = studio_before.convert("RGBA")
    shadow = Image.new("RGBA", output.size, (0, 0, 0, 0))
    shadow_alpha = reference.getchannel("A").filter(ImageFilter.GaussianBlur(radius=5))
    shadow_alpha = shadow_alpha.point(lambda value: int(value * 0.22))
    shadow_patch = Image.new("RGBA", reference.size, (20, 18, 16, 255))
    shadow_patch.putalpha(shadow_alpha)
    shadow.alpha_composite(shadow_patch, (paste_x + 3, paste_y + 5))
    output = Image.alpha_composite(output, shadow)
    output.alpha_composite(reference, (paste_x, paste_y))
    return output.convert("RGB")


def _ensure_studio_before(
    *,
    source_image_path: Path,
    run_dir: Path,
    body_template: str,
    api_key: str | None,
    gemini_image_model: str | None,
) -> tuple[Path, bool]:
    run_dir = Path(run_dir)
    body = normalize_body_template(body_template)
    body_path = studio_before_path(run_dir, body)
    current_path = run_dir / "studio_before.png"
    if body_path.is_file():
        copyfile(body_path, current_path)
        return current_path, False
    if api_key:
        with Image.open(source_image_path) as source:
            generated = _generate_studio_before_with_gemini(
                source.convert("RGB"),
                body,
                gemini_image_model or "",
                api_key,
            )
        with Image.open(source_image_path) as original:
            original_size = original.size
        if generated.size != original_size:
            generated = generated.resize(original_size, Image.Resampling.LANCZOS)
        run_dir.mkdir(parents=True, exist_ok=True)
        generated.save(body_path, format="PNG")
        generated.save(current_path, format="PNG")
        return current_path, True
    generated = build_offline_studio_before(source_image_path, body)
    run_dir.mkdir(parents=True, exist_ok=True)
    generated.save(body_path, format="PNG")
    generated.save(current_path, format="PNG")
    return current_path, True


def generate_photorealistic_tryon(
    *,
    session_id: str,
    jewelry_id: str,
    jewelry_name: str,
    slot: str,
    metal_finish: str,
    size_scale: float,
    source_image_path: Path,
    glb_path: Path,
    run_dir: Path,
    cloud_consent: bool,
    body_template: str = "male",
    mask_center_uv: tuple[float, float] | None = None,
    gemini_api_key: str | None = None,
    gemini_image_model: str | None = None,
) -> dict:
    """Generate/cache a standardized studio before/after pair or fall back locally."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    body = normalize_body_template(body_template)
    after_path = studio_after_path(
        run_dir,
        jewelry_name,
        body,
        metal_finish,
        size_scale,
    )
    if after_path.is_file():
        return {
            "status": "cached",
            "cache_hit": True,
            "image_url": f"/storage/runs/{session_id}/{after_path.name}",
            "studio_before_url": f"/storage/runs/{session_id}/studio_before.png",
            "studio_after_url": f"/storage/runs/{session_id}/{after_path.name}",
            "fallback": False,
            "fallback_reason": None,
            "body_template": body,
        }

    api_key = gemini_api_key or settings.gemini_api_key
    if not cloud_consent or not api_key:
        reason = (
            "Cloud AI consent is not enabled."
            if not cloud_consent
            else "GEMINI_API_KEY is not configured."
        )
        try:
            studio_before, _ = _ensure_studio_before(
                source_image_path=source_image_path,
                run_dir=run_dir,
                body_template=body,
                api_key=None,
                gemini_image_model=None,
            )
            inputs = prepare_tryon_inputs(
                image_path=studio_before,
                glb_path=glb_path,
                out_dir=run_dir,
                slot=slot,
                metal_finish=metal_finish,
                size_scale=size_scale,
                mask_center_uv=mask_center_uv,
                landmarks_json_path=run_dir / "landmarks.json",
            )
            with Image.open(studio_before) as before:
                with Image.open(inputs["mask_path"]) as mask:
                    with Image.open(inputs["ref_path"]) as reference:
                        generated = build_offline_studio_after(
                            before.convert("RGB"),
                            mask.convert("L"),
                            reference.convert("RGBA"),
                            slot,
                        )
            generated.save(after_path, format="PNG")
            alias = run_dir / f"studio_after_{_safe_component(jewelry_name)}.png"
            generated.save(alias, format="PNG")
            return {
                "status": "offline",
                "cache_hit": False,
                "image_url": f"/storage/runs/{session_id}/{after_path.name}",
                "studio_before_url": f"/storage/runs/{session_id}/studio_before.png",
                "studio_after_url": f"/storage/runs/{session_id}/{after_path.name}",
                "fallback": True,
                "fallback_reason": reason,
                "body_template": body,
            }
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            return {
                "status": "fallback",
                "cache_hit": False,
                "image_url": None,
                "studio_before_url": None,
                "studio_after_url": None,
                "fallback": True,
                "fallback_reason": str(exc),
                "body_template": body,
            }

    try:
        studio_before, _ = _ensure_studio_before(
            source_image_path=source_image_path,
            run_dir=run_dir,
            body_template=body,
            api_key=api_key,
            gemini_image_model=gemini_image_model,
        )
        inputs = prepare_tryon_inputs(
            image_path=studio_before,
            glb_path=glb_path,
            out_dir=run_dir,
            slot=slot,
            metal_finish=metal_finish,
            size_scale=size_scale,
            mask_center_uv=mask_center_uv,
            landmarks_json_path=run_dir / "landmarks.json",
        )
        with Image.open(studio_before) as before:
            with Image.open(inputs["mask_path"]) as mask:
                with Image.open(inputs["ref_path"]) as reference:
                    generated = _generate_studio_after_with_gemini(
                        before.convert("RGB"),
                        mask.convert("L"),
                        reference.convert("RGBA"),
                        gemini_image_model or "",
                        api_key,
                    )
        original_size = Image.open(studio_before).size
        if generated.size != original_size:
            generated = generated.resize(original_size, Image.Resampling.LANCZOS)
        generated.save(after_path, format="PNG")
        alias = run_dir / f"studio_after_{_safe_component(jewelry_name)}.png"
        generated.save(alias, format="PNG")
        return {
            "status": "generated",
            "cache_hit": False,
            "image_url": f"/storage/runs/{session_id}/{after_path.name}",
            "studio_before_url": f"/storage/runs/{session_id}/studio_before.png",
            "studio_after_url": f"/storage/runs/{session_id}/{after_path.name}",
            "fallback": False,
            "fallback_reason": None,
            "body_template": body,
            "model": gemini_image_model or "auto-detected",
        }
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        try:
            studio_before, _ = _ensure_studio_before(
                source_image_path=source_image_path,
                run_dir=run_dir,
                body_template=body,
                api_key=None,
                gemini_image_model=None,
            )
            inputs = prepare_tryon_inputs(
                image_path=studio_before,
                glb_path=glb_path,
                out_dir=run_dir,
                slot=slot,
                metal_finish=metal_finish,
                size_scale=size_scale,
                mask_center_uv=mask_center_uv,
                landmarks_json_path=run_dir / "landmarks.json",
            )
            with Image.open(studio_before) as before:
                with Image.open(inputs["mask_path"]) as mask:
                    with Image.open(inputs["ref_path"]) as reference:
                        generated = build_offline_studio_after(
                            before.convert("RGB"),
                            mask.convert("L"),
                            reference.convert("RGBA"),
                            slot,
                        )
            generated.save(after_path, format="PNG")
            alias = run_dir / f"studio_after_{_safe_component(jewelry_name)}.png"
            generated.save(alias, format="PNG")
            return {
                "status": "offline",
                "cache_hit": False,
                "image_url": f"/storage/runs/{session_id}/{after_path.name}",
                "studio_before_url": f"/storage/runs/{session_id}/studio_before.png",
                "studio_after_url": f"/storage/runs/{session_id}/{after_path.name}",
                "fallback": True,
                "fallback_reason": str(exc),
                "body_template": body,
            }
        except (ImportError, OSError, RuntimeError, ValueError) as fallback_exc:
            return {
                "status": "fallback",
                "cache_hit": False,
                "image_url": None,
                "studio_before_url": None,
                "studio_after_url": None,
                "fallback": True,
                "fallback_reason": str(fallback_exc),
                "body_template": body,
            }
