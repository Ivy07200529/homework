"""Batch entry point shared by CLI and the future Agent."""
import hashlib
import io
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

from src import ROOT
from src.models import aesthetic_model, vlm_model
from src.modules.metadata import metadata

CACHE = ROOT / ".local" / "cache"


def _color_name(h: int, s: int, v: int) -> str:
    """Coarse colour names for Pillow HSV channels (0–255)."""
    if v < 35:
        return "black"
    if s < 32:
        return "white" if v >= 220 else "gray"
    degrees = h * 360 / 255
    if 12 <= degrees < 45 and v < 165:
        return "brown"
    if (degrees >= 330 or degrees < 12) and v > 190 and s < 145:
        return "pink"
    for limit, name in ((15, "red"), (42, "orange"), (70, "yellow"),
                        (165, "green"), (195, "cyan"), (255, "blue"),
                        (290, "purple"), (345, "pink")):
        if degrees < limit:
            return name
    return "red"


def _dominant_colors(image: Image.Image) -> list[str]:
    # Sample a fixed grid so histogram size is independent of camera resolution.
    sample = image.resize((128, 128), Image.Resampling.BOX).convert("HSV")
    counts = Counter()
    for pixels, hsv in sample.getcolors(maxcolors=128 * 128):
        counts[_color_name(*hsv)] += pixels
    return [name for name, pixels in counts.most_common(3) if pixels >= 128 * 128 * 0.05]


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _cached(path, compute):
    try:
        return json.loads(path.read_text(encoding="utf-8")), True
    except (FileNotFoundError, json.JSONDecodeError):
        value = compute()
        write_json(path, value)
        return value, False


def vision_version(config):
    signature = json.dumps([config.model, config.base_url, vlm_model.PROMPT,
                            vlm_model.response_schema(), "jpeg1280-v1"], sort_keys=True)
    return hashlib.sha256(signature.encode()).hexdigest()[:16]


def _assess(path: Path, config: vlm_model.VisionConfig | None, cache_only=False) -> dict:
    data = path.read_bytes()
    image_id = hashlib.sha256(data).hexdigest()
    image = None

    def pixels():
        nonlocal image
        if image is None:
            with Image.open(io.BytesIO(data)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        return image

    def local_facts():
        with Image.open(io.BytesIO(data)) as source:
            return {"metadata": metadata(source), "width": pixels().width,
                    "height": pixels().height, "dominant_colors": _dominant_colors(pixels())}

    facts, _ = _cached(CACHE / "facts_v1" / f"{image_id}.json", local_facts)

    score, score_hit = _cached(
        CACHE / aesthetic_model.MODEL_ID / f"{image_id}.json",
        lambda: aesthetic_model.predict(pixels()),
    )
    result = {
        "image_id": image_id,
        "image_path": str(path),
        "width": facts["width"],
        "height": facts["height"],
        "metadata": facts["metadata"],
        "aesthetic_score": score,
        "score_model": aesthetic_model.MODEL_ID,
        "vision_model": config.model if config else None,
        "attributes": {"dominant_colors": facts["dominant_colors"]},
        "description": None,
        "explanation": None,
        "usage": None,
        "cache_hit": {"score": score_hit, "vision": False},
        "status": "score_only",
        "error": None,
    }
    if config:
        if not config.key and not cache_only:
            result.update(status="partial", error="请在项目 .env 填写 OPENAI_API_KEY")
            return result
        version = vision_version(config)
        def analyze():
            if cache_only:
                raise vlm_model.VisionError("本地尚无视觉缓存")
            return vlm_model.analyze(pixels(), config)

        try:
            analysis, vision_hit = _cached(
                CACHE / "vision" / version / f"{image_id}.json",
                analyze,
            )
        except vlm_model.VisionError as exc:
            if cache_only:
                result["vision_model"] = None
                return result
            result.update(status="partial", error=str(exc))
        else:
            attributes = {**analysis["attributes"], **result["attributes"]}
            result.update(analysis, status="ok", attributes=attributes)
            result["cache_hit"]["vision"] = vision_hit
            if vision_hit:
                result["usage"] = None
    return result


def assess_photos(image_paths: Iterable[str | Path], *, vision: bool = False,
                  cached_vision: bool = False) -> list[dict]:
    """Keep input order, including failed and duplicate photos."""
    if isinstance(image_paths, (str, Path)):
        image_paths = [image_paths]
    if vision:
        image_paths=list(image_paths)
        if len(image_paths)>1:
            from src.modules.vision_batch import analyze_batch
            return analyze_batch(image_paths)[0]
    config = vlm_model.VisionConfig.read() if vision or cached_vision else None
    results = []
    for item in image_paths:
        path = Path(item)
        try:
            results.append(_assess(path, config, cache_only=not vision))
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
            results.append({"image_path": str(path), "status": "error", "error": str(exc),
                            "aesthetic_score": None})
    return results
