"""Batch entry point shared by CLI and the future Agent."""
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

from src import ROOT
from src.models import aesthetic_model, vlm_model

CACHE = ROOT / ".local" / "cache"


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


def _assess(path: Path, config: vlm_model.VisionConfig | None) -> dict:
    data = path.read_bytes()
    image_id = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    score, score_hit = _cached(
        CACHE / aesthetic_model.MODEL_ID / f"{image_id}.json",
        lambda: aesthetic_model.predict(image),
    )
    result = {
        "image_id": image_id,
        "image_path": str(path),
        "width": image.width,
        "height": image.height,
        "aesthetic_score": score,
        "score_model": aesthetic_model.MODEL_ID,
        "vision_model": config.model if config else None,
        "attributes": None,
        "description": None,
        "explanation": None,
        "usage": None,
        "cache_hit": {"score": score_hit, "vision": False},
        "status": "score_only",
        "error": None,
    }
    if config:
        if not config.key:
            result.update(status="partial", error="请在项目 .env 填写 OPENAI_API_KEY")
            return result
        signature = json.dumps([config.model, config.base_url, vlm_model.PROMPT,
                                vlm_model.response_schema(), "jpeg1280-v1"], sort_keys=True)
        version = hashlib.sha256(signature.encode()).hexdigest()[:16]
        try:
            analysis, vision_hit = _cached(
                CACHE / "vision" / version / f"{image_id}.json",
                lambda: vlm_model.analyze(image, config),
            )
        except vlm_model.VisionError as exc:
            result.update(status="partial", error=str(exc))
        else:
            result.update(analysis, status="ok")
            result["cache_hit"]["vision"] = vision_hit
            if vision_hit:
                result["usage"] = None
    return result


def assess_photos(image_paths: Iterable[str | Path], *, vision: bool = False) -> list[dict]:
    """Keep input order, including failed and duplicate photos."""
    if isinstance(image_paths, (str, Path)):
        image_paths = [image_paths]
    config = vlm_model.VisionConfig.read() if vision else None
    results = []
    for item in image_paths:
        path = Path(item)
        try:
            results.append(_assess(path, config))
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
            results.append({"image_path": str(path), "status": "error", "error": str(exc),
                            "aesthetic_score": None})
    return results
