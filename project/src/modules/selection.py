"""Constraint-aware photo selection with CLIP relevance and diversity.

The module consumes rows returned by ``assess_photos`` and reads each original
image through ``image_path``. CLIP is loaded lazily, so assessment-only use does
not require loading another model.
"""
from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

from src import ROOT

CLIP_MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
MODEL_DIR = ROOT / "models" / CLIP_MODEL.split("/")[-1]
FEATURE_CACHE = ROOT / ".local" / "cache" / "selection" / MODEL_DIR.name
_model = None
_processor = None


def _load_clip():
    global _model, _processor
    if _model is None:
        import torch
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        if not any((MODEL_DIR / name).is_file() for name in ("pytorch_model.bin", "model.safetensors")):
            raise FileNotFoundError("请先运行 python scripts/download_chinese_clip.py")
        _processor = ChineseCLIPProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
        model = ChineseCLIPModel.from_pretrained(str(MODEL_DIR), local_files_only=True)
        _model = model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    return _model, _processor


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("CLIP 返回了无效向量")
    return vector / norm


def _image_vector(row: dict) -> np.ndarray:
    image_id = row.get("image_id")
    path = Path(row["image_path"])
    if not image_id:
        image_id = hashlib.sha256(path.read_bytes()).hexdigest()
    FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = FEATURE_CACHE / f"{image_id}.json"
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("model") == CLIP_MODEL:
            return _unit(cached["vector"])
    except (OSError, ValueError, KeyError, TypeError):
        pass

    model, processor = _load_clip()
    import torch

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    device = next(model.parameters()).device
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        vector = model.get_image_features(**inputs)[0].detach().float().cpu().numpy()
    vector = _unit(vector)
    cache_path.write_text(json.dumps({"model": CLIP_MODEL, "vector": vector.tolist()}),
                          encoding="utf-8")
    return vector


@lru_cache(maxsize=256)
def _text_vector(text: str) -> np.ndarray:
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    path = FEATURE_CACHE / "text" / f"{key}.json"
    try:
        return _unit(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        pass
    model, processor = _load_clip()
    import torch

    device = next(model.parameters()).device
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True,
                       max_length=model.config.text_config.max_position_embeddings)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        vector = model.get_text_features(**inputs)[0].detach().float().cpu().numpy()
    vector = _unit(vector)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vector.tolist()), encoding="utf-8")
    return vector


def _labels(row: dict) -> str:
    parts = [row.get("description") or ""]
    attrs = row.get("attributes") or {}
    for value in attrs.values():
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(tag for tag in value if isinstance(tag, str))
    return " ".join(parts).casefold()


def _eligible(rows: Iterable[dict], required: set[str], excluded_terms: list[str]):
    valid, skipped = [], []
    for row in rows:
        photo_id = str(row.get("image_id") or row.get("image_path", ""))
        score = row.get("aesthetic_score")
        if score is None or not row.get("image_path"):
            skipped.append({"image_id": photo_id, "reason": "missing_score_or_image_path"})
            continue
        if any(term.casefold() in _labels(row) for term in excluded_terms):
            if photo_id in required:
                raise ValueError(f"必选照片 {photo_id} 同时命中排除条件")
            skipped.append({"image_id": photo_id, "reason": "excluded_by_attribute"})
            continue
        valid.append(row)
    missing = required - {str(row.get("image_id") or row.get("image_path", "")) for row in valid}
    if missing:
        raise ValueError(f"必选照片不存在或不可用：{', '.join(sorted(missing))}")
    return valid, skipped


def _choose(rows: list[dict], query: str, count: int, required: set[str],
            excluded_terms: list[str], weights: tuple[float, float, float], seed: int | None,
            mode: str) -> dict:
    if count < 1:
        raise ValueError("count 必须大于 0")
    candidates, skipped = _eligible(rows, required, excluded_terms)
    ids = [str(r.get("image_id") or r.get("image_path", "")) for r in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("输入包含重复 image_id；请先在调用方去重或提供唯一 photo_id")
    if len(required) > count:
        raise ValueError("必选照片数量超过目标选片数量")
    if len(candidates) < count:
        raise ValueError(f"符合条件的照片只有 {len(candidates)} 张，少于目标数量 {count}")

    chosen = [r for r in candidates if str(r.get("image_id") or r.get("image_path", "")) in required]
    remaining = [r for r in candidates if r not in chosen]
    rng = random.Random(seed)
    vectors = ({str(r.get("image_id") or r.get("image_path", "")): _image_vector(r)
                for r in candidates} if mode == "greedy" else {})
    query_vector = _text_vector(query) if mode == "greedy" and query.strip() else None
    relevance = {key: float(np.dot(vector, query_vector)) if query_vector is not None else 0.0
                 for key, vector in vectors.items()}
    score_values = [float(r["aesthetic_score"]) for r in candidates]
    low, high = min(score_values), max(score_values)
    quality = {str(r.get("image_id") or r.get("image_path", "")):
               ((float(r["aesthetic_score"]) - low) / (high - low) if high > low else 1.0)
               for r in candidates}
    w_quality, w_relevance, w_diversity = weights
    trace = [{"image_id": key, "aesthetic_score": row["aesthetic_score"],
              "topic_similarity": round(relevance[key], 6) if query_vector is not None else None,
              "selection_score": None, "reason": "required"}
             for key, row in zip(ids, candidates) if key in required]
    while len(chosen) < count:
        if mode == "random":
            selected = rng.choice(remaining)
            candidate_scores = {}
        else:
            candidate_scores = {}
            for row in remaining:
                key = str(row.get("image_id") or row.get("image_path", ""))
                redundancy = max((float(np.dot(vectors[key], vectors[item["image_id"]]))
                                  for item in trace), default=0.0)
                candidate_scores[key] = (w_quality * quality[key]
                                         + w_relevance * relevance[key]
                                         - w_diversity * redundancy)
            selected = max(remaining, key=lambda row: candidate_scores[
                str(row.get("image_id") or row.get("image_path", ""))])
        remaining.remove(selected)
        chosen.append(selected)
        key = str(selected.get("image_id") or selected.get("image_path", ""))
        trace.append({"image_id": key, "aesthetic_score": selected["aesthetic_score"],
                      "topic_similarity": round(relevance[key], 6) if query_vector is not None else None,
                      "selection_score": candidate_scores.get(key),
                      "reason": mode})

    return {"method": mode, "clip_model": CLIP_MODEL, "query": query, "count": count,
            "selected": trace, "selected_photos": chosen, "skipped": skipped,
            "constraints_satisfied": True, "seed": seed if mode == "random" else None}


def select_photos(rows: Iterable[dict] | None = None, *, assessments=None, request=None, progress=None,
                  reasoning_mode="local", query: str = "", count: int = 4,
                  required_ids: Iterable[str] = (), excluded_terms: Iterable[str] = (),
                  weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
                  seed: int | None = 42) -> dict:
    """Pass request for V2.0. Legacy query/count calls retain V1 scoring."""
    if request is None and reasoning_mode != "local":
        raise ValueError("text 模式需要结构化 request")
    if assessments is not None:
        if rows is not None:
            raise ValueError("rows 和 assessments 只能传一项")
        rows = assessments
    if rows is None:
        raise ValueError("缺少照片分析结果")
    if request is not None:
        from src.modules.local_selection import LocalSelection
        if query or count != 4 or required_ids or excluded_terms or weights != (0.5,0.3,0.2) or seed != 42:
            raise ValueError("V2 选片参数请统一写入 request")
        return LocalSelection(rows, request, reasoning_mode=reasoning_mode, progress=progress).run()
    if len(weights) != 3 or any(value < 0 for value in weights):
        raise ValueError("weights 必须是三个非负数（质量、主题匹配、多样性惩罚）")
    return _choose(list(rows), query, count, set(map(str, required_ids)),
                   list(excluded_terms), weights, seed, "greedy")


def random_baseline(rows: Iterable[dict], *, count: int = 4,
                    required_ids: Iterable[str] = (), excluded_terms: Iterable[str] = (),
                    seed: int = 42) -> dict:
    """Reproducible random selection under the same hard constraints."""
    return _choose(list(rows), "", count, set(map(str, required_ids)),
                   list(excluded_terms), (0.0, 0.0, 0.0), seed, "random")


def aesthetic_top_k(rows: Iterable[dict], *, count: int = 4,
                    required_ids: Iterable[str] = (), excluded_terms: Iterable[str] = ()) -> dict:
    """Aesthetic-score baseline under the same hard constraints."""
    candidates, skipped = _eligible(rows, set(map(str, required_ids)), list(excluded_terms))
    required = set(map(str, required_ids))
    pinned = [r for r in candidates if str(r.get("image_id") or r.get("image_path", "")) in required]
    if len(pinned) > count or len(candidates) < count:
        raise ValueError("必选数量超过目标数量，或合格候选不足")
    rest = sorted((r for r in candidates if r not in pinned),
                  key=lambda row: float(row["aesthetic_score"]), reverse=True)
    selected = pinned + rest[:count - len(pinned)]
    return {"method": "aesthetic_top_k", "count": count,
            "selected": [{"image_id": str(r.get("image_id") or r.get("image_path", "")),
                          "aesthetic_score": r["aesthetic_score"]} for r in selected],
            "selected_photos": selected, "skipped": skipped, "constraints_satisfied": True}
