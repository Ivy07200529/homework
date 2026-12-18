"""Detect likely burst pairs using CLIP followed by low-resolution spatial agreement."""

from datetime import datetime

import numpy as np
from PIL import Image, ImageOps


def thumbnail(path):
    with Image.open(path) as im:
        im.draft("RGB", (100, 100))
        small = ImageOps.exif_transpose(im).convert("RGB").resize((24, 24))
        return np.asarray(small, dtype=np.float32).ravel()


def close_capture(left, right):
    """Use camera times only. Import times often collapse unrelated events."""
    a, b = (r.get("metadata") or {} for r in (left, right))
    if not a.get("camera_model") or a["camera_model"] != b.get("camera_model"):
        return False
    try:
        delta = datetime.fromisoformat(a["captured_at"]) - datetime.fromisoformat(b["captured_at"])
    except (KeyError, ValueError, TypeError):
        return False
    return abs(delta.total_seconds()) <= 120


def similar_frames(a, b, *, nearby=False):
    distance = float(np.abs(a - b).mean())
    if distance <= 5:
        return True
    x, y = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    correlation = float(x @ y / norm) if norm else 0.0
    return (
        correlation >= 0.80
        or (correlation >= 0.50 and distance <= 30)
        # Exposure changes should not defeat a spatial match within a short sequence.
        or (nearby and correlation >= 0.45)
    )


def near_pairs(rows, pool, vector):
    if len(pool) < 2:
        return
    vectors = np.stack([vector(rows[i]) for i in pool])
    small = {}
    # Block the cosine product to bound temporary memory on larger albums.
    for offset in range(0, len(pool), 128):
        similarities = vectors[offset : offset + 128] @ vectors.T
        for a, b in zip(*np.where(similarities >= 0.90)):
            if a + offset <= b:
                continue
            i, j = pool[a + offset], pool[b]
            nearby = close_capture(rows[i], rows[j])
            if nearby and similarities[a, b] >= 0.96:
                yield i, j
                continue
            if not nearby and similarities[a, b] < 0.92:
                continue
            for k in (i, j):
                if k not in small:
                    small[k] = thumbnail(rows[k]["image_path"])
            if similar_frames(small[i], small[j], nearby=nearby):
                yield i, j
