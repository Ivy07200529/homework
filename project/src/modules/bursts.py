"""Detect likely burst pairs using CLIP followed by low-resolution spatial agreement."""

import numpy as np
from PIL import Image, ImageOps


def thumbnail(path):
    with Image.open(path) as im:
        im.draft("RGB", (100, 100))
        small = ImageOps.exif_transpose(im).convert("RGB").resize((24, 24))
        return np.asarray(small, dtype=np.float32).ravel()


def similar_frames(a, b):
    distance = float(np.abs(a - b).mean())
    if distance <= 5:
        return True
    x, y = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    correlation = float(x @ y / norm) if norm else 0.0
    return correlation >= 0.80 or (correlation >= 0.50 and distance <= 30)


def near_pairs(rows, pool, vector):
    if len(pool) < 2:
        return
    vectors = np.stack([vector(rows[i]) for i in pool])
    small = {}
    # Block the cosine product to bound temporary memory on larger albums.
    for offset in range(0, len(pool), 128):
        similarities = vectors[offset : offset + 128] @ vectors.T
        for a, b in zip(*np.where(similarities >= 0.92)):
            if a + offset <= b:
                continue
            i, j = pool[a + offset], pool[b]
            for k in (i, j):
                if k not in small:
                    small[k] = thumbnail(rows[k]["image_path"])
            if similar_frames(small[i], small[j]):
                yield i, j
