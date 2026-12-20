"""Prepare small JPEGs serially and overlap only the external vision requests."""

import hashlib
import io
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock, Semaphore

from PIL import Image, ImageOps

from src.models import vlm_model as vlm
from src.modules import assessment

_decode = Semaphore(1)


def worker_count(workers=None):
    workers = int(os.getenv("PHOTO_VISION_WORKERS", "12")) if workers is None else workers
    if not 1 <= workers <= 24:
        raise ValueError("PHOTO_VISION_WORKERS 应为 1 到 24")
    return workers


def prepare(paths, workers=None, progress=print):
    workers = worker_count(workers)
    cfg = vlm.VisionConfig.read()
    cache = assessment.CACHE / "vision" / assessment.vision_version(cfg)
    start = time.monotonic()
    pending = {}
    results = {}
    lock = Lock()
    pause = 0
    active = peak = 0
    fatal = None
    for path in paths:
        path = Path(path)
        try:
            with path.open("rb") as stream:
                uid = hashlib.file_digest(stream, "sha256").hexdigest()
            dest = cache / (uid + ".json")
            if dest.exists() and valid_cache(dest):
                results[uid] = {"file": path.name, "cached": True}
            else:
                pending.setdefault(uid, path)
        except OSError as exc:
            results[str(path)] = {"file": path.name, "error": str(exc)}

    def one(uid, path):
        nonlocal pause, active, peak, fatal
        info = {"file": path.name, "attempts": []}
        if not cfg.key or fatal:
            return dict(info, error=fatal or "缺少 API Key")
        with _decode:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != uid:
                raise ValueError("照片已变化")
            with Image.open(io.BytesIO(data)) as im:
                im.draft("RGB", (1280, 1280))
                preview = ImageOps.exif_transpose(im).convert("RGB")
                preview.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            del data
        for attempt in range(3):
            while (delay := pause - time.monotonic()) > 0:
                time.sleep(delay + random.random())
            if fatal:
                return dict(info, error=fatal)
            t = time.monotonic()
            with lock:
                active += 1
                peak = max(active, peak)
            err = None
            try:
                result = vlm.analyze(preview, cfg)
            except vlm.VisionError as exc:
                err = str(exc)
                retry_after = getattr(exc, "retry_after", 0)
            finally:
                with lock:
                    active -= 1
            info["attempts"].append({"seconds": round(time.monotonic() - t, 3), "error": err})
            if not err:
                assessment.write_json(cache / (uid + ".json"), result)
                return dict(info, usage=result.get("usage"))
            if err.startswith(("HTTP 401", "HTTP 403", "HTTP 404")):
                fatal = err
            if err.startswith("HTTP 429"):
                with lock:
                    pause = max(pause, time.monotonic() + max(4 * 2**attempt, retry_after))
            malformed = err.startswith(("API 响应不符合", "响应缺少 output_text", "响应未完成"))
            if attempt == 2 or not (
                (malformed and attempt == 0)
                or err.startswith(("HTTP 429", "HTTP 5", "HTTP 408", "API 连接失败"))
            ):
                return dict(info, error=err)
            time.sleep(2**attempt + random.random())

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, k, p): k for k, p in pending.items()}
        for i, future in enumerate(as_completed(futures), 1):
            uid = futures[future]
            try:
                info = future.result()
            except (ValueError, OSError, RuntimeError, Image.DecompressionBombError) as e:
                info = {"file": pending[uid].name, "error": str(e)}
            results[uid] = info
            if progress and (i == 1 or i % 5 == 0 or i == len(pending) or info.get("error")):
                progress(
                    f"视觉分析 {i}/{len(pending)} · 峰值 {peak} · {time.monotonic() - start:.1f}s "
                    + info.get("error", "")
                )
    return {
        "model": cfg.model,
        "workers": workers,
        "peak": peak,
        "seconds": round(time.monotonic() - start, 3),
        "pending": len(pending),
        "errors": sum(bool(r.get("error")) for r in results.values()),
        "items": results,
    }


def valid_cache(path):
    import json

    try:
        data = json.loads(path.read_text(encoding="utf8"))
        return all(k in data for k in ("attributes", "description", "explanation"))
    except (ValueError, OSError, TypeError):
        return False


def merge(row, report, config):
    if row["status"] == "error":
        return row
    info = report["items"].get(row["image_id"], {})
    if row["status"] != "ok":
        path = (
            assessment.CACHE
            / "vision"
            / assessment.vision_version(config)
            / (row["image_id"] + ".json")
        )
        if path.exists() and valid_cache(path):
            import json

            extra = json.loads(path.read_text(encoding="utf8"))
            attrs = {**extra["attributes"], **row["attributes"]}
            row.update(
                extra, status="ok", attributes=attrs, usage=None, error=None, vision_model=config.model
            )
            row["cache_hit"]["vision"] = True
    if info.get("attempts"):
        row["vision_attempts"] = len(info["attempts"])
        row["cache_hit"]["vision"] = False
        row["usage"] = info.get("usage")
    if row["status"] != "ok":
        row.update(status="partial", error=info.get("error", "未找到视觉结果，照片可能已变化"))
    return row


def analyze_batch(paths, *, workers=None, progress=None):
    """Keep CPU model inference serial while API calls are in flight."""
    workers = worker_count(workers)
    config = vlm.VisionConfig.read()
    paths = list(paths)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare, paths, workers, progress)
        # Read visual results after the writer finishes replacing cache files.
        rows = assessment.assess_photos(paths)
        report = future.result()
    seen = set()
    for row in rows:
        if row.get("image_id") in seen:
            merge(row, {"items": {}}, config)
        else:
            merge(row, report, config)
            seen.add(row.get("image_id"))
    return rows, report
