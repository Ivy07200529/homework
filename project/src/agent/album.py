"""Incremental, per-directory manifests over the existing content caches."""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock

from src import ROOT
from src.assess import EXTENSIONS
from src.models import aesthetic_model, vlm_model
from src.modules.assessment import CACHE, assess_photos, vision_version, write_json
from src.modules.selection import FEATURE_CACHE, _image_vector
from src.modules.selection_request import category_match

DIRECTORY = ROOT / ".local" / "albums"


def files(album):
    return sorted(
        p
        for p in album.rglob("*")
        if p.suffix.lower() in EXTENSIONS and p.is_file() and p.resolve().is_relative_to(album)
    )


def fingerprint(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def location(album):
    return DIRECTORY / (hashlib.sha256(str(album).encode()).hexdigest() + ".json")


def read(album):
    try:
        data = json.loads(location(album).read_text(encoding="utf8"))
        if data["version"] == [
            aesthetic_model.MODEL_ID,
            vision_version(vlm_model.VisionConfig.read()),
            1,
        ]:
            # A later online turn can enrich a photo without rebuilding this album.
            for entry in data["items"].values():
                row = entry["row"]
                if row["status"] == "ok":
                    continue
                path = CACHE / "vision" / data["version"][1] / (row["image_id"] + ".json")
                if path.exists():
                    try:
                        extra = json.loads(path.read_text(encoding="utf8"))
                        attrs = {**extra["attributes"], **row["attributes"]}
                        row.update(extra, status="ok", attributes=attrs, usage=None, error=None)
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
            return data["items"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}


def lookup(items, path):
    entry = items.get(str(path))
    if entry and entry["stat"] == fingerprint(path):
        row = entry["row"]
        return dict(
            row, usage=None, cache_hit={"score": True, "vision": row["status"] == "ok", "index": True}
        )


def planning_evidence(album, query):
    """A small sample from the current index, without running models or exposing paths."""
    items = read(album)
    rows = {}
    for path, entry in items.items():
        try:
            row = lookup({path: entry}, Path(path))
        except OSError:
            continue
        if row and row.get("description"):
            rows[row["image_id"]] = row
    counts = Counter()
    samples = {}
    for row in rows.values():
        for term in ("樱花", "食物", "饮品", "人物", "建筑", "动物", "街景", "风景"):
            if category_match(row, term):
                counts[term] += 1
                samples.setdefault(term, row["description"][:90])
    terms = {
        query[i : i + 2]
        for i in range(len(query) - 1)
        if re.fullmatch(r"[\u4e00-\u9fff]{2}", query[i : i + 2])
    }
    ranked = sorted(
        rows.values(), key=lambda r: sum(t in r["description"] for t in terms), reverse=True
    )
    return {
        "indexed_files": len(items),
        "described_images": len(rows),
        "observed_categories": dict(counts),
        "category_examples": samples,
        "related_examples": [
            r["description"][:110] for r in ranked[:6] if any(t in r["description"] for t in terms)
        ],
    }


def build(album, *, vision=False, clip=True, progress=print, workers=None):
    album = Path(album).resolve()
    if not album.is_dir():
        raise ValueError("相册目录不存在")
    dest = location(album)
    dest.parent.mkdir(parents=True, exist_ok=True)
    config = vlm_model.VisionConfig.read()
    version = vision_version(config)
    with FileLock(str(dest) + ".lock", timeout=0), ThreadPoolExecutor(max_workers=1) as pool:
        previous = read(album)
        paths = files(album)
        if vision:
            from src.modules.vision_batch import merge, prepare, worker_count

            future = pool.submit(prepare, paths, worker_count(workers), progress)
        items = {}
        errors = []
        reused = 0
        for i, path in enumerate(paths, 1):
            try:
                start = fingerprint(path)
                row = lookup(previous, path)
                if row:
                    reused += 1
                else:
                    row = assess_photos([path], cached_vision=not vision)[0]
                if row["status"] == "error":
                    raise ValueError(row["error"])
                if clip:
                    try:
                        _image_vector(row)
                    except (ValueError, OSError, RuntimeError) as exc:
                        errors.append([path.name, f"CLIP 向量不可用，保留评分：{exc}"])
                if fingerprint(path) != start:
                    raise ValueError("建索引时原图发生变化")
                items[str(path)] = {"stat": start, "row": row}
            except (ValueError, OSError, RuntimeError) as exc:
                errors.append([path.name, str(exc)])
            if progress and (i == 1 or i % 5 == 0 or i == len(paths)):
                progress(f"相册预分析 {i}/{len(paths)} · 复用 {reused}")
        if vision:
            report = future.result()
            write_json(dest.with_suffix(".vision.json"), report)
            for name, entry in items.items():
                row = merge(entry["row"], report, config)
                if row["status"] == "partial":
                    errors.append([Path(name).name, row["error"]])
                    row["status"] = "score_only"
        stats = {
            "total": len(paths),
            "indexed": len(items),
            "reused": reused,
            "errors": errors,
            "vision": sum(e["row"]["status"] == "ok" for e in items.values()),
            "vectors": sum(
                (FEATURE_CACHE / (e["row"]["image_id"] + ".json")).exists() for e in items.values()
            ),
        }
        write_json(
            dest, {"version": [aesthetic_model.MODEL_ID, version, 1], "items": items, "stats": stats}
        )
        return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="预分析相册，默认只在本机运行")
    parser.add_argument("--photos", type=Path, default=ROOT / "photos")
    parser.add_argument(
        "--vision", action="store_true", help="向配置的视觉接口发送缺少缓存的照片缩略图，可能计费"
    )
    parser.add_argument("--no-clip", action="store_true", help="仅准备评分和元数据")
    parser.add_argument("--workers", type=int, choices=range(1, 25), help="并发视觉请求数，默认 12")
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.photos, vision=args.vision, clip=not args.no_clip, workers=args.workers),
            ensure_ascii=False,
        )
    )
