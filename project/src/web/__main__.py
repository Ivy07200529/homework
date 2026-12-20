"""Loopback-only web demo. All expensive work runs in a single background queue."""

import argparse
import hashlib
import io
import json
import re
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps

from src import ROOT
from src.agent import album
from src.agent.conversation import recent_turns
from src.agent.workflow import SESSIONS, SHANGHAI, run_agent
from src.modules.assessment import write_json
from src.modules.preferences import matches

STATIC = Path(__file__).parent / "static"
IMPORTS = ROOT / ".local" / "web_imports"
TOKEN = secrets.token_hex(24)
QUEUE = ThreadPoolExecutor(max_workers=1)
STATUS = {}
LOCK = threading.Lock()
MEDIA = threading.BoundedSemaphore(3)
MAX_UPLOAD = 60 * 1024 * 1024


def folders():
    root = (ROOT / "photos").resolve()
    return {
        "dir_" + hashlib.sha256(p.name.encode()).hexdigest()[:16]: p.resolve()
        for p in sorted(root.glob("*"))
        if p.is_dir() and not p.is_symlink() and p.resolve().parent == root
    }


def locate(key):
    if key == "main":
        return (ROOT / "photos").resolve()
    if key.startswith("dir_") and key in (paths := folders()):
        return paths[key]
    if re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{8}", key):
        path = (IMPORTS / key).resolve()
        if path.parent == IMPORTS.resolve() and path.is_dir():
            return path
    raise ValueError("相册不存在")


def session(key):
    return "web_" + key


def read_json(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def current(key):
    return read_json(SESSIONS / session(key) / "current.json")


def media_path(key, uid):
    if not re.fullmatch("[0-9a-f]{64}", uid):
        raise ValueError("无效图片")
    root = locate(key)
    for name, entry in album.read(root).items():
        if entry["row"].get("image_id") == uid:
            p = Path(name)
            if (
                p.resolve().is_relative_to(root)
                and p.is_file()
                and album.fingerprint(p) == entry["stat"]
            ):
                return p
    raise ValueError("原图有变化，请刷新索引")


def jpeg(key, uid, large):
    p = media_path(key, uid)
    side = 1600 if large else 600
    dest = ROOT / ".local" / "web_preview" / f"{uid}-{side}.jpg"
    if not dest.exists():
        with MEDIA, Image.open(p) as im:
            im.draft("RGB", (side, side))
            thumb = ImageOps.exif_transpose(im).convert("RGB")
            thumb.thumbnail((side, side), Image.Resampling.LANCZOS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix("." + secrets.token_hex(6))
            thumb.save(tmp, "JPEG", quality=90)
            tmp.replace(dest)
    return dest.read_bytes()


def output_dir(key, stamp):
    if not re.fullmatch(r"\d{8}_\d{6}_\d{6}(?:_[0-9a-f]{8})?", stamp):
        raise ValueError("无效版本")
    folder = SESSIONS / session(key) / stamp
    if not (folder / "checkpoint.json").is_file():
        raise ValueError("没有此版本")
    return folder


def summary(report):
    if not report:
        return None
    folder = Path(report["out"])
    req = report["job"]["request"]
    return {
        "version": folder.name,
        "query": report["query"],
        "caption": (report.get("caption") or {}).get("caption"),
        "source": (report.get("caption") or {}).get("source"),
        "notes": report["notes"],
        "reasons": report["reasons"],
        "ids": [r["image_id"] for r in report["ordered"]],
        "locked": req["hard_constraints"]["required_ids"],
        "preferences": report.get("preferences", []),
        "groups": report.get("groups", {}),
        "post": (folder / "post/post.png").is_file(),
        "parent": bool(report.get("parent")),
        "seconds": round(sum(t["seconds"] for t in report["trace"]), 2),
    }


def state(key):
    root = locate(key)
    items = album.read(root)
    gallery = {}
    for name, e in items.items():
        r = e["row"]
        gallery.setdefault(
            r["image_id"],
            {
                "id": r["image_id"],
                "name": Path(name).name,
                "score": round(r["aesthetic_score"], 2),
                "time": r["metadata"]["captured_at"],
                "desc": r.get("description"),
                "critique": r.get("explanation"),
                "preserve": matches(r, "合照"),
                "w": r["width"],
                "h": r["height"],
            },
        )
    dirs = folders()
    albums = ["main", *dirs] + sorted(
        [p.name for p in IMPORTS.glob("*") if p.is_dir() and not p.is_symlink()], reverse=True
    )
    history = []
    for path in sorted((SESSIONS / session(key)).glob("*/checkpoint.json"), reverse=True)[:30]:
        h = read_json(path)
        history.append(
            {
                "version": path.parent.name,
                "query": h["query"],
                "count": len(h["ordered"]),
                "cover": h["ordered"][0]["image_id"],
                "post": (path.parent / "post/post.png").exists(),
            }
        )
    active = summary(current(key))
    if active and not set(active["ids"]).issubset(gallery):
        active = None
    return {
        "albums": albums,
        "folderNames": {k: p.name for k, p in dirs.items()},
        "photos": sorted(gallery.values(), key=lambda r: -r["score"]),
        "current": active,
        "history": history,
        "conversation": recent_turns(SESSIONS / session(key), root),
        "album_activity": read_json(SESSIONS / session(key) / "album_activity.json"),
        "status": STATUS.get(key, {}),
    }


def execute(key, kind, query, online, fresh):
    initial = STATUS[key]
    steps = []

    def update(msg):
        if msg not in steps:
            steps.append(msg)
        STATUS[key] = {**initial, "busy": True, "msg": msg, "steps": steps[:]}

    def show_context(context):
        nonlocal initial
        initial = {**initial, "context": context}
        STATUS[key] = {**STATUS[key], "context": context}

    root = locate(key)
    try:
        note = ""
        if kind == "index":
            stats = album.build(root, progress=update)
            note = f"预分析完成，{stats['indexed']} 张已入库，复用 {stats['reused']} 张。"
            if stats["errors"]:
                note += f" {len(stats['errors'])} 项异常：{stats['errors'][0][1][:140]}"
            write_json(
                SESSIONS / session(key) / "album_activity.json",
                {"status": "ok", "assistant": note, "activity": steps[:]},
            )
            ids = {item["row"]["image_id"] for item in album.read(root).values()}
            previous = current(key).get("ordered", [])
            if ids and (not previous or any(r["image_id"] not in ids for r in previous)):
                n = min(9, len(ids))
                query = f"选{n}张评分最高的" + (
                    "，连拍只留一张" if n == 9 and stats["indexed"] > 15 else ""
                )
                kind = "run"
                fresh = True
                online = False
                initial = {**initial, "query": query}
        if kind in ("run", "preview"):
            report = run_agent(
                query,
                session=session(key),
                photos=root,
                offline=not online,
                preview=kind == "preview",
                fresh=fresh,
                progress=update,
                on_context=show_context,
            )
            if report["status"] == "preview":
                STATUS[key] = {"busy": False, "plan": report["job"], "msg": "已解析，未执行选片。"}
                return
            note = report["message"] if report["status"] != "ok" else note
            if report["status"] == "ok" and not report["ordered"]:
                note = f"评分完成，记录保存在 {report['out']}"
        STATUS[key] = {"busy": False, "msg": note}
    except Exception as exc:
        STATUS[key] = {
            **initial,
            "busy": False,
            "msg": "任务中断：" + str(exc)[:280],
            "error": True,
            "steps": steps[:],
        }


def submit(key, kind, query="", online=False, fresh=False):
    locate(key)
    if kind not in ("index", "run", "preview") or (
        kind != "index" and not 0 < len(query.strip()) <= 3000
    ):
        raise ValueError("请填写一个有效的选片需求")
    with LOCK:
        if STATUS.get(key, {}).get("busy"):
            raise ValueError("当前相册正在处理，请稍候。")
        STATUS[key] = {"busy": True, "msg": "排队中", "query": query, "kind": kind, "steps": []}
        QUEUE.submit(execute, key, kind, query, online, fresh)


def upload(key, body):
    root = locate(key)
    if key == "main" or key.startswith("dir_") or STATUS.get(key, {}).get("busy"):
        raise ValueError("请使用新的导入相册")
    with Image.open(io.BytesIO(body)) as im:
        # Some cameras store a secondary frame in an otherwise ordinary JPG.
        suffix = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(im.format)
        if not suffix or im.width * im.height > 80_000_000:
            raise ValueError("仅接受 8000 万像素以内的 JPEG、PNG、WebP")
        im.verify()
    dest = root / (hashlib.sha256(body).hexdigest() + suffix)
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(body)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, mime="application/json", code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header(
            "Cache-Control", "private, max-age=600" if mime == "image/jpeg" else "no-store"
        )
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def handle_request(self, post=False):
        host = self.headers.get("Host")
        if host not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
            return self.send({}, code=403)
        path = urlsplit(self.path).path
        try:
            if not post and path == "/favicon.ico":
                return self.send(b"", "image/x-icon", 204)
            if post:
                if (
                    self.headers.get("X-Token") != TOKEN
                    or self.headers.get("Origin") != "http://" + host
                ):
                    return self.send({}, code=403)
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= (MAX_UPLOAD if path.startswith("/upload/") else 65536):
                    return self.send({"error": "文件过大或内容为空"}, code=413)
                body = self.rfile.read(size)
                if path == "/create":
                    key = datetime.now(SHANGHAI).strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(4)
                    (IMPORTS / key).mkdir(parents=True)
                    return self.send({"key": key})
                if path.startswith("/upload/"):
                    upload(path[8:], body)
                    return self.send({"ok": True})
                if path == "/job":
                    data = json.loads(body)
                    submit(
                        data["key"],
                        data["kind"],
                        data.get("query", ""),
                        data.get("online") is True,
                        data.get("fresh") is True,
                    )
                    return self.send({"ok": True})
            elif path == "/":
                return self.send(
                    (STATIC / "index.html").read_bytes().replace(b"__TOKEN__", TOKEN.encode()),
                    "text/html; charset=utf-8",
                )
            elif path in ("/style.css", "/app.js"):
                return self.send(
                    (STATIC / path[1:]).read_bytes(),
                    "text/css" if path.endswith("css") else "application/javascript",
                )
            else:
                parts = path.strip("/").split("/")
                key = parts[1]
                locate(key)
                if parts[0] == "state":
                    return self.send(state(key))
                if parts[0] == "progress":
                    return self.send(STATUS.get(key, {}))
                if parts[0] in ("thumb", "large"):
                    return self.send(jpeg(key, parts[2], parts[0] == "large"), "image/jpeg")
                if parts[0] == "post":
                    return self.send(
                        (output_dir(key, parts[2]) / "post/post.png").read_bytes(), "image/png"
                    )
                if parts[0] == "history":
                    return self.send(summary(read_json(output_dir(key, parts[2]) / "checkpoint.json")))
            self.send({}, code=404)
        except (ConnectionError, BrokenPipeError):
            pass
        except (
            OSError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            Image.DecompressionBombError,
        ) as exc:
            self.send({"error": str(exc)[:200]}, code=400)

    do_GET = handle_request

    def do_POST(self):
        self.handle_request(True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PhotoCurator 本机演示站")
    parser.add_argument("--port", type=int, default=8765)
    server = ThreadingHTTPServer(("127.0.0.1", parser.parse_args().port), Handler)
    print(f"http://127.0.0.1:{server.server_port}", flush=True)
    (ROOT / "photos").mkdir(exist_ok=True)
    submit("main", "index")
    server.serve_forever()
