"""Local EXIF facts. Keep camera wall time even when its offset is unknown."""

import math
import re
from datetime import datetime

from PIL import Image


def _text(value):
    if isinstance(value, bytes):
        value = value.decode("utf8", errors="replace")
    return str(value or "").strip(" \x00") or None


def _number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None


def metadata(image: Image.Image) -> dict:
    exif = image.getexif()
    try:
        detail = exif.get_ifd(34665)
    except (OSError, ValueError, TypeError, SyntaxError):
        detail = {}

    def tag(code):
        return detail.get(code, exif.get(code))

    captured = None
    try:
        local = datetime.strptime(_text(tag(36867)) or "", "%Y:%m:%d %H:%M:%S")
        fraction = _text(tag(37521)) or ""
        if re.fullmatch(r"[0-9]+", fraction):
            local = local.replace(microsecond=int(fraction[:6].ljust(6, "0")))
        captured = local.isoformat()
        offset = _text(tag(36881)) or ""
        if re.fullmatch(r"[+-](?:0\d|1[0-4]):[0-5]\d", offset):
            captured += offset
    except ValueError:
        pass
    return {
        "captured_at": captured,
        "timestamp_source": "EXIF.DateTimeOriginal" if captured else None,
        "camera_make": _text(exif.get(271)),
        "camera_model": _text(exif.get(272)),
        "photographer": _text(exif.get(315)),
        "lens_model": _text(tag(42036)),
        "focal_length_mm": _number(tag(37386)),
        "aperture": _number(tag(33437)),
        "iso": _number(tag(34855)),
        "exposure_seconds": _number(tag(33434)),
    }
