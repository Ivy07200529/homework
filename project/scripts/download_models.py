"""Download and verify the local PhotoCurator weights. Requires requests."""
import hashlib
import time
from pathlib import Path

import requests

MODELS = Path(__file__).resolve().parents[1] / "models"
ENCODERS = [
    "https://modelscope.cn/models/google/siglip-so400m-patch14-384/resolve/master/",
    "https://huggingface.co/google/siglip-so400m-patch14-384/resolve/9fdffc58afc957d1a03a25b10dba0329ab15c2a3/",
]
HEAD = "https://raw.githubusercontent.com/discus0434/aesthetic-predictor-v2-5/main/models/"
FILES = {
    "aesthetic_predictor_v2_5.pth": (2644834, "a6caf256b3dc434273c98dcb12f6bf17c5d4fc647d8df11f038386923dd06220"),
    "config.json": (576, "adc04928d8fd19a61822584fe0cf2e813e5ebac17f3e49fb1ea096860ae6457b"),
    "preprocessor_config.json": (368, "f59da2f87c3cd079bd4f8f3037e81b277c60c498e279a8020331f67a5a3157e8"),
    "model.safetensors": (3511950624, "ea2abad2b7f8a9c1aa5e49a244d5d57ffa71c56f720c94bc5d240ef4d6e1d94a"),
}


def verified(path, size, digest):
    if not path.exists() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download(name, size, digest):
    target = MODELS / name
    if verified(target, size, digest):
        print("Verified", name)
        return
    part = target.with_suffix(target.suffix + ".part")
    sources = [HEAD] if name.endswith(".pth") else ENCODERS
    for attempt in range(6):
        if verified(part, size, digest):
            break
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            part.unlink()
            offset = 0
        print(f"{name}: {offset:,} / {size:,}", flush=True)
        url = sources[attempt % len(sources)] + name
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(12, 60)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected byte range")
                else:
                    offset = 0
                with part.open("ab" if offset else "wb") as out:
                    for chunk in response.iter_content(1024 * 1024):
                        out.write(chunk)
        except (requests.RequestException, ValueError) as error:
            print("Retrying", name, type(error).__name__, flush=True)
            time.sleep(2)
    else:
        if not verified(part, size, digest):
            raise RuntimeError(f"{name} 下载或校验失败，请重新运行下载命令。")
    part.replace(target)
    print("Verified", name, flush=True)


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    for filename, values in FILES.items():
        download(filename, *values)
