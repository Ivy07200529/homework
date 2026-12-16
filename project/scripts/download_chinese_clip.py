"""Download Chinese-CLIP for offline use; run from project/."""
import hashlib
from pathlib import Path

import requests

REPO = "OFA-Sys/chinese-clip-vit-base-patch16"
DEST = Path(__file__).resolve().parents[1] / "models" / REPO.split("/")[-1]


def fetch(host):
    meta = requests.get(f"{host}/api/models/{REPO}?blobs=true", timeout=15)
    meta.raise_for_status()
    info = meta.json()
    files = {f["rfilename"]: f for f in info["siblings"]}
    weight = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    names = ["config.json", "preprocessor_config.json", "vocab.txt"]
    names.extend(n for n in ("tokenizer_config.json", "special_tokens_map.json", "tokenizer.json")
                 if n in files)
    for name in names + [weight]:
        item = files[name]
        size = item["size"]
        digest = (item.get("lfs") or {}).get("sha256") or item["blobId"]
        target = DEST / name
        part = DEST / (name + ".part")

        def valid(path):
            if not path.exists() or path.stat().st_size != size:
                return False
            if len(digest) == 64:
                with path.open("rb") as stream:
                    return hashlib.file_digest(stream, "sha256").hexdigest() == digest
            return hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest() == digest

        if valid(target):
            continue
        url = f"{host}/{REPO}/resolve/{info['sha']}/{name}"
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if 0 < offset < size else {}
        print(name, size, flush=True)
        with requests.get(url, headers=headers, stream=True, timeout=(15, 75)) as r:
            r.raise_for_status()
            with part.open("ab" if r.status_code == 206 and headers else "wb") as out:
                for chunk in r.iter_content(1024 * 1024):
                    out.write(chunk)
        if not valid(part):
            raise ValueError(f"Checksum mismatch: {name}")
        part.replace(target)
    print("Verified", REPO, info["sha"])


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    for host in ("https://hf-mirror.com", "https://huggingface.co"):
        try:
            fetch(host)
            break
        except (requests.RequestException, ValueError, KeyError) as exc:
            print(host, type(exc).__name__, str(exc)[:110], flush=True)
    else:
        raise SystemExit("Download incomplete; retry to resume.")
