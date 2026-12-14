"""Aesthetic Predictor V2.5 inference on CPU using local weights only."""
import math
from functools import lru_cache
from threading import Lock

from PIL import Image

from src import ROOT

MODEL_ID = "aesthetic-predictor-v2-5"
MODEL_DIR = ROOT / "models"
_inference_lock = Lock()


@lru_cache(maxsize=1)
def _load_model():
    head = MODEL_DIR / "aesthetic_predictor_v2_5.pth"
    for path in (head, MODEL_DIR / "model.safetensors", MODEL_DIR / "config.json",
                 MODEL_DIR / "preprocessor_config.json"):
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {path.name}，请运行 python scripts/download_models.py")

    from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip

    return convert_v2_5_from_siglip(
        predictor_name_or_path=str(head),
        encoder_model_name=str(MODEL_DIR),
        local_files_only=True,
        low_cpu_mem_usage=True,
    )


def predict(image: Image.Image) -> float:
    """Use one CPU inference at a time to bound memory in a shared process."""
    import torch

    with _inference_lock, torch.inference_mode():
        model, processor = _load_model()
        pixels = processor(images=image, return_tensors="pt").pixel_values
        score = model(pixels).logits.item()
    if not math.isfinite(score):
        raise ValueError("AP V2.5 返回非有限数值")
    return round(score, 4)
