"""Fixed experimental design. No hyperparameter search on test data."""
import numpy as np


def plan():
    runs = {}
    for seed in range(3):
        for model in ("cnn", "vit", "mlp"):
            runs[f"{model}_s{seed}"] = (model, seed, 100, "full", {})
    runs["mlp_wide"] = ("mlp", 0, 100, "full", {"hidden": 512})
    for percent in (10, 25, 50):
        for model in ("mlp", "cnn", "vit"):
            runs[f"{model}_n{percent}"] = (model, 0, percent, "full", {})
    runs["vit_nopos"] = ("vit", 0, 100, "full", {"position": False})
    for mode in ("border", "center"):
        runs[f"cnn_{mode}"] = ("cnn", 0, 100, mode, {})
    # Preserve all seed-0 filenames and add matched repetitions of each control.
    controls = {key: value for key, value in runs.items() if "_s" not in key}
    for seed in (1, 2):
        for key, (model, _, fraction, mask, options) in controls.items():
            runs[f"{key}_r{seed}"] = (model, seed, fraction, mask, options)
    return runs


def repeats(key):
    return [key, key + "_r1", key + "_r2"]


def subset(percent, size=7007):
    # Use prefixes of one permutation. Keep original order in each subset
    # so the 100% point is exactly the existing seed-0 run.
    order = np.random.default_rng(0).permutation(size)
    return np.sort(order[:round(size * percent / 100)])
