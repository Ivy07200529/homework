"""Rebuild classifiers only from checkpoints. No dependency on train.py."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)

from data import HERE, RUNS, mask_input, normalized, read_split
from models import build


def restore(ckpt, device="cuda"):
    meta = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = build(meta["model"], meta["config"])
    model.load_state_dict(meta["state_dict"], strict=True)
    # A different convolution kernel at a different batch size can exceed
    # the 1e-6 probability tolerance in TF32 or even FP32.
    model = model.eval().double().to(device)
    return model, meta


def preprocess(images, meta):
    return mask_input(normalized(images, meta["mean"], meta["std"]), meta["mask"])


@torch.no_grad()
def logits(model, inputs, batch_size=256):
    model.eval()
    param = next(model.parameters())
    output = [model(batch.to(param)) for batch in inputs.split(batch_size)]
    return torch.cat(output).cpu().numpy()


def fit_temperature(val_logits, val_y):
    # Only validation labels enter this scalar optimization.
    def nll(log_t):
        lp = log_softmax(val_logits / np.exp(log_t), axis=1)
        return -lp[np.arange(len(val_y)), val_y].mean()
    result = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    if not result.success:
        raise RuntimeError(result.message)
    return float(np.exp(result.x))


def reliability(prob, y):
    confidence = prob.max(axis=1)
    correct = prob.argmax(axis=1) == y
    bins = np.searchsorted(np.linspace(0, 1, 16)[1:], confidence, side="left")
    points = []
    for i in range(15):
        take = bins == i
        if take.any():
            points.append((i, int(take.sum()), float(confidence[take].mean()),
                           float(correct[take].mean())))
    ece = sum(n * abs(conf - acc) for _, n, conf, acc in points) / len(y)
    return points, float(ece)


def risk_curve(prob, y):
    order = np.argsort(-prob.max(axis=1), kind="stable")
    mistakes = (prob.argmax(axis=1) != y)[order]
    k = np.arange(1, len(y) + 1)
    return k / len(y), mistakes.cumsum() / k, order


def evaluate(prob, y, classes):
    pred = prob.argmax(axis=1)
    ids = list(range(len(classes)))
    recall = recall_score(y, pred, average=None, labels=ids, zero_division=0)
    f1 = f1_score(y, pred, average=None, labels=ids, zero_division=0)
    bacc = float(balanced_accuracy_score(y, pred))
    macro = float(f1_score(y, pred, average="macro", labels=ids, zero_division=0))
    assert abs(recall.mean() - bacc) < 1e-12 and abs(f1.mean() - macro) < 1e-12
    mel = classes.index("mel")
    positives = y == mel
    detect = prob[:, mel] >= 0.5
    coverage, risk, order = risk_curve(prob, y)
    k = int(0.8 * len(y))
    accepted = order[:k]
    accepted_mel = accepted[y[accepted] == mel]
    bins, ece = reliability(prob, y)
    return dict(acc=float(np.mean(pred == y)), bacc=bacc, macro_f1=macro,
                per_class_recall=recall.tolist(), per_class_f1=f1.tolist(),
                confusion=confusion_matrix(y, pred, labels=ids).tolist(),
                auc_ovr=float(roc_auc_score(y, prob, multi_class="ovr", average="macro")),
                auc_mel=float(roc_auc_score(positives, prob[:, mel])),
                mel_sensitivity=float(detect[positives].mean()),
                mel_specificity=float((~detect[~positives]).mean()),
                ece=ece, bins=bins, mean_confidence=float(prob.max(1).mean()),
                coverage_lt10=float(coverage[risk < .10].max(initial=0)),
                risk_at60=float(risk[int(.6 * len(y)) - 1]),
                positive_at80=int((pred[accepted] == mel).sum()),
                referrals_at80=int(len(y)-k + (pred[accepted] == mel).sum()),
                risk_at80=float(risk[k - 1]), accepted_mel_at80=len(accepted_mel),
                missed_mel_at80=int((pred[accepted_mel] != mel).sum()))


def csv_bytes(prob, classes):
    assert np.isfinite(prob).all() and np.max(abs(prob.sum(1) - 1)) < 1e-5
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["index", *["prob_" + c for c in classes], "pred", "confidence"])
    for i, row in enumerate(prob):
        label = int(row.argmax())
        w.writerow([i, *[f"{v:.12f}" for v in row], label, f"{row[label]:.12f}"])
    return buf.getvalue().encode("ascii")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def infer(ckpt, path=None, split="test", out=None, device="cuda", batch_size=256, check=False):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model, meta = restore(ckpt, device)
    val_images, val_y = read_split(path, "val")
    val_logits = logits(model, preprocess(val_images, meta), batch_size)
    temperature = fit_temperature(val_logits, val_y)
    images, y = read_split(path, split)
    inputs = preprocess(images, meta)
    # Above validation pass warms up the GPU. The CPU copy synchronizes it.
    start = perf_counter()
    z = logits(model, inputs, batch_size)
    prob = softmax(z, axis=1)
    elapsed = perf_counter() - start
    result = evaluate(prob, y, meta["classes"])
    calibrated = softmax(z / temperature, axis=1)
    bins_t, ece_t = reliability(calibrated, y)
    assert np.array_equal(calibrated.argmax(1), prob.argmax(1))
    csv_data = csv_bytes(prob, meta["classes"])
    result.update(model=meta["model"], seed=meta["seed"], classes=meta["classes"],
                  best_epoch=meta["best_epoch"], best_val_macro_f1=meta["best_val_macro_f1"],
                  params=sum(p.numel() for p in model.parameters()), split=split, n=len(y),
                  device=torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else "CPU",
                  dtype="float64", temperature=temperature, ece_scaled=ece_t, bins_scaled=bins_t,
                  images_per_second=len(y) / elapsed, csv_sha256=hashlib.sha256(csv_data).hexdigest())
    if check:
        again = softmax(logits(model, inputs, batch_size), axis=1)
        other_size = 37 if batch_size != 37 else 256
        other = softmax(logits(model, inputs, other_size), axis=1)
        result["repeat_identical"] = csv_data == csv_bytes(again, meta["classes"])
        result["batch_max_abs"] = float(np.max(abs(prob - other)))
        assert result["repeat_identical"] and result["batch_max_abs"] < 1e-6
    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(csv_data)
    return result, prob, y


def infer_jobs(names, path=None, device="cuda"):
    metrics = {}
    for name in names:
        folder = RUNS / name
        core = "_s" in name
        out = (HERE / "preds" if name in {"cnn_s0", "vit_s0"} else folder) / (name + ".csv")
        result, prob, y = infer(folder / "best.pt", path, out=out, device=device, check=core)
        np.savez(folder / "test_predictions.npz", probabilities=prob, targets=y)
        training = folder / "training.json"
        if training.exists():
            result["training"] = json.loads(training.read_text(encoding="utf-8"))
        write_json(folder / "metrics.json", result)
        metrics[name] = result
        print(f"{name:12s} acc={result['acc']:.4f} F1={result['macro_f1']:.4f} "
              f"ECE={result['ece']:.4f} -> {result['ece_scaled']:.4f}", flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    scores, _, _ = infer(args.ckpt, args.data, args.split, args.out, args.device,
                          args.batch_size, args.check)
    metric_path = args.out.parent / args.out.stem / "metrics.json"
    write_json(metric_path, scores)
    print(metric_path, scores["macro_f1"], scores["images_per_second"], "images/s")
