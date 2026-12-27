"""Train from scratch. Run all jobs in one process to reuse the four PIL workers."""
import argparse
import csv
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn

from ablations import plan, subset
from data import (CLASSES, MEAN, STD, RUNS, mask_input, next_seed, normalized,
                  read_split, training_loader)
from models import build

CONFIG = {
    "cnn": dict(widths=(48, 96, 192), classes=7),
    "mlp": dict(hidden=256, classes=7),
    "vit": dict(patch=4, dim=128, depth=4, heads=4, classes=7, position=True)
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def schedule(step, batches):
    warmup = batches * 3
    if step < warmup:
        return (step + 1) / warmup
    return (1 + math.cos(math.pi * ((step - warmup) / (37 * batches)))) / 2


@torch.no_grad()
def validate(model, images, y, mask):
    from sklearn.metrics import f1_score
    model.eval()
    # Validation tensors are cached, but consume the reference validation
    # iterator's base seed once, before the next epoch is shuffled.
    next_seed()
    preds = torch.cat([model(mask_input(b, mask)).argmax(1)
                       for b in images.split(256)]).cpu().numpy()
    return float(np.mean(preds == y)), float(f1_score(y, preds, average="macro"))


def fit(name, loader, validation, device):
    model_name, seed, pct, mask, override = plan()[name]
    seed_everything(seed)
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    config = {**CONFIG[model_name], **override}
    loader.sampler.indices = subset(pct)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    net = build(model_name, config).to(device)
    params = sum(p.numel() for p in net.parameters())
    print(f"{name}: {params} params, n={len(loader.sampler)}, {len(loader)} batches, {device}", flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: schedule(t, len(loader)))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = -1
    start = time.perf_counter()
    with (folder / "log.csv").open("w", encoding="utf-8", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "val_acc", "val_macro_f1", "lr", "seconds"])
        for epoch in range(1, 41):
            begin = time.perf_counter()
            net.train()
            running = torch.zeros((), device=device)
            for inputs, targets in loader:
                x = mask_input(inputs.to(device, non_blocking=True), mask)
                y = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp):
                    loss = loss_fn(net(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                running += loss.detach()
            val_acc, score = validate(net, *validation, mask)
            if score > best:
                best, best_epoch = score, epoch
                checkpoint = dict(state_dict=net.state_dict(), model=model_name, config=config,
                                  classes=CLASSES, mean=MEAN, std=STD, seed=seed, mask=mask,
                                  percent=pct, best_epoch=epoch, best_val_macro_f1=score)
                torch.save(checkpoint, folder / "best.pt")
            seconds = time.perf_counter() - begin
            avg_loss = running.item() / len(loader)
            writer.writerow([epoch, avg_loss, val_acc, score, scheduler.get_last_lr()[0], seconds])
            log.flush()
            if epoch <= 2 or epoch % 5 == 0:
                print(f"  {name} {epoch:2d} loss={avg_loss:.4f} val-F1={score:.4f} "
                      f"best={best:.4f}@{best_epoch} time={time.perf_counter()-start:.1f}s", flush=True)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if amp else None
    summary = dict(model=model_name, seed=seed, percent=pct, mask=mask, params=params,
                   best_epoch=best_epoch, best_val_macro_f1=best, train_seconds=elapsed,
                   peak_mib=peak, device=torch.cuda.get_device_name(device) if amp else "CPU",
                   amp=amp, torch_version=str(torch.__version__), workers=4)
    (folder / "training.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  finished {name} in {elapsed:.2f}s; peak={peak} MiB", flush=True)


def train_jobs(path=None, names=None, resume=False, device="cuda"):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install a CUDA-enabled PyTorch build.")
    torch.set_num_threads(1)
    print("Training on", torch.cuda.get_device_name(device) if device.type == "cuda" else device,
          "torch", torch.__version__, flush=True)
    loader = training_loader(path)
    vx, vy = read_split(path, "val")
    validation = normalized(vx).to(device), vy
    for name in names or plan():
        folder = RUNS / name
        if resume and (folder / "training.json").exists() and (folder / "best.pt").exists():
            continue
        (folder / "training.json").unlink(missing_ok=True)
        fit(name, loader, validation, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data")
    parser.add_argument("--jobs", nargs="+", choices=plan())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    train_jobs(args.data, args.jobs, args.resume, args.device)
