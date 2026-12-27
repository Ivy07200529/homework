"""Paired 7 x 7 Grad-CAM and residual attention rollout on the test split."""
import argparse
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data import HERE, RUNS, read_split
from infer import preprocess, restore, write_json


def grad_cam(model, x):
    """Differentiate each predicted logit w.r.t. the last post-ReLU map."""
    saved = {}

    def capture(_module, _args, out):
        saved["features"] = out.detach()
        out.register_hook(lambda g: saved.update(gradient=g.detach()))

    handle = model.features.register_forward_hook(capture)
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        logits = model(x)
        pred = logits.argmax(1)
        logits.gather(1, pred[:, None]).sum().backward()
    finally:
        handle.remove()
    features, gradient = saved["features"], saved["gradient"]
    assert features.shape[2:] == (7, 7)
    weights = gradient.mean((2, 3), keepdim=True)
    raw = (features * weights).sum(1)
    heat = F.relu(raw)
    # GAP + linear gives an independent closed-form check of every gradient.
    expected = model.fc.weight.detach()[pred, :, None, None] / 49
    diagnostics = {
        "relu_max_error": (heat - torch.where(raw > 0, raw, 0.)).abs().max().item(),
        "gradient_max_error": (gradient - expected).abs().max().item(),
        "reconstruction_max_error": (raw.sum((1, 2)) + model.fc.bias.detach()[pred]
                                     - logits.detach().max(1).values).abs().max().item(),
        "negative_cells": int((raw < 0).sum()),
    }
    assert max(v for k, v in diagnostics.items() if k.endswith("error")) < 1e-9
    return heat, logits.detach().softmax(1), diagnostics


@torch.no_grad()
def rollout(model, x):
    """CLS-to-patch paths, including the residual at each layer."""
    model.eval()
    logits, layers = model(x, return_attention=True)
    identity = torch.eye(50, dtype=x.dtype, device=x.device)
    product = identity.expand(len(x), -1, -1)
    assert len(layers) == 4
    for attention in layers:
        assert attention.shape == (len(x), 4, 50, 50)
        transition = 0.5 * (attention.mean(dim=1) + identity)
        product = transition @ product
    row_error = (product.sum(-1) - 1).abs().max().item()
    assert row_error < 1e-9
    return product[:, 0, 1:].reshape(-1, 7, 7), logits.softmax(1), row_error


def upsample(maps):
    h = F.interpolate(maps[:, None], size=(28, 28), mode="bilinear",
                      align_corners=False)[:, 0]
    h = h - h.amin((1, 2), keepdim=True)
    return (h / h.amax((1, 2), keepdim=True).clamp_min(1e-15)).cpu().numpy()


def paired_indices(cnn, vit, y):
    good = (cnn.argmax(1) == y) & (vit.argmax(1) == y)
    high = good & (cnn.max(1) >= .80) & (vit.max(1) >= .80)
    low = good & (cnn.max(1) < .60) & (vit.max(1) < .60)
    wrong = (cnn.argmax(1) != y) & (vit.argmax(1) != y)
    chosen = []
    for mask, classes in [(high, [5, 4]), (low, [1, 4]), (wrong, [4, 3])]:
        for label in classes:
            indices = np.setdiff1d(np.flatnonzero(mask & (y == label)), chosen)
            if not len(indices):
                indices = np.setdiff1d(np.flatnonzero(mask), chosen)
            if not len(indices):
                raise ValueError("Insufficient paired examples for this confidence stratum")
            chosen.append(int(indices[0]))
    assert len(set(chosen)) == 6
    return chosen


def triptych(path, image, heat, caption, method):
    fig = plt.figure(figsize=(7.35, 3), facecolor="white")
    fig.text(.035, .906, method, color="#155965", size=13, weight="bold")
    fig.text(.966, .906, caption, ha="right", color="#182e46", size=11)
    for j, (left, name) in enumerate(zip((.035, .342, .675), ("Input", "Attribution", "Overlay  40%"))):
        ax = fig.add_axes([left, .145, .282, .69])
        if j != 1:
            ax.imshow(image, interpolation="nearest")
        if j:
            im = ax.imshow(heat, cmap="inferno", vmin=0, vmax=1,
                           alpha=1.0 if j == 1 else .4, interpolation="nearest")
            if j == 1:
                cb = fig.colorbar(im, cax=fig.add_axes([.633, .145, .012, .69]), ticks=[0, 1])
                cb.ax.tick_params(labelsize=8, length=0, pad=2)
                cb.outline.set_visible(False)
        ax.set_axis_off()
        ax.text(.5, -.125, name, transform=ax.transAxes, ha="center", color="#465768", size=10)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def position_control(path, ids, images, vit, nopos):
    fig, axes = plt.subplots(3, len(ids), figsize=(10.8, 5.2))
    for j, i in enumerate(ids):
        axes[0, j].imshow(images[i], interpolation="nearest")
        axes[0, j].set_title(f"#{i}", size=11, color="#183b56")
        for row, heat in enumerate((vit[j], nopos[j]), 1):
            im = axes[row, j].imshow(heat, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
        for ax in axes[:, j]:
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ax, title in zip(axes[:, 0], ["Input", "Learned PE", "Zero PE"]):
        ax.set_ylabel(title, fontsize=11, color="#155965")
    fig.subplots_adjust(left=.055, right=.916, top=.92, bottom=.035, hspace=.09, wspace=.06)
    fig.colorbar(im, cax=fig.add_axes([.935, .05, .012, .55]), ticks=[0, .5, 1])
    fig.savefig(path, dpi=140)
    plt.close(fig)


def make_explanations(data=None, device="cuda", include_control=True):
    output = HERE / "figures"
    output.mkdir(exist_ok=True)
    images, y = read_split(data, "test")
    saved = []
    for key in ("cnn_s0", "vit_s0"):
        with np.load(RUNS / key / "test_predictions.npz") as arr:
            assert np.array_equal(arr["targets"], y)
            saved.append(arr["probabilities"])
    ids = paired_indices(*saved, y)
    cnn, cmeta = restore(RUNS / "cnn_s0/best.pt", device)
    vit, vmeta = restore(RUNS / "vit_s0/best.pt", device)
    classes = cmeta["classes"]
    assert classes == vmeta["classes"]
    x = preprocess(images[ids], cmeta).to(next(cnn.parameters()))
    cnn_grid, cp, checks = grad_cam(cnn, x)
    vit_grid, vp, row_error = rollout(vit, x)
    for actual, expected in zip((cp, vp), saved):
        assert np.max(np.abs(actual.cpu().numpy() - expected[ids])) < 1e-6
    zero_map, zero_prob, _ = grad_cam(cnn, torch.zeros_like(x[:1]))
    # A spatially constant first layer need not remain constant through
    # further zero-padded convolutions after BatchNorm. Test padding only
    # on a separate copy and leave the actual classifier untouched.
    control = deepcopy(cnn)
    for layer in control.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.padding_mode = "replicate"
    constant, control_prob, _ = grad_cam(control, torch.zeros_like(x[:1]))
    checks.update(zero_min=zero_map.min().item(), zero_max=zero_map.max().item(),
                  zero_std=zero_map.std(unbiased=False).item(),
                  zero_class=classes[int(zero_prob.argmax())],
                  replicate_std=constant.std(unbiased=False).item(),
                  replicate_class=classes[int(control_prob.argmax())],
                  sample_mean_range=(cnn_grid.amax((1, 2)) - cnn_grid.amin((1, 2))).mean().item(),
                  rollout_row_error=row_error)
    a, b = upsample(cnn_grid), upsample(vit_grid)
    rows = []
    for j, idx in enumerate(ids):
        ac, av = [grid[j].cpu().numpy().ravel() for grid in (cnn_grid, vit_grid)]
        row = dict(index=idx, truth=classes[int(y[idx])],
                   correlation=float(np.corrcoef(ac, av)[0, 1]) if ac.std() * av.std() else None,
                   top5_overlap=len(set(ac.argsort()[-5:]) & set(av.argsort()[-5:])))
        for key, desc, prob, heat, grid in (
                ("cnn", "CNN  /  Grad-CAM", saved[0][idx], a[j], ac),
                ("vit", "ViT  /  Rollout", saved[1][idx], b[j], av)):
            label = classes[int(prob.argmax())]
            caption = f"#{idx}    true {row['truth']}    pred {label}   {prob.max():.1%}"
            triptych(output / f"{key}_{j+1}.png", images[idx], heat, caption, desc)
            row[key] = dict(pred=label, confidence=float(prob.max()),
                            top=grid.argsort()[-5:][::-1].tolist(),
                            peak_rc=(np.array(divmod(int(grid.argmax()), 7)) + 1).tolist())
        rows.append(row)
    if include_control:
        no_pos, meta = restore(RUNS / "vit_nopos/best.pt", device)
        assert not meta["config"]["position"] and torch.count_nonzero(no_pos.pos_embed) == 0
        nopos_grid, _, err = rollout(no_pos, x)
        checks["zero_pe_row_error"] = err
        position_control(output / "position.png", ids, images, b, upsample(nopos_grid))
        # Permute the 49 patches without changing any within-patch pixels.
        patches = F.unfold(x, 4, stride=4)
        perm = torch.randperm(49, generator=torch.Generator().manual_seed(0)).to(x.device)
        shuffled = F.fold(patches[:, :, perm], (28, 28), 4, stride=4)
        for key, model, grid in [("learned", vit, vit_grid), ("frozen_zero", no_pos, nopos_grid)]:
            recovered, _, _ = rollout(model, shuffled)
            error = (recovered.flatten(1)[:, perm.argsort()] - grid.flatten(1)).abs()
            checks[key + "_permutation_error"] = error.max().item()
    result = {"checks": checks, "cases": rows}
    write_json(output / "attribution.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(make_explanations(args.data, args.device))
