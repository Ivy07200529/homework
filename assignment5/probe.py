"""Paired occlusion on the full test split, holding the original prediction fixed."""
import numpy as np
import torch

from data import RUNS, read_split
from explain import grad_cam, rollout
from infer import preprocess, restore, write_json
from plots import COLORS, FIG, NAMES, plt, save

SEED, REPEATS, RESAMPLES = 20261227, 8, 2000
GROUPS = {"all": "All images", "correct": "Correct", "incorrect": "Incorrect", "mel": "True mel"}


def summary(drops):
    hot, cold = drops[:, :2].T
    random = drops[:, 2:].mean(1)
    diff = hot - random
    rng = np.random.default_rng(SEED + 2)
    # Resample images jointly across conditions, never count repeated masks as cases.
    means = rng.choice(diff, (RESAMPLES, len(diff)), replace=True).mean(1)
    return dict(n=len(diff), hot=float(hot.mean()), cold=float(cold.mean()),
                random=float(random.mean()), hot_minus_random=float(diff.mean()),
                ci95=np.quantile(means, [.025, .975]).tolist(),
                hot_gt_random=float((diff > 0).mean()), hot_positive=float((hot > 0).mean()),
                hot_gt_cold=float((hot > cold).mean()), hot_negative=float((hot < 0).mean()))


def trial(name, images, y, device, tie_order, random_cells):
    folder = RUNS / (name + "_s0")
    model, meta = restore(folder / "best.pt", device)
    inputs = preprocess(images, meta)
    with np.load(folder / "test_predictions.npz") as data:
        expected = data["probabilities"]
        assert np.array_equal(data["targets"], y)
    effects, tied, flat = [], np.zeros(2, dtype=int), 0
    for start in range(0, len(y), 128):
        sl = slice(start, start + 128)
        x = inputs[sl].to(next(model.parameters()))
        maps, probs, _ = (grad_cam if name == "cnn" else rollout)(model, x)
        np.testing.assert_allclose(probs.cpu().numpy(), expected[sl], atol=1e-6, rtol=0)
        scores = maps.flatten(1).cpu().numpy()
        # Shuffle before a stable sort so zero-valued ReLU ties have no corner bias.
        order = tie_order[sl]
        shuffled = np.take_along_axis(scores, order, axis=1)
        ranks = np.take_along_axis(order, np.argsort(shuffled, axis=1, kind="stable"), axis=1)
        values = np.take_along_axis(scores, ranks, axis=1)
        flat += int((values[:, 0] == values[:, -1]).sum())
        tied += (values[:, [4, -5]] == values[:, [5, -6]]).sum(0)
        with torch.no_grad():
            z = model(x)
            target = z.argmax(1, keepdim=True)
            assert np.array_equal(target.cpu().numpy().ravel(), expected[sl].argmax(1))
            baseline = z.gather(1, target)
            delta = []
            for cells in [ranks[:, :0], ranks[:, -5:], ranks[:, :5], *random_cells[:, sl]]:
                grid = torch.zeros((len(x), 49), dtype=torch.bool, device=device)
                grid.scatter_(1, torch.as_tensor(cells, device=device, dtype=torch.long), True)
                assert grid.sum().item() == len(x) * cells.shape[1]
                mask = grid.view(-1, 1, 7, 7).repeat_interleave(4, 2).repeat_interleave(4, 3)
                delta.append(baseline - model(x.masked_fill(mask, 0)).gather(1, target))
            effects.append(torch.cat(delta, dim=1).cpu().numpy())
    effects = np.vstack(effects)
    empty_error = float(np.max(np.abs(effects[:, 0])))
    assert np.isfinite(effects).all() and empty_error < 1e-9
    correct = expected.argmax(1) == y
    groups = [np.ones(len(y), dtype=bool), correct, ~correct, y == meta["classes"].index("mel")]
    result = {group: summary(effects[select, 1:]) for group, select in zip(GROUPS, groups)}
    result.update(empty_max_abs=empty_error, flat_maps=flat,
                  cold_boundary_ties=int(tied[0]), hot_boundary_ties=int(tied[1]))
    return result


def draw(result):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.75), layout="constrained")
    for ax, name, title in zip(axes, ("cnn", "vit"), ("Grad-CAM", "Rollout")):
        rows = [result[name][key] for key in GROUPS]
        ys = np.arange(len(rows))[::-1]
        ax.axvline(0, color="#6f8190", ls="--", lw=1.25)
        for y, row in zip(ys, rows):
            lo, hi = row["ci95"]
            ax.plot([lo, hi], [y, y], lw=2.6, color=COLORS[name], solid_capstyle="round")
            ax.scatter(row["hot_minus_random"], y, color=COLORS[name], s=50, edgecolor="white", zorder=3)
        ax.set_yticks(ys, [f"{label}  ({r['n']})" for label, r in zip(GROUPS.values(), rows)])
        ax.set_title(NAMES[name] + "  /  " + title, color=COLORS[name], loc="left")
        ax.set(ylim=(-.5, len(rows)-.5), xlabel="Extra logit drop vs. random  (95% CI)")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
    save(fig, "probe")


def run_probe(path=None, device="cuda"):
    images, y = read_split(path, "test")
    rng = np.random.default_rng(SEED)
    # Each control samples five distinct cells, allowing overlap with the hot/cold masks.
    random_cells = rng.random((REPEATS, len(y), 49)).argsort(axis=2)[:, :, :5].copy()
    tie_order = np.random.default_rng(SEED + 1).random((len(y), 49)).argsort(axis=1)
    result = dict(seed=SEED, repeats=REPEATS, bootstrap=RESAMPLES, model_seed=0,
                  mask="5 of 49 patches, normalized input set to zero",
                  delta="original predicted logit minus masked logit of the same class",
                  ci95="paired image bootstrap percentile interval for hot minus random mean")
    for name in ("cnn", "vit"):
        result[name] = trial(name, images, y, device, tie_order, random_cells)
    FIG.mkdir(exist_ok=True)
    draw(result)
    write_json(FIG / "probe.json", result)
    return result


if __name__ == "__main__":
    print(run_probe())
