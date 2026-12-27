"""Paired, class-stratified image bootstrap conditional on the nine fitted models."""
import json

import numpy as np

from plots import CLASSES, COLORS, FIG, INK, NAMES, RUNS, plt, save

REPLICATES = 2000
SEED = 20261227


def compare_models(metrics):
    predictions, y = {}, None
    for model in NAMES:
        for seed in range(3):
            key = f"{model}_s{seed}"
            with np.load(RUNS / key / "test_predictions.npz") as data:
                if y is None:
                    y = data["targets"]
                np.testing.assert_array_equal(y, data["targets"])
                predictions[key] = data["probabilities"].argmax(1)

    # Row zero is the original test set. Each subsequent row is shared by
    # all architectures and seeds, with each true class kept at its own size.
    rng = np.random.default_rng(SEED)
    k = len(CLASSES)
    counts = np.bincount(y, minlength=k)
    matrices = {key: np.zeros((REPLICATES + 1, k, k), dtype=np.int32) for key in predictions}
    offsets = k * np.arange(REPLICATES + 1)[:, None]
    for c in range(k):
        ids = np.flatnonzero(y == c)
        draws = rng.choice(ids, (REPLICATES, len(ids)), replace=True)
        rows = np.vstack((ids, draws))
        for key, pred in predictions.items():
            bins = offsets + pred[rows]
            hist = np.bincount(bins.ravel(), minlength=(REPLICATES + 1) * k)
            matrices[key][:, c, :] = hist.reshape(-1, k)

    # Compute F1 for each fitted model first. Pooling the confusion
    # matrices across seeds before taking the ratio changes the estimand.
    f1 = {}
    for key, cm in matrices.items():
        tp = np.diagonal(cm, axis1=1, axis2=2)
        f1[key] = 2 * tp / (counts + cm.sum(axis=1))
        np.testing.assert_allclose(f1[key][0], metrics[key]["per_class_f1"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(f1[key][0].mean(), metrics[key]["macro_f1"], atol=1e-12, rtol=0)

    def scores(model):
        return np.stack([f1[f"{model}_s{s}"] for s in range(3)])

    result = dict(seed=SEED, replicates=REPLICATES, classes=CLASSES, test_counts=counts.tolist(),
                  resampling="Paired test images within class, fixed fitted seeds 0/1/2",
                  per_class_f1={NAMES[m]: scores(m)[:, 0].mean(0).tolist() for m in NAMES},
                  comparisons={})
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.1), sharex=True, sharey=True,
                             layout="constrained")
    for ax, other in zip(axes, ("vit", "mlp")):
        name = f"CNN - {NAMES[other]}"
        delta = scores("cnn") - scores(other)
        macro = delta.mean(axis=2).mean(axis=0)
        contrib = delta.mean(axis=0) / k
        np.testing.assert_allclose(contrib.sum(axis=1), macro, atol=1e-12)
        lo, hi = np.quantile(macro[1:], [.025, .975])
        intervals = np.quantile(contrib[1:], [.025, .975], axis=0)
        result["comparisons"][name] = dict(
            macro_f1_difference=float(macro[0]), ci95=[float(lo), float(hi)],
            seed_differences=delta[:, 0].mean(axis=1).tolist(),
            per_class_f1_difference=(contrib[0] * k).tolist(),
            contribution=contrib[0].tolist(), contribution_ci95=intervals.T.tolist())
        ax.set_title(f"{name}    {macro[0]:+.4f}   [ {lo:+.4f}, {hi:+.4f} ]", loc="left")
        pos = np.arange(k)[::-1]
        ax.axvline(0, lw=1, color=INK)
        ax.hlines(pos, intervals[0], intervals[1], color=COLORS[other], lw=2)
        ax.scatter(contrib[0], pos, color=COLORS[other], s=55, edgecolor="white", zorder=3)
        ax.set(yticks=pos, yticklabels=CLASSES, xlabel="Contribution to macro-F1 difference",
               ylim=(-.6, k-.4))
        ax.tick_params(axis="y", length=0, labelleft=True)
        ax.grid(axis="x")
    fig.supxlabel("Points show observed class F1 differences divided by 7. Lines show 95% bootstrap intervals.",
                  fontsize=10, color=INK)
    FIG.mkdir(exist_ok=True)
    (FIG / "structure.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
    save(fig, "structure")
    return result


if __name__ == "__main__":
    inputs = json.loads((RUNS.parent / "preds/metrics.json").read_text(encoding="utf-8"))
    compare_models(inputs)
