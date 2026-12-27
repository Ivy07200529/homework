"""Figures built from out-of-sample predictions and epoch logs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

from data import HERE, RUNS, CLASSES, read_split
from ablations import repeats
from infer import risk_curve

NAMES = {"mlp": "MLP", "cnn": "CNN", "vit": "ViT"}
COLORS = {"mlp": "#b9552a", "cnn": "#00776f", "vit": "#4f58b5"}
INK = "#172f48"
FIG = HERE / "figures"
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#a6b6c1", "xtick.color": "#45586a", "ytick.color": "#45586a",
    "legend.frameon": False, "axes.axisbelow": True, "lines.linewidth": 2,
    "axes.titlepad": 12, "grid.color": "#dde6eb", "grid.linewidth": .7,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=155, bbox_inches="tight", pad_inches=.13)
    plt.close(fig)


def examples(path):
    x, y = read_split(path, "train")
    counts = np.bincount(y)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 5.9), gridspec_kw={"width_ratios": [1, 2.55]})
    montage = np.full((7 * 32, 3 * 32, 3), 255, dtype=np.uint8)
    for i in range(7):
        for j, k in enumerate(np.flatnonzero(y == i)[:3]):
            montage[i*32+2:i*32+30, j*32+2:j*32+30] = x[k]
    a.imshow(montage, interpolation="nearest")
    a.set(xticks=[], yticks=np.arange(7)*32+15.5, yticklabels=CLASSES)
    a.tick_params(length=0, labelsize=11)
    a.set_title("Training examples")
    a.spines[:].set_visible(False)
    bars = b.barh(range(7), counts, height=.44, color=["#87b6b4"]*4+["#be5a2a", "#18656a", "#87b6b4"])
    b.bar_label(bars, labels=[f"{n:,}   ({n/len(y):.1%})" for n in counts],
                padding=6, color=INK)
    b.set(yticks=[], xlim=(0, 6000), ylim=(6.5, -.5), xticks=np.arange(0, 5001, 1000))
    b.set_title("Images per class   /   n = 7,007", loc="left")
    b.grid(axis="x")
    fig.subplots_adjust(wspace=.075)
    save(fig, "distribution")


def envelope(ax, x, lines, key):
    mean, std = np.mean(lines, axis=0), np.std(lines, axis=0)
    ax.fill_between(x, mean-std, mean+std, color=COLORS[key], alpha=.12, linewidth=0)
    ax.plot(x, mean, color=COLORS[key], label=NAMES[key])


def learning_curves():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 3.8), layout="constrained")
    for key in NAMES:
        logs = [np.genfromtxt(RUNS / f"{key}_s{s}/log.csv", delimiter=",", names=True)
                for s in range(3)]
        envelope(a, logs[0]["epoch"], [log["train_loss"] for log in logs], key)
        envelope(b, logs[0]["epoch"], [log["val_macro_f1"] for log in logs], key)
    for ax, title in zip((a, b), ["Training loss", "Validation macro-F1"]):
        ax.set_title(title, loc="left")
        ax.set(xlim=(1, 40), xticks=[1, 10, 20, 30, 40], xlabel="Epoch")
        ax.grid(axis="y")
    a.legend(loc="upper right")
    b.legend(loc="lower right")
    save(fig, "training")


def confusion(metrics):
    palette = LinearSegmentedColormap.from_list("petrol", ["#f1f6f8", "#75bdb7", "#064251"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (key, label) in zip(axes, NAMES.items()):
        cm = np.sum([metrics[f"{key}_s{s}"]["confusion"] for s in range(3)], axis=0)
        p = cm / cm.sum(1, keepdims=True)
        ax.imshow(p, vmin=0, vmax=1, cmap=palette, interpolation="nearest")
        for (i, j), v in np.ndenumerate(p):
            ax.text(j, i, f"{100*v:.0f}" if v >= .005 else ("·" if v else ""),
                    ha="center", va="center", color="white" if v > .61 else INK, size=10)
        ax.set(xticks=range(7), xticklabels=CLASSES, yticks=range(7), yticklabels=CLASSES,
               xlabel="Predicted class")
        ax.set_title(label, loc="left", color=COLORS[key])
        ax.tick_params(length=0, labelsize=9)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("True class")
    save(fig, "confusion")


def calibration(metrics):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.85), layout="constrained")
    for ax, (key, label) in zip(axes, NAMES.items()):
        ax.plot([0, 1], [0, 1], "--", color="#8996a0", lw=1.2, label="Ideal")
        for field, color, desc in [("bins", "#b9552a", "Raw"), ("bins_scaled", "#00776f", "Scaled")]:
            pooled = np.zeros((15, 3))
            for s in range(3):
                for i, count, conf, acc in metrics[f"{key}_s{s}"][field]:
                    pooled[i] += count * np.array([1., conf, acc])
            pooled = pooled[pooled[:, 0] > 0]
            conf, acc = (pooled[:, 1:] / pooled[:, :1]).T
            ax.plot(conf, acc, "o-", ms=4, lw=1.5, color=color, label=desc)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", aspect="equal")
        ax.set_title(label, loc="left")
        ax.grid()
    axes[0].set_ylabel("Observed accuracy")
    axes[0].legend(loc="lower right", fontsize=9)
    save(fig, "reliability")


def risk_plot():
    fig, ax = plt.subplots(figsize=(8.7, 4.35), layout="constrained")
    for key in NAMES:
        lines = []
        for s in range(3):
            with np.load(RUNS / f"{key}_s{s}/test_predictions.npz") as d:
                coverage, risk, _ = risk_curve(d["probabilities"], d["targets"])
            lines.append(risk)
        envelope(ax, coverage, lines, key)
    ax.axhline(.1, color="#5e6574", ls="--", lw=1.2)
    ax.axvline(.8, color="#5e6574", ls=":", lw=1.2)
    ax.set(xticks=np.arange(0, 1.01, .1), xlim=(0, 1), ylim=(0, .28),
           xlabel="Coverage", ylabel="Error among accepted predictions")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    save(fig, "risk")


def size_curve(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, layout="constrained")
    xs = [10, 25, 50, 100]
    for key in NAMES:
        series = [repeats(f"{key}_n{p}") for p in xs[:3]] + [[f"{key}_s{s}" for s in range(3)]]
        ys = np.array([[metrics[k]["macro_f1"] for k in keys] for keys in series])
        axes[0].plot(xs, ys[:, 0], "o-", ms=5, label=NAMES[key], color=COLORS[key])
        axes[1].errorbar(xs, ys.mean(1), yerr=ys.std(1), fmt="o-", capsize=4,
                         ms=5, color=COLORS[key], label=NAMES[key])
    for ax, label in zip(axes, ["Seed 0", "Seeds 0, 1, 2   /   mean ± SD"]):
        ax.set(xticks=xs, xticklabels=[f"{x}%" for x in xs], xlabel="Fraction of training split")
        ax.set_title(label, loc="left")
        ax.grid(axis="y")
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Test macro-F1")
    save(fig, "data_size")


def all_plots(path, metrics):
    FIG.mkdir(exist_ok=True)
    examples(path)
    learning_curves()
    confusion(metrics)
    calibration(metrics)
    risk_plot()
    size_curve(metrics)
