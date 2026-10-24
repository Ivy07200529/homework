"""Reproducible training, validation, evaluation and probability diagnostics.

Run from any working directory: python path/to/assignment2/main.py
The test labels are used only after all model choices and fits are complete.
"""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np

from naive_bayes import NaiveBayesClassifier
from bayes_net import (
    BayesNetClassifier, FEATURE_NAMES, FEATURE_PARENTS,
    DENSITY_CUTS, ASPECT_CUTS, MIN_HOLE_AREA, MODEL_VERSION, extract_features,
)

ROOT = Path(__file__).resolve().parent
LOCAL_DATA_DIR = ROOT / "assignment2-data" / "mnist"
SIBLING_DATA_DIR = ROOT.parent / "assignment2-data" / "mnist"
DEFAULT_DATA_DIR = LOCAL_DATA_DIR if LOCAL_DATA_DIR.is_dir() else SIBLING_DATA_DIR
DISPLAY_NAMES = {
    "pixel_nb": "Pixel Naive Bayes",
    "feature_nb": "Same-feature Naive Bayes",
    "bayes_net": "Iteration 1 Bayesian network",
}


class IndependentFeatureNaiveBayesClassifier(BayesNetClassifier):
    """Naive Bayes control with the network's features, bins and smoothing."""
    feature_parents = (None,) * 12


def classification_metrics(y_true, y_pred):
    """Compute the required ten-class metrics from a confusion matrix."""
    confusion = np.bincount(10 * y_true + y_pred, minlength=100).reshape(10, 10)
    tp = np.diag(confusion).astype(float)
    support, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(10), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(10), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(10), where=precision + recall != 0)
    return {
        "accuracy": float(tp.sum() / confusion.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": confusion.tolist(),
        "per_class": [
            {"digit": i, "precision": float(precision[i]), "recall": float(recall[i]),
             "f1": float(f1[i]), "support": int(support[i])}
            for i in range(10)
        ],
    }


def stratified_split(y, seed=42):
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for digit in range(10):
        indices = rng.permutation(np.flatnonzero(y == digit))
        n_validation = int(round(len(indices) * 0.1))
        validation.extend(indices[:n_validation])
        train.extend(indices[n_validation:])
    return np.sort(train), np.sort(validation)


def load_mnist_data(data_dir):
    """Use the course-provided reader located beside the MNIST archives."""
    data_dir = Path(data_dir).resolve()
    loader_path = data_dir / "mnist_loader.py"
    if not loader_path.is_file():
        raise FileNotFoundError(
            f"Course MNIST reader not found at {loader_path}; "
            "pass its directory with --data-dir."
        )
    spec = importlib.util.spec_from_file_location("course_mnist_loader", loader_path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    arrays = loader.load_mnist(data_dir)
    X_train, y_train, X_test, y_test = arrays
    return X_train.reshape(-1, 784), y_train, X_test.reshape(-1, 784), y_test


def save_figure(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_dag(path):
    fig, ax = plt.subplots(figsize=(13, 9))
    positions = {"Y": (4, 6)}
    labels = ["Upper left", "Upper right", "Middle left", "Middle right", "Lower left",
              "Lower right", "Aspect ratio", "Hole count", "Hole position",
              "Upper direction", "Middle direction", "Lower direction"]
    for i in range(6):
        positions[i] = (1 + 2 * (i % 2), 4.2 - 1.6 * (i // 2))
    positions.update({7:(5,4.2), 8:(5,2.6), 6:(5,1)})
    for i in range(9, 12):
        positions[i] = (7.5, 4.2 - 1.6 * (i - 9))
    for i in range(12):
        rad = (i % 3 - 1) * 0.20
        ax.add_patch(FancyArrowPatch(positions["Y"], positions[i], arrowstyle="-|>",
            mutation_scale=12, color="#94a3b8", alpha=0.75, linewidth=1.1,
            shrinkA=23, shrinkB=26, connectionstyle=f"arc3,rad={rad}", zorder=1))
    for i, parent in enumerate(FEATURE_PARENTS):
        if parent is not None:
            ax.add_patch(FancyArrowPatch(positions[parent], positions[i], arrowstyle="-|>",
                mutation_scale=18, linewidth=2.3, color="#d97706", shrinkA=28, shrinkB=28, zorder=2))
    for key, (x, y) in positions.items():
        ax.add_patch(Circle((x, y), 0.34, color="#1e3a5f" if key == "Y" else "#e0f2fe", zorder=3))
        ax.text(x, y, "Y" if key == "Y" else f"F{key}", ha="center", va="center",
                fontsize=13, weight="bold", color="white" if key == "Y" else "#0f172a", zorder=4)
        ax.text(x, y - .53, "Digit class" if key == "Y" else labels[key], ha="center", fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=4)
    ax.set(xlim=(-.1, 8.6), ylim=(-.4, 6.6))
    ax.axis("off")
    ax.set_title("Iteration 1: vertical density chains, hole topology and stroke directions", pad=16, fontsize=14)
    fig.text(.5, .02, "Gray: Y is a parent of every feature.  Orange: seven fixed feature dependencies.",
             ha="center", fontsize=11)
    save_figure(fig, path)


def plot_confusion(metrics, name, path):
    matrix = np.asarray(metrics["confusion_matrix"])
    normalized = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if normalized[i, j] > .5 else "#0f172a")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit",
           title=f"{name}\nAccuracy {metrics['accuracy']:.2%}; numbers are sample counts")
    fig.colorbar(im, ax=ax, label="Fraction within each true class")
    save_figure(fig, path)


def top_confusions(metrics, n=5):
    matrix = np.asarray(metrics["confusion_matrix"])
    pairs = [(int(matrix[i, j]), i, j) for i in range(10) for j in range(10) if i != j]
    return [{"true": i, "predicted": j, "count": count}
            for count, i, j in sorted(pairs, key=lambda item: (-item[0], item[1], item[2]))[:n]]


def plot_mistakes(X, y, predicted, title, path):
    # Deterministic and auditable: first error of each distinct directed pair.
    selected, pairs = [], set()
    for idx in np.flatnonzero(y != predicted):
        pair = (int(y[idx]), int(predicted[idx]))
        if pair not in pairs:
            selected.append(int(idx))
            pairs.add(pair)
        if len(selected) == 6:
            break
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for ax, idx in zip(axes.flat, selected):
        ax.imshow(X[idx].reshape(28, 28), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Index {idx}: true {y[idx]}, predicted {predicted[idx]}", fontsize=10)
        ax.axis("off")
    for ax in list(axes.flat)[len(selected):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, path)
    return selected


def plot_cpt(model, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, digit in zip(axes, (0, 6, 9)):
        table = np.exp(model.log_cpts_[8][digit])
        im = ax.imshow(table, cmap="YlGnBu", vmin=0, vmax=1)
        for p in range(5):
            for s in range(5):
                ax.text(s, p, f"{table[p, s]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if table[p, s] > .5 else "black")
        ax.set(xticks=range(5), yticks=range(5), xlabel="F8: hole position state",
               ylabel="F7: hole count (4 means >=4)", title=f"P(F8 | Y={digit}, F7)")
    fig.colorbar(im, ax=axes.tolist(), label="Conditional probability", shrink=.8)
    save_figure(fig, path)


def plot_feature_example(X, features, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(X.reshape(28, 28), cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("One input image (test index 0)")
    axes[0].axis("off")
    grid = features[:6].reshape(3, 2)
    axes[1].imshow(grid, cmap="Blues", vmin=0, vmax=4)
    for r in range(3):
        for c in range(2):
            axes[1].text(c, r, f"F{r*2+c} = {grid[r,c]}", ha="center", va="center",
                         color="white" if grid[r,c] > 2 else "black", fontsize=12)
    axes[1].set(xticks=[], yticks=[], title="Density states in the cropped 3 x 2 grid")
    fig.text(.5, .01, f"Aspect={features[6]}, holes={features[7]}, hole position={features[8]}, direction states={features[9:].tolist()}", ha="center")
    save_figure(fig, path)


def plot_iteration_diagnostics(figures):
    """Visualize saved training-only experiments, independently of test labels."""
    screen_path = ROOT / "results/iteration1_screen.json"
    diagnostic_path = ROOT / "results/iteration1_diagnostics.json"
    if not screen_path.exists() or not diagnostic_path.exists():
        return
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    feature_sets = ("topology_grid", "direction_grid", "hybrid_grid")
    structures = ("independent", "horizontal", "vertical", "spatial_tree")
    fig, ax = plt.subplots(figsize=(10,5))
    for j, structure in enumerate(structures):
        heights = [next(r['macro_f1']*100 for r in screen['candidates']
                        if r['feature_set']==key and r['structure']==structure) for key in feature_sets]
        bars = ax.bar(np.arange(3)+(j-1.5)*.2, heights, width=.19, label=structure)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.axhline(screen['baseline_v0']['macro_f1']*100, linestyle="--", color="#64748b", label="Baseline v0")
    ax.set(xticks=range(3), xticklabels=feature_sets, ylim=(70,90), ylabel="Validation Macro F1 (%)",
           title="Predeclared feature and structure comparison (seed 42)")
    ax.legend(ncol=3, loc="upper center", fontsize=9)
    save_figure(fig, figures / "iteration1_candidates.png")
    conditions=[("Clean",diagnostic['stability'][0]['models'])]+[(r['perturbation'],r['models']) for r in diagnostic['robustness']]
    fig, ax = plt.subplots(figsize=(11,5))
    for j,(key,label) in enumerate((("baseline_v0","Baseline v0"),("feature_nb","New features, independent"),("selected_bn","Iteration 1 BN"))):
        bars=ax.bar(np.arange(4)+(j-1)*.24,[m[key]['accuracy']*100 for _,m in conditions],width=.23,label=label)
        ax.bar_label(bars,fmt="%.2f",fontsize=9,padding=2)
    ax.set(xticks=range(4),xticklabels=["Clean","Shift 1px","Salt noise 0.2%","Erase middle row"],
           ylim=(40,95),ylabel="Validation accuracy (%)",title="Fixed perturbations; models trained on clean images")
    ax.legend(loc="lower left",fontsize=9)
    save_figure(fig,figures / "iteration1_robustness.png")
    full=diagnostic['stability'][0]['models']['selected_bn']['macro_f1']
    edges=diagnostic['edge_ablation']
    gains=[100*(full-e['macro_f1']) for e in edges]
    fig,ax=plt.subplots(figsize=(9,5))
    labels=[f"F{e['removed_edge'][0]} -> F{e['removed_edge'][1]}" for e in edges]
    bars=ax.barh(labels,gains,color=["#0f766e" if g>=0 else "#c2410c" for g in gains])
    ax.bar_label(bars,fmt="%.3f",padding=3)
    ax.axvline(0,color="#64748b",linewidth=1)
    ax.set(xlim=(-.5,1.05),xlabel="Full model F1 minus F1 after removing the edge (percentage points)",
           title="Edge ablation: positive means the edge helps (validation seed 42)")
    save_figure(fig,figures / "iteration1_edge_ablation.png")


def json_write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def markdown_table(models):
    lines = ["| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |", "|---|---:|---:|---:|---:|"]
    for key, metric in models.items():
        lines.append(f"| {DISPLAY_NAMES[key]} | " + " | ".join(f"{metric[m]:.4%}" for m in
            ("accuracy", "macro_precision", "macro_recall", "macro_f1")) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--alpha", type=float, default=1.0, help="Fixed alpha for final models (default 1).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not np.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be finite and strictly positive")
    output = args.output_dir.resolve()
    results, figures = output / "results", output / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    X_train, y_train, X_test, y_test = load_mnist_data(args.data_dir)
    print(f"Loaded {len(y_train)} training and {len(y_test)} test images.", flush=True)
    train_idx, validation_idx = stratified_split(y_train, args.seed)
    train_feature_states = extract_features(X_train)
    np.savez_compressed(results / "validation_split.npz", training_indices=train_idx, validation_indices=validation_idx)
    print(f"Validation: {len(train_idx)} train / {len(validation_idx)} held out; fixed DAG and bins.", flush=True)
    validation = []
    for alpha in (0.1, 1.0, 5.0):
        nb = NaiveBayesClassifier(alpha).fit(X_train[train_idx], y_train[train_idx])
        row = {"alpha": alpha, "models": {
            "pixel_nb": classification_metrics(y_train[validation_idx], nb.predict(X_train[validation_idx]))
        }}
        for key, classifier_type in (
            ("feature_nb", IndependentFeatureNaiveBayesClassifier),
            ("bayes_net", BayesNetClassifier),
        ):
            model = classifier_type(alpha)._fit_features(
                train_feature_states[train_idx], y_train[train_idx]
            )
            predicted = model.log_factors_from_features(
                train_feature_states[validation_idx]
            ).sum(axis=2).argmax(axis=1)
            row["models"][key] = classification_metrics(y_train[validation_idx], predicted)
        validation.append(row)
        print(f"  alpha={alpha}: " + ", ".join(f"{key}={metric['accuracy']:.2%}" for key, metric in row['models'].items()), flush=True)

    # No automatic hyperparameter selection: retain declared alpha=1 for final
    # results unless the operator explicitly supplied --alpha before the run.
    models, fit_times = {}, {}
    for key, cls in (("pixel_nb", NaiveBayesClassifier),
                     ("feature_nb", IndependentFeatureNaiveBayesClassifier),
                     ("bayes_net", BayesNetClassifier)):
        t = perf_counter()
        models[key] = cls(args.alpha).fit(X_train, y_train)
        fit_times[key] = perf_counter() - t
    print("All model fits complete. Starting held-out test evaluation.", flush=True)

    model_metrics, predictions = {}, {}
    for key, model in models.items():
        t = perf_counter()
        predicted = model.predict(X_test)
        predict_seconds = perf_counter() - t
        predictions[key] = predicted
        metric = classification_metrics(y_test, predicted)
        metric.update(fit_seconds=fit_times[key], predict_seconds=predict_seconds)
        metric["top_confusions"] = top_confusions(metric)
        metric["error_example_indices"] = plot_mistakes(X_test, y_test, predicted, DISPLAY_NAMES[key], figures / f"errors_{key}.png")
        plot_confusion(metric, DISPLAY_NAMES[key], figures / f"confusion_{key}.png")
        model_metrics[key] = metric
        print(f"  {DISPLAY_NAMES[key]}: accuracy={metric['accuracy']:.4%}, macro_f1={metric['macro_f1']:.4%}", flush=True)

    bn = models["bayes_net"]
    plot_dag(figures / "bayes_network.png")
    plot_cpt(bn, figures / "conditional_tables.png")
    plot_feature_example(X_test[0], extract_features(X_test[:1])[0], figures / "feature_example.png")
    plot_iteration_diagnostics(figures)
    # Save exact learned tables for independent inspection, not an opaque pickle.
    np.savez_compressed(results / "bayes_net_cpts.npz", class_counts=bn.class_count_,
        class_log_prior=bn.class_log_prior_, **{f"counts_F{i}": c for i, c in enumerate(bn.counts_)},
        **{f"log_cpt_F{i}": c for i, c in enumerate(bn.log_cpts_)})
    np.savez_compressed(results / "predictions.npz", y_true=y_test, **predictions)
    explanation_indices = [0] + model_metrics["bayes_net"]["error_example_indices"]
    explanations = []
    for idx in explanation_indices:
        info = bn.explain(X_test[idx:idx+1])
        explanations.append({"test_index": idx, "true_label": int(y_test[idx]),
            "predicted_label": int(info["prediction"][0]), "features": info["features"][0].tolist(),
            "factor_names": list(info["factor_names"]), "log_factors_by_class": info["log_factors"][0].tolist(),
            "log_joint": info["log_joint"][0].tolist()})
    json_write(results / "prediction_explanations.json", explanations)
    json_write(results / "validation.json", validation)
    feature_correct = predictions["feature_nb"] == y_test
    bn_correct = predictions["bayes_net"] == y_test
    comparison = {
        "both_correct": int((feature_correct & bn_correct).sum()),
        "bn_only_correct": int((~feature_correct & bn_correct).sum()),
        "feature_nb_only_correct": int((feature_correct & ~bn_correct).sum()),
        "both_wrong": int((~feature_correct & ~bn_correct).sum()),
    }
    source_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                     for name in ("naive_bayes.py", "bayes_net.py", "main.py")}
    data_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.data_dir.glob("*.gz"))}
    metadata = {
        "timestamp": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "train_samples": len(y_train), "test_samples": len(y_test), "seed": args.seed,
        "validation_train_samples": len(train_idx), "validation_samples": len(validation_idx),
        "alpha": args.alpha, "alpha_policy": "Fixed before test; validation is sensitivity analysis only.",
        "feature_threshold_policy": "Fixed geometric bins; no label-dependent or fitted thresholds.",
        "feature_parents": list(FEATURE_PARENTS),
        "model_version": MODEL_VERSION, "feature_names": FEATURE_NAMES,
        "density_cuts": DENSITY_CUTS, "aspect_cuts": ASPECT_CUTS, "minimum_hole_area": MIN_HOLE_AREA,
        "free_parameters": {"pixel_nb": 23529, "feature_nb": 489,
                            "bayes_net": 9 + sum(40 if p is None else 200 for p in FEATURE_PARENTS)},
        "source_sha256": source_hashes, "data_sha256": data_hashes,
        "total_seconds": perf_counter() - start,
    }
    iteration_comparison = None
    baseline_path = ROOT / "experiments/baseline_v0/results/predictions.npz"
    if baseline_path.exists():
        with np.load(baseline_path, allow_pickle=False) as saved:
            if not np.array_equal(saved['y_true'], y_test):
                raise ValueError("Baseline labels do not match the current test ordering.")
            old_prediction = saved['bayes_net']
        old_correct = old_prediction == y_test
        iteration_comparison = {
            "baseline_metrics": classification_metrics(y_test, old_prediction),
            "both_correct": int((old_correct & bn_correct).sum()),
            "iteration1_only_correct": int((~old_correct & bn_correct).sum()),
            "baseline_only_correct": int((old_correct & ~bn_correct).sum()),
            "both_wrong": int((~old_correct & ~bn_correct).sum()),
            "accuracy_gain_percentage_points": float(100*(bn_correct.mean()-old_correct.mean())),
        }
    decision_path = ROOT / "results/iteration1_decision.json"
    if decision_path.exists():
        metadata['iteration1_decision_sha256'] = hashlib.sha256(decision_path.read_bytes()).hexdigest()
    json_write(results / "metrics.json", {"metadata": metadata, "models": model_metrics,
                "paired_ablation": comparison, "iteration_comparison": iteration_comparison})
    (results / "metrics.md").write_text(markdown_table(model_metrics) + "\n", encoding="utf-8")
    print(f"Saved metrics, probability tables, explanations and figures to {output}", flush=True)


if __name__ == "__main__":
    main()
