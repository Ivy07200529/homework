"""Read-only checks of the submission or a separate --reproduced run."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CLASSES = "akiec bcc bkl df mel nv vasc".split()
COUNTS = np.array([66, 103, 220, 23, 223, 1341, 29])
# Published (accuracy, macro-F1) in seed order, for a checkout without course files.
REFERENCE = {"mlp": [(.7496, .4503), (.7436, .4344), (.7476, .4615)],
             "cnn": [(.7656, .5497), (.7781, .5891), (.7825, .5885)],
             "vit": [(.7721, .5425), (.7781, .5591), (.7830, .5650)]}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def match(actual, expected, what):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0, equal_nan=False, err_msg=what)


def check_metrics(name, m):
    seed = int(name[-1]) if re.search(r"_[sr][012]$", name) else 0
    check(name.split("_")[0] == m["model"] and m["seed"] == seed, name + " identity")
    cm = np.array(m["confusion"])
    check(cm.shape == (7, 7) and (cm >= 0).all() and cm.dtype.kind in "iu", name)
    check(m["classes"] == CLASSES and m["split"] == "test" and m["n"] == 2005, name)
    match(cm.sum(1), COUNTS, name)
    recall = cm.diagonal() / COUNTS
    f1 = 2 * cm.diagonal() / (COUNTS + cm.sum(0))
    match(m["per_class_recall"], recall, name)
    match(m["per_class_f1"], f1, name)
    match([m["acc"], m["bacc"], m["macro_f1"]], [cm.trace()/2005, recall.mean(), f1.mean()], name)
    for suffix in ("", "_scaled"):
        bins = np.array(m["bins" + suffix])
        check(bins[:, 1].sum() == 2005 and len(bins) <= 15, name)
        match(m["ece" + suffix], bins[:, 1] @ abs(bins[:, 2] - bins[:, 3]) / 2005, name)


def probabilities(name, m, p, y):
    check(p.shape == (2005, 7) and np.all((p >= 0) & (p <= 1)), name)
    check(abs(p.sum(1) - 1).max() < 1e-5, name)
    pred, conf = p.argmax(1), p.max(1)
    match(np.bincount(pred, minlength=7), np.sum(m["confusion"], axis=0), name)
    match(conf.mean(), m["mean_confidence"], name)
    if y is not None:
        from sklearn.metrics import confusion_matrix, roc_auc_score
        match(confusion_matrix(y, pred), m["confusion"], name)
        match(roc_auc_score(y, p, multi_class="ovr"), m["auc_ovr"], name)
        match(roc_auc_score(y == 4, p[:, 4]), m["auc_mel"], name)
        bins = np.digitize(conf, np.linspace(0, 1, 16), right=True)
        match(np.abs(np.bincount(bins, (y == pred) - conf)).sum()/len(y), m["ece"], name)
        # Rebuild the referral decision per image, breaking confidence ties by index.
        accepted = np.zeros(len(y), dtype=bool)
        order = np.lexsort((np.arange(len(y)), -conf))
        accepted[order[:4 * len(y) // 5]] = True
        mel = CLASSES.index("mel")
        referred = ~accepted | (pred == mel)
        match(referred.sum(), m["referrals_at80"], name + " referrals at 80%")
        match(((y == mel) & ~referred).sum(), m["missed_mel_at80"], name + " missed mel at 80%")
        match(((y == mel) & accepted).sum(), m["accepted_mel_at80"], name + " accepted mel at 80%")
        match(((pred == mel) & accepted).sum(), m["positive_at80"], name + " positive at 80%")
        match((pred[accepted] != y[accepted]).mean(), m["risk_at80"], name + " risk at 80%")


def check_local(name, m, y):
    import torch  # CPU only, needed solely for local checkpoint inspection.
    folder = ROOT / "runs" / name
    log = np.genfromtxt(folder / "log.csv", delimiter=",", names=True)
    check(log.dtype.names == tuple("epoch train_loss val_acc val_macro_f1 lr seconds".split()), name)
    match(log["epoch"], np.arange(1, 41), name)
    check(all(np.isfinite(log[k]).all() for k in log.dtype.names) and min(log["seconds"]) > 0, name)
    best = int(log["val_macro_f1"].argmax()) + 1
    ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    check(ck["best_epoch"] == m["best_epoch"] == best and ck["classes"] == CLASSES, name)
    check(ck["seed"] == m["seed"] and ck["model"] == m["model"], name + " checkpoint")
    match([ck["best_val_macro_f1"], m["best_val_macro_f1"]], max(log["val_macro_f1"]), name)
    batches = round(7007 * ck["percent"] / 100) // 128
    counts = [int(t) for key, t in ck["state_dict"].items() if key.endswith("num_batches_tracked")]
    check(len(counts) == {"mlp": 2, "cnn": 6, "vit": 0}[m["model"]], name)
    check(all(v == best*batches for v in counts), name + " BN batches")
    with np.load(folder / "test_predictions.npz") as arr:
        if y is not None:
            match(arr["targets"], y, name)
        probabilities(name, m, arr["probabilities"], arr["targets"])


def check_overlap(folder, report, local):
    results = read(folder / "figures/probe.json")["top5"]
    check(set(results) == {"0", "1", "2"}, "Expected all three seeds in top-five comparison")
    for seed, rows in results.items():
        full, correct = rows["all"], rows["both_correct"]
        hist = np.array(full["overlap_counts_0_to_5"])
        restricted = np.array(correct["overlap_counts_0_to_5"])
        check(hist.shape == restricted.shape == (6,) and (hist >= restricted).all()
              and (restricted >= 0).all(), "Invalid overlap distribution")
        check(hist.sum() == full["n"] == 2005 and restricted.sum() == correct["n"],
              "Invalid number of paired heatmaps")
        match(hist @ np.arange(6) / full["n"], full["same_image"], "Mean overlap")
        for row in (full, correct):
            check(row["overlap_counts_0_to_5"][0] == row["zero"], "Zero-overlap count")
            if row["n"]:
                check(f"{row['zero']}/{row['n']}（{row['zero']/row['n']:.1%}）" in report,
                      "Stale overlap table")
        if local:
            # Count every jointly correct prediction, even if its class has
            # only one such image and cannot form a within-subgroup pair.
            both = np.ones(2005, dtype=bool)
            for key in ("cnn", "vit"):
                with np.load(ROOT / "runs" / f"{key}_s{seed}" / "test_predictions.npz") as data:
                    both &= data["probabilities"].argmax(1) == data["targets"]
            check(both.sum() == correct["n"], f"Incorrect joint denominator for seed {seed}")


def check_report(metrics, report_file, local):
    folder = report_file.parent
    report = report_file.read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)]+)\)", report):
        if not link.startswith(("https://", "http://", "#")):
            check((folder / link.split("#")[0]).is_file(), link)
    figures = set(re.findall(r"!\[[^\]]*\]\(([^)]+\.png)\)", report))
    check(len(figures) >= 19 and report.count("（通过）") >= 9, "Missing figures or reference rows")
    for k in REFERENCE:
        for s in range(3):
            m = metrics[f"{k}_s{s}"]
            check(f"{m['acc']:.4f} / {m['macro_f1']:.4f}" in report, f"Stale report: {k} seed {s}")
    for file in figures:
        raw = (folder / file).read_bytes()
        check(raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[-8:-4] == b"IEND", file)
    cases = read(folder / "figures/attribution.json")["cases"]
    check(len({c["index"] for c in cases}) == 6, "Expected six distinct paired cases")
    check_overlap(folder, report, local)
    return len(figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="?", type=Path, const=True, metavar="PATH",
                        help="Use official labels and scores. Omit PATH to locate the course data, "
                             "or supply the NPZ or assignment5-data directory.")
    parser.add_argument("--reproduced", action="store_true",
                        help="Check runs/reproduced/preds and results.md from main.py --stage all")
    parser.add_argument("--local", action="store_true", help="Audit local logs, predictions and weights")
    args = parser.parse_args()
    output = ROOT / "runs" / "reproduced" if args.reproduced else ROOT
    report_file = output / ("results.md" if args.reproduced else "report.md")
    if args.reproduced and not (report_file.is_file() and (output / "preds/metrics.json").is_file()):
        parser.error("Incomplete runs/reproduced output. Run python main.py --stage all first.")
    y, ref = None, REFERENCE
    if args.data is not None:
        if args.data is True:
            from data import data_path
            path = data_path()
        else:
            path = args.data / "dermamnist_28.npz" if args.data.is_dir() else args.data
        with np.load(path) as data:
            labels = [data[s + "_labels"].ravel() for s in ("train", "val", "test")]
        digest = hashlib.sha256(b"".join(a.tobytes() for a in labels)).hexdigest()
        check(digest == "0689ceea354e5f49a063d79443d19d56cb8ca45fdb48c4ee4cc18741b9f128fb", "Official labels")
        y = labels[-1]
        scores = read(path.with_name("baseline_scores.json"))
        ref = {k: [(v["acc"], v["macro_f1"]) for v in (scores[k]["seeds"][str(i)] for i in range(3))]
               for k in REFERENCE}
    metrics = read(output / "preds/metrics.json")
    main_runs = {f"{k}_s{i}" for k in ref for i in range(3)}
    extra = {"mlp_wide", "vit_nopos", "cnn_border", "cnn_center"}
    extra.update(f"{k}_n{p}" for k in ref for p in (10, 25, 50))
    repeats = {f"{k}_r{s}" for k in extra for s in (1, 2)}
    check(set(metrics) in (main_runs | extra, main_runs | extra | repeats), "Incomplete job set")
    for name, m in metrics.items():
        check_metrics(name, m)
        if name in main_runs:
            a, f = ref[m["model"]][m["seed"]]
            check(abs(a - m["acc"]) <= .015 and abs(f - m["macro_f1"]) <= .03, name + " tolerance")
            check(m["repeat_identical"] and 0 <= m["batch_max_abs"] < 1e-6, name + " inference")
        if args.local:
            check_local(name, m, y)
    for name in ("cnn_s0", "vit_s0"):
        file = output / "preds" / (name + ".csv")
        check(hashlib.sha256(file.read_bytes()).hexdigest() == metrics[name]["csv_sha256"], name)
        header = ["index", *["prob_" + c for c in CLASSES], "pred", "confidence"]
        check(file.read_text(encoding="utf-8").splitlines()[0] == ",".join(header), name)
        a = np.loadtxt(file, delimiter=",", skiprows=1)
        check(a.shape == (2005, 10), name)
        p = a[:, 1:8]
        match(a[:, [0, 8, 9]], np.column_stack((np.arange(2005), p.argmax(1), p.max(1))), name)
        probabilities(name, metrics[name], p, y)
    figures = check_report(metrics, report_file, args.local)
    print(f"PASS: 9/9 reference checks, {len(metrics)} jobs, 2 CSVs, {figures} figures, "
          f"official labels={y is not None}, local runs={args.local}, report={report_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
