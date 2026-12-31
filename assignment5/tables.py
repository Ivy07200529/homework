"""Refresh numerical sections of report.md without overwriting the discussion."""
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from data import CLASSES, HERE, RUNS, read_split
from plots import NAMES
from ablations import repeats


def table(header, rows):
    def row(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([row(header), row(["---"] + ["---:"] * (len(header) - 1)),
                      *[row(values) for values in rows]])


def pm(values, decimals=4):
    return f"{np.mean(values):.{decimals}f} ± {np.std(values):.{decimals}f}"


def make_tables(m, attrs, path):
    reference = json.loads(Path(path).with_name("baseline_scores.json").read_text(encoding="utf-8"))
    groups = {k: [m[f"{k}_s{s}"] for s in range(3)] for k in NAMES}
    tables = {}

    counts = [np.bincount(read_split(path, split)[1], minlength=7)
              for split in ("train", "val", "test")]
    tables["counts"] = table(["划分", *CLASSES, "合计"],
                             [[k, *a, a.sum()] for k, a in zip(["训练", "验证", "测试"], counts)])
    efficiency = []
    for key, label in NAMES.items():
        stats = [r["training"] for r in groups[key]]
        secs = np.array([s["train_seconds"] for s in stats])
        memory = [s["peak_mib"] for s in stats]
        efficiency.append([label, f"{stats[0]['params']:,}", pm(secs/40, 3), pm(secs, 2),
                           pm(memory, 1) if None not in memory else "CPU",
                           " / ".join(str(s["best_epoch"]) for s in stats)])
        rows = []
        for seed, result in enumerate(groups[key]):
            ref = reference[key]["seeds"][str(seed)]
            a, f = result["acc"], result["macro_f1"]
            ra, rf = ref["acc"], ref["macro_f1"]
            da, df = a-ra, f-rf
            verdict = "通过" if abs(da) <= .015 and abs(df) <= .03 else "超差"
            rows.append([seed, f"{a:.4f} / {f:.4f}", f"{ra:.4f} / {rf:.4f}",
                         f"{da:+.5f} / {df:+.5f}（{verdict}）"])
        tables["ref_" + key] = table(["种子", f"{label} 实测", "课程参考", "实测减参考"], rows)
    tables["efficiency"] = table(["模型", "参数量", "秒/轮", "40 轮用时（秒）",
                                  "峰值显存（MiB）", "最优轮次 0 / 1 / 2"], efficiency)

    def scores(fields, decimals=4):
        return [[label, *[pm([r[field] for r in groups[k]], decimals) for field in fields]]
                for k, label in NAMES.items()]

    test_labels = read_split(path, "test")[1]
    majority = np.full_like(test_labels, CLASSES.index("nv"))
    base = ["恒预测 nv", f"{np.mean(test_labels == majority):.4f}", f"{1/7:.4f}",
            f"{f1_score(test_labels, majority, average='macro'):.4f}", "0.5000", "0.5000",
            f"{np.mean(test_labels != majority):.4f}"]
    tables["summary"] = table(["模型", "Acc", "BAcc", "Macro-F1", "OvR AUC", "mel AUC", "ECE"],
                              [base, *scores(["acc", "bacc", "macro_f1", "auc_ovr", "auc_mel", "ece"])])
    tables["recall"] = table(["类别", "测试数", *NAMES.values()], [
        [label, counts[2][i], *[pm([r["per_class_recall"][i] for r in g]) for g in groups.values()]]
        for i, label in enumerate(CLASSES)])
    tables["binary"] = table(["模型", "mel AUC", "敏感度", "特异度"],
                             scores(["auc_mel", "mel_sensitivity", "mel_specificity"]))
    tables["calibration"] = table(["模型", "平均置信度", "验证集 T", "原始 ECE", "缩放后 ECE", "图/秒"],
                                  [row+[pm([r["images_per_second"] for r in groups[k]], 0)]
                                   for k, row in zip(NAMES, scores(["mean_confidence", "temperature",
                                                                   "ece", "ece_scaled"]))])
    tables["risk"] = table(["模型", "风险低于 10% 的最大覆盖率", "覆盖 80% 的风险",
                            "保留的 mel 数", "其中漏判数"],
                           [row+[pm([r["accepted_mel_at80"] for r in groups[k]], 1),
                                 pm([r["missed_mel_at80"] for r in groups[k]], 1)]
                            for k, row in zip(NAMES, scores(["coverage_lt10", "risk_at80"]))])
    tables["referral"] = table(["模型", "覆盖 60% 时的风险", "覆盖 80% 时保留且判 mel", "共转诊数", "转诊后仍漏判"],
                              [[label, pm([r["risk_at60"] for r in groups[key]]),
                                *[pm([r[f] for r in groups[key]], 1) for f in
                                  ("positive_at80", "referrals_at80", "missed_mel_at80")]]
                               for key, label in NAMES.items()])
    mel = CLASSES.index("mel")
    rows = []
    for k, label in NAMES.items():
        # Count the union only once. Predicted mel may also have low confidence.
        cm = np.array([r["confusion"] for r in groups[k]])
        baseline = cm[:, :, mel].sum(1)
        extra = np.array([r["referrals_at80"] for r in groups[k]]) - baseline
        found = cm[:, mel, mel]
        gain = counts[2][mel] - np.array([r["missed_mel_at80"] for r in groups[k]]) - found
        assert np.all((gain >= 0) & (gain <= extra))
        rows.append([label, pm(baseline, 1), pm(found, 1), pm(extra, 1), pm(gain, 1),
                     f"{extra.sum()/gain.sum():.2f}" if gain.sum() else "—"])
    tables["extra_review"] = table(["模型", "原复查数", "原检出 mel", "新增复查", "多检出 mel",
                                    "每多检出 1 张需新增复查"], rows)
    tables["size"] = table(["比例", "图像数", *NAMES.values()], [
        [f"{pct}%", round(7007*pct/100),
         *[format(m[k+suffix]["macro_f1"], ".4f") for k in NAMES]]
        for pct, suffix in [(10, "_n10"), (25, "_n25"), (50, "_n50"), (100, "_s0")]])
    variants = [("MLP 256", "mlp_s0"), ("MLP 512", "mlp_wide"), ("ViT 可学习位置", "vit_s0"),
                ("ViT 零位置冻结", "vit_nopos"), ("CNN 全图", "cnn_s0"),
                ("CNN 仅边框", "cnn_border"), ("CNN 仅中心", "cnn_center")]
    tables["controls"] = table(["种子 0", "参数量", "Acc", "Macro-F1", "mel 召回"], [
        [label, f"{m[k]['params']:,}", f"{m[k]['acc']:.4f}", f"{m[k]['macro_f1']:.4f}",
         f"{m[k]['per_class_recall'][4]:.4f}"] for label, k in variants])
    def trio(key):
        return [m[k] for k in repeats(key)] if not key.endswith("_s0") else groups[key[:3]]

    tables["size_mean"] = table(["比例", *NAMES.values()], [
        [f"{pct}%", *[pm([v["macro_f1"] for v in trio(key + suffix)]) for key in NAMES]]
        for pct, suffix in [(10, "_n10"), (25, "_n25"), (50, "_n50"), (100, "_s0")]])
    rows = []
    for label, key in variants:
        jobs = trio(key)
        delta = [r["macro_f1"] - b["macro_f1"] for r, b in zip(jobs, groups[key[:3]])]
        rows.append([label, pm([r["acc"] for r in jobs]), pm([r["macro_f1"] for r in jobs]),
                     pm([r["per_class_recall"][4] for r in jobs]),
                     "基线" if key.endswith("_s0") else " / ".join(f"{x:+.4f}" for x in delta)])
    tables["controls_mean"] = table(["三种子", "Acc", "Macro-F1", "mel 召回", "相对基线 ΔF1（0 / 1 / 2）"], rows)
    with np.load(RUNS / "cnn_border/test_predictions.npz") as d:
        hit = d["probabilities"].argmax(1) == test_labels
    baseline_hit = majority == test_labels
    wins, losses = int((hit & ~baseline_hit).sum()), int((~hit & baseline_hit).sum())
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
    tables["paired"] = (f"种子 0 下，相对恒预测 nv，仅边框 CNN 纠正了 {wins} 张，也把 {losses} 张原本正确的图判错。"
                        f"以图像为独立单位做双侧精确 McNemar 检验，p = {p:.2e}。")
    rows = []
    for case in attrs["cases"]:
        corr = case["correlation"]
        rows.append([case["index"], case["truth"],
                     *[f"{case[k]['pred']} · {case[k]['confidence']:.1%}" for k in ("cnn", "vit")],
                     f"{corr:.3f}" if corr is not None else "常数图", f"{case['top5_overlap']}/5"])
    tables["cases"] = table(["测试下标", "真值", "CNN", "ViT", "49 格相关系数", "最热 5 格重合"], rows)
    overlap = json.loads((HERE / "figures/probe.json").read_text(encoding="utf-8"))["top5"]
    rows = []
    for seed, result in overlap.items():
        stats, correct = result["all"], result["both_correct"]
        zero = f"{correct['zero']}/{correct['n']}（{correct['zero']/correct['n']:.1%}）" if correct["n"] else "—"
        rows.append([seed, f"{stats['same_image']:.3f}", f"{stats['different_image']:.3f}",
                     f"{stats['zero']}/{stats['n']}（{stats['zero']/stats['n']:.1%}）", zero])
    tables["overlap"] = table(["种子", "同图平均重合格数", "同类异图平均重合格数", "同图零重合",
                               "两者均答对时零重合"], rows)
    return tables


def refresh_report(metrics, cases, path, update=False):
    contents = make_tables(metrics, cases, path)
    if not update:
        # Never pair predictions from a new device with the submitted case commentary.
        sections = ["# Reproduction", "Numerical results for this run. See figures/ for the plots."]
        for key, body in contents.items():
            sections.extend(["## " + key.replace("_", " "), body])
        for fig in sorted((HERE / "figures").glob("*.png")):
            sections.append(f"![{fig.stem}](figures/{fig.name})")
        (HERE / "results.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
        return
    target = HERE / "report.md"
    text = target.read_text(encoding="utf-8")
    for key, body in contents.items():
        start, end = f"<!-- BEGIN {key} -->", f"<!-- END {key} -->"
        new = start + "\n\n" + body + "\n\n" + end
        text, count = re.subn(re.escape(start) + ".*?" + re.escape(end),
                              lambda _: new, text, flags=re.S)
        if count != 1:
            raise ValueError(f"Missing or duplicate report field {key}")
    target.write_text(text, encoding="utf-8")
