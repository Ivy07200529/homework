"""CLI for the complete assignment, checkpoint-only inference and figure rebuilds."""
import argparse
import json
import data

from ablations import plan
from data import HERE, RUNS, data_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["all", "infer", "report"])
    parser.add_argument("--data", help="Path to the course dermamnist_28.npz")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--resume", action="store_true", help="Reuse completed training jobs in stage all")
    parser.add_argument("--update-report", action="store_true", help="Refresh in-place after reviewing the run")
    args = parser.parse_args()
    path = data_path(args.data)
    if not path.is_file():
        parser.error(f"Missing dataset: {path}")
    if args.stage != "infer":
        ref = path.with_name("baseline_scores.json")
        if not ref.is_file():
            parser.error(f"Missing course scores: {ref}")
        json.loads(ref.read_text(encoding="utf-8"))
    output = HERE if args.update_report else RUNS / "reproduced"
    output.mkdir(parents=True, exist_ok=True)
    data.HERE = output
    if args.stage == "all":
        from train import train_jobs
        train_jobs(path, resume=args.resume, device=args.device)

    if args.stage in ("all", "infer"):
        from infer import infer_jobs, write_json
        jobs = [key for key in plan() if (RUNS / key / "best.pt").is_file()]
        if not jobs:
            parser.error("No local checkpoints. Run --stage all before --stage infer.")
        metrics = infer_jobs(jobs, path, args.device)
        if len(jobs) == len(plan()):
            write_json(output / "preds/metrics.json", metrics)
        if args.stage == "infer":
            return
    else:
        metrics = {key: json.loads((RUNS / key / "metrics.json").read_text(encoding="utf-8"))
                   for key in plan()}

    from explain import make_explanations
    from plots import all_plots
    from tables import refresh_report
    from statistics_check import compare_models
    from probe import run_probe
    all_plots(path, metrics)
    cases = make_explanations(path, args.device)
    compare_models(metrics)
    run_probe(path, args.device)
    refresh_report(metrics, cases, path, args.update_report)
    from reader import build_reader
    build_reader(output, full=args.update_report)
    print("Results:", output)


if __name__ == "__main__":
    main()
