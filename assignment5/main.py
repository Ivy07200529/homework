"""CLI for the complete assignment, checkpoint-only inference and figure rebuilds."""
import argparse
import json

from ablations import plan
from data import HERE, RUNS, data_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["all", "infer", "report"])
    parser.add_argument("--data", help="Path to the course dermamnist_28.npz")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--resume", action="store_true", help="Reuse completed training jobs in stage all")
    args = parser.parse_args()
    path = data_path(args.data)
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
            write_json(HERE / "preds/metrics.json", metrics)
        if args.stage == "infer":
            return
    else:
        metrics = {key: json.loads((RUNS / key / "metrics.json").read_text(encoding="utf-8"))
                   for key in plan()}

    from explain import make_explanations
    from plots import all_plots
    from tables import refresh_report
    all_plots(path, metrics)
    cases = make_explanations(path, args.device)
    refresh_report(metrics, cases, path)
    print("Figures and tables refreshed. Interpretations in Markdown refer to the submitted run.")


if __name__ == "__main__":
    main()
