"""Run the CHIME/FRB analysis from a checkout with no external data paths."""
import argparse
import csv
import json
import os
from pathlib import Path

# Small dense products run faster without per-product thread scheduling.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from . import ROOT
from .evaluate import distance_audit, evaluate


def comparison(out, reports):
    with (out / "comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["experiment", "sample", "pi", "auc", "recall",
                         "U_low", "U_high", "P_low", "P_high"])
        for name, report in reports.items():
            for sample, row in report["samples"].items():
                writer.writerow([name, sample, report["pi"], row["auc"], row["recall"], *row["counts"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["paper", "corrected", "audit", "all", "run"])
    parser.add_argument("--no-figures", action="store_true", help="Skip plots and Deep SHAP")
    parser.add_argument("--run", type=Path, help="Training directory for the 'run' task")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="Parent of result folders")
    args = parser.parse_args()
    if (args.task == "run") != (args.run is not None):
        parser.error("Use --run DIR exactly when evaluating a training run")
    if args.task == "run":
        meta = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
        if meta["mode"] not in ("paper", "corrected"):
            parser.error("Unexpected training mode")
        evaluate(meta["mode"], args.out / ("run-" + args.run.resolve().name),
                 not args.no_figures, args.run)
    else:
        tasks = ["paper", "corrected", "audit"] if args.task == "all" else [args.task]
        reports = {}
        for task in tasks:
            if task == "audit":
                distance_audit(args.out / task)
            else:
                reports[task] = evaluate(task, args.out / task, not args.no_figures)
        if args.task == "all":
            print("Matched-seed control on archived inputs")
            reports["control"] = evaluate("paper", args.out / "control", False,
                                          ROOT / "models" / "control")
            comparison(args.out, reports)
    print("Results:", args.out.resolve())


if __name__ == "__main__":
    main()
