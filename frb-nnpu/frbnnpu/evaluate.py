"""Predictions, observed-label diagnostics and checks against the paper figures."""
import json

import numpy as np
import pandas as pd

from . import ROOT, FEATURES
from .data import inputs, samples
from .model import deep_attributions, predict, read_model

PAPER_COUNTS = {"train": [155, 327, 0, 37], "test": [1078, 1659, 5, 27],
                "full": [1268, 1922, 9, 71]}
# Figure 5 bar lengths, in input order. Only used as a verification target.
PAPER_IMPORTANCE = [0.100124, 0.013089, 0.001300, 0.053017, 0.237969]


def roc(label, scores):
    """Group equal thresholds. Unlabeled rows supply the apparent FPR denominator."""
    idx = np.argsort(-scores, kind="stable")
    y = np.asarray(label, dtype=int)[idx]
    end = np.r_[np.diff(scores[idx]) != 0, True]
    pos = np.r_[0, np.cumsum(y)[end]]
    unl = np.r_[0, np.cumsum(1-y)[end]]
    tpr, fpr = pos / pos[-1], unl / unl[-1]
    auc = (np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2).sum()
    return pd.DataFrame({"apparent_fpr": fpr, "tpr": tpr}), float(auc)


def classify(df, layers):
    df = df.copy()
    score = predict(layers, inputs(df))
    df["score"] = score
    df["predicted"] = (score >= 0.5).astype(int)
    df["q_width_ms"] = df.q * df.width_ms
    curve, auc = roc(df.label, score)
    counts = np.bincount(2*df.label + df.predicted, minlength=4).tolist()
    rec = counts[3] / (counts[2] + counts[3])
    return df, curve, dict(n=len(df), auc=auc, counts=counts, recall=rec)


def evaluate(mode, out, figures=True, run=None):
    """Evaluate frozen weights, or a separate user training run."""
    model_file = (ROOT / "models" / mode if run is None else run) / "model.npz"
    layers, prior = read_model(model_file)
    paper = run is None and mode == "paper"
    frames = samples(mode)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, frame in frames.items():
        df, curve, summary = classify(frame, layers)
        frames[name] = df
        metrics[name] = summary
        if paper:
            np.testing.assert_array_equal(summary["counts"], PAPER_COUNTS[name])
        df.to_csv(out / (name + ".csv"), index=False)
        if name == "train":
            curve.to_csv(out / "roc.csv", index=False)
            train_curve = curve
        print(f"{mode:10} {name:5}  AUC={summary['auc']:.5f}  "
              f"counts={summary['counts']}  recall={summary['recall']:.4f}")
    if paper:
        np.testing.assert_allclose(prior, 0.4669872224330902, atol=1e-9, rtol=0)
        np.testing.assert_allclose(metrics["train"]["auc"], 0.91634, atol=0.0005)
    full = frames["full"]
    full.loc[(full.label == 1) & (full.predicted == 0)].to_csv(out / "missed_repeaters.csv", index=False)
    report = dict(mode=mode, weights="bundled" if run is None else "retrained",
                  pi=prior, threshold=0.5, count_order=["U_low", "U_high", "P_low", "P_high"],
                  samples=metrics)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if figures:
        from .plots import render
        print("Computing full-background Deep SHAP values ...", flush=True)
        phi = deep_attributions(layers, inputs(full))
        importance = np.abs(phi).mean(axis=0)
        if paper:
            np.testing.assert_allclose(importance, PAPER_IMPORTANCE, rtol=0, atol=2e-5)
        per_row = pd.DataFrame(phi, columns=FEATURES)
        per_row.insert(0, "tns_name", full.tns_name.to_numpy())
        per_row.to_csv(out / "attributions.csv", index=False)
        pd.DataFrame({"feature": FEATURES, "mean_abs_shap": importance}).to_csv(
            out / "importance.csv", index=False)
        caption = "Paper replay" if paper else "Corrected inputs"
        if run is not None:
            caption = f"Retrained model · {mode} inputs"
        render(out / "figures", full, train_curve, metrics, importance, caption)
    return report


def distance_audit(out):
    """Compare inputs at fixed paper weights. This isolates preprocessing effects."""
    out.mkdir(parents=True, exist_ok=True)
    layers, _ = read_model(ROOT / "models" / "paper" / "model.npz")
    old, only, corrected = [samples(mode) for mode in ("paper", "distance_only", "corrected")]
    rows = []
    for name, paper in old.items():
        df = paper[["origin", "tns_name", "label", "dm_excess"]].copy()
        df["paper_z"] = paper.z
        df["corrected_z"] = corrected[name].z
        df["at_z_floor"] = corrected[name].at_z_floor
        for feature in ("log_energy", "log_luminosity", "log_tb"):
            df["distance_delta_" + feature] = only[name][feature] - paper[feature]
            df["total_delta_" + feature] = corrected[name][feature] - paper[feature]
        reference = predict(layers, inputs(paper)) >= 0.5
        for label, d in [("paper", paper), ("distance_only", only[name]), ("corrected", corrected[name])]:
            classified, _, s = classify(d, layers)
            df["score_" + label] = classified.score
            changed = classified.predicted != reference
            df["switched_" + label] = changed
            rows.append([name, label, s["auc"], *s["counts"], int(changed.sum())])
        df.to_csv(out / (name + ".csv"), index=False)
    columns = ["sample", "inputs", "auc", "U_low", "U_high", "P_low", "P_high", "switched"]
    summary = pd.DataFrame(rows, columns=columns)
    summary.to_csv(out / "fixed_weights.csv", index=False)
    print(summary.to_string(index=False))
