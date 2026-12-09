"""
Run every experiment, save tables and figures, and write results/RESULTS.md.

  python run_experiments.py              # everything (~6-8 min on a laptop CPU)
  python run_experiments.py --fast       # fewer models, no LSTM (~1 min)
"""

import argparse
import os

import numpy as np
import pandas as pd

from batteryrul import plots
from batteryrul.data import CELLS, EOL_AH, eol_cycle, load
from batteryrul.prognostics import (fleet_prior, linear_extrapolation, lstm_ensemble,
                                    particle_filter, rul_experiment, calibrate_pf)
from batteryrul.soh import (FEATURE_SETS, benchmark, conformal_intervals, coverage_table,
                            gp_native_intervals, prepare)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = lambda name: os.path.join(args.out, name)  # noqa: E731

    df = load()
    caps = {c: df[df["cell"] == c]["capacity"].values for c in CELLS}
    print("\nData:", {c: len(v) for c, v in caps.items()}, "cycles;",
          "EOL cycles:", {c: eol_cycle(v) for c, v in caps.items()})
    plots.plot_capacity(df, EOL_AH, out("capacity_fade.png"))

    # ------------------------------------------------------------ experiment 1: SOH
    print("\n[1] State-of-health estimation, leave-one-cell-out")
    models = ["Ridge regression", "Gradient boosting", "Gaussian process"] if args.fast else None
    res, preds, dfp = benchmark(df, models=models)
    res.to_csv(out("soh_results.csv"), index=False)
    overall = res.groupby(["reference", "features", "model"])["rmse_ah"].mean() * 1000
    for mode in ("absolute", "relative"):
        tbl = overall[mode].unstack("features")[list(FEATURE_SETS)]
        plots.plot_soh_heatmap(tbl, out(f"soh_heatmap_{mode}.png"),
                               f"SOH error on unseen cells, RMSE in mAh - {mode} features")
    best = overall.idxmin()
    print(f"    best: {best} -> {overall.min():.1f} mAh")
    allf = FEATURE_SETS["All"]
    plots.plot_soh_predictions(dfp, {
        "Ridge, relative": preds[("relative", "All", "Ridge regression")],
        "Gradient boosting, relative": preds[("relative", "All", "Gradient boosting")],
        "Gaussian process, absolute": preds[("absolute", "All", "Gaussian process")],
    }, out("soh_predictions.png"))

    # ------------------------------------------------------------ uncertainty
    print("\n[1b] 90% prediction intervals: conformal vs Gaussian-process native")
    conf = conformal_intervals(dfp, allf, "Ridge regression", alpha=0.1, mode="relative")
    conf_gp = conformal_intervals(dfp, allf, "Gaussian process", alpha=0.1, mode="absolute")
    gp = gp_native_intervals(dfp, allf, alpha=0.1)
    cov = pd.concat([coverage_table(conf, "Conformal (Ridge, relative)"),
                     coverage_table(conf_gp, "Conformal (GP, absolute)"),
                     coverage_table(gp, "GP Bayesian interval")], ignore_index=True)
    cov.to_csv(out("soh_interval_coverage.csv"), index=False)
    print(cov[cov["cell"] == "All"].round(3).to_string(index=False))
    plots.plot_conformal(conf, "Split-conformal 90% intervals, Ridge on relative features "
                               "(calibrated on other cells only)", out("soh_conformal.png"))
    plots.plot_conformal(gp, "Gaussian-process native 90% intervals (absolute features)",
                         out("soh_gp_intervals.png"))

    # ------------------------------------------------------------ experiment 2: RUL
    print("\n[2] Remaining-useful-life prognostics, leave-one-cell-out")
    rul, _ = rul_experiment(caps, EOL_AH, lstm=not args.fast)
    rul.to_csv(out("rul_results.csv"), index=False)
    summ = rul.groupby("method").agg(
        mae_cycles=("abs_error", "mean"), relative_accuracy=("relative_accuracy", "mean"),
        alpha_lambda=("alpha_lambda_ok", "mean"),
        interval_coverage=("interval_covers_truth", "mean"),
        interval_width=("interval_width", "mean")).sort_values("mae_cycles")
    summ.to_csv(out("rul_summary.csv"))
    print(summ.round(2).to_string())
    plots.plot_rul_errors(rul, out("rul_errors.png"))

    # one illustrative snapshot
    cell, k = "B0005", 80
    train = {c: v for c, v in caps.items() if c != cell}
    params, _ = calibrate_pf(train, EOL_AH)
    snap = {"Linear extrapolation": linear_extrapolation(caps[cell], k, EOL_AH),
            "Particle filter (vague prior)": particle_filter(caps[cell], k, EOL_AH, None, **params),
            "Particle filter (fleet prior)": particle_filter(caps[cell], k, EOL_AH,
                                                             fleet_prior(list(train.values())),
                                                             **params)}
    if not args.fast:
        snap["LSTM ensemble"] = lstm_ensemble(caps[cell], k, EOL_AH, list(train.values()))
    plots.plot_rul_example(caps, cell, k, snap, EOL_AH, out("rul_example.png"))

    write_report(args.out, res, cov, rul, summ, best, overall)
    print(f"\nResults and figures saved to {os.path.abspath(args.out)}")


def write_report(folder, res, cov, rul, summ, best, overall):
    lines = ["# Results", "", "Generated by `run_experiments.py`.", "",
             "## Experiment 1: SOH estimation (RMSE in mAh, leave-one-cell-out)", ""]
    for mode in ("relative", "absolute"):
        tbl = overall[mode].unstack("features")[list(FEATURE_SETS)].round(1)
        lines += [f"### {mode.capitalize()} features", "", tbl.to_markdown(), ""]
    lines += [f"Best: **{best}** = {overall.min():.1f} mAh", "",
              "## Prediction-interval coverage (target 90%)", "",
              cov.round(3).to_markdown(index=False), "",
              "## Experiment 2: RUL prognostics", "", summ.round(2).to_markdown(), "",
              rul[["cell", "k", "method", "true_eol", "pred_eol", "lo", "hi", "error_cycles"]]
              .round(1).to_markdown(index=False), ""]
    with open(os.path.join(folder, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
