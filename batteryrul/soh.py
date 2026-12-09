"""Experiment 1: state-of-health (capacity) estimation from health indicators.

Protocol: leave-one-cell-out cross-validation. The model never sees any cycle of the test cell,
which measures how well it transfers to a new battery (the realistic setting).
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import CHARGE_FEATURES, DISCHARGE_FEATURES, IMPEDANCE_FEATURES

FEATURE_SETS = {
    "Charge curve": CHARGE_FEATURES,
    "Early discharge": DISCHARGE_FEATURES,
    "Impedance": IMPEDANCE_FEATURES,
    "Charge + discharge": CHARGE_FEATURES + DISCHARGE_FEATURES,
    "All": CHARGE_FEATURES + DISCHARGE_FEATURES + IMPEDANCE_FEATURES,
}


def make_models(seed=0):
    return {
        "Ridge regression": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                               random_state=seed, n_jobs=-1),
        "Gradient boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                           max_leaf_nodes=15, random_state=seed),
        "Gaussian process": make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel(1.0) * RBF(length_scale=np.ones(1)) + WhiteKernel(1e-3),
            normalize_y=True, random_state=seed, n_restarts_optimizer=2)),
        "Neural net (MLP)": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=0.1, max_iter=5000, random_state=seed)),
    }


def prepare(df):
    """Fill impedance gaps within each cell (it is measured less often than cycling)."""
    out = df.copy()
    out[IMPEDANCE_FEATURES] = out.groupby("cell")[IMPEDANCE_FEATURES].transform(
        lambda s: s.ffill().bfill())
    # first charge of each test is a partial top-up, not a full CC-CV charge
    first = out.groupby("cell")["cycle"].transform("min") == out["cycle"]
    out.loc[first, CHARGE_FEATURES] = np.nan
    out[CHARGE_FEATURES] = out.groupby("cell")[CHARGE_FEATURES].transform(lambda s: s.bfill())
    return out


REF_CYCLES = 5   # cycles used as the "as-new" reference of each cell


def add_relative(df, features, ref_cycles=REF_CYCLES):
    """Express every feature and the target relative to the cell's first `ref_cycles` cycles.

    In practice this is one reference measurement when a battery is commissioned. It removes
    cell-to-cell offsets (e.g. B0006 starts at 2.03 Ah, the others near 1.86 Ah).
    """
    out = df.copy()
    base = df[df["cycle"] <= ref_cycles].groupby("cell")[features + ["capacity"]].mean()
    for f in features:
        out[f] = df[f] - df["cell"].map(base[f])
    out["cap_ref"] = df["cell"].map(base["capacity"])
    out["target"] = df["capacity"] - out["cap_ref"]
    return out


def _xy(df, features, mode):
    if mode == "relative":
        r = add_relative(df, features)
        return r[features].values, r["target"].values, r["cap_ref"].values
    return df[features].values, df["capacity"].values, np.zeros(len(df))


def _fit(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if hasattr(model, "steps") and isinstance(model.steps[-1][1], GaussianProcessRegressor):
            gp = model.steps[-1][1]
            gp.kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(X.shape[1])) + \
                WhiteKernel(1e-3)
        model.fit(X, y)
    return model


def leave_one_cell_out(df, features, model_name, mode="relative", seed=0):
    """Out-of-cell capacity predictions for every cycle of every cell."""
    X, y, offset = _xy(df, features, mode)
    cells = df["cell"].values
    preds = np.full(len(df), np.nan)
    for cell in np.unique(cells):
        tr, te = cells != cell, cells == cell
        m = _fit(make_models(seed)[model_name], X[tr], y[tr])
        preds[te] = m.predict(X[te]) + offset[te]
    return pd.Series(preds, index=df.index)


def scores(y, p):
    err = p - y
    return {"rmse_ah": float(np.sqrt(np.mean(err ** 2))), "mae_ah": float(np.mean(np.abs(err))),
            "mape_pct": float(np.mean(np.abs(err) / y) * 100),
            "max_err_ah": float(np.max(np.abs(err)))}


def benchmark(df, feature_sets=FEATURE_SETS, models=None, modes=("absolute", "relative"),
              seed=0, progress=True):
    """Every (feature set x model x feature reference) combination, leave-one-cell-out."""
    df = prepare(df)
    models = models or list(make_models().keys())
    rows, preds = [], {}
    for mode in modes:
        for fs_name, feats in feature_sets.items():
            for m in models:
                p = leave_one_cell_out(df, feats, m, mode, seed)
                preds[(mode, fs_name, m)] = p
                for cell in df["cell"].unique():
                    mask = df["cell"] == cell
                    rows.append({"reference": mode, "features": fs_name, "model": m,
                                 "cell": cell,
                                 **scores(df.loc[mask, "capacity"].values, p[mask].values)})
                if progress:
                    r = scores(df["capacity"].values, p.values)
                    print(f"  {mode:<9} {fs_name:<20} {m:<18} RMSE {r['rmse_ah'] * 1000:6.1f} mAh")
    return pd.DataFrame(rows), preds, df


# ------------------------------------------------------------------------- uncertainty
def conformal_intervals(df, features, model_name, alpha=0.1, mode="relative", seed=0):
    """Split-conformal prediction intervals that respect the cell-level grouping.

    For each test cell, residuals are collected with an inner leave-one-cell-out loop on the
    *training* cells only, so calibration also reflects cell-to-cell differences. The interval
    is prediction +/- the ceil((n+1)(1-alpha))/n quantile of absolute residuals.
    """
    X, y_all, offset = _xy(df, features, mode)
    cells = df["cell"].values
    rows = []
    for cell in np.unique(cells):
        train_cells = [c for c in np.unique(cells) if c != cell]
        resid = []
        for inner in train_cells:
            tr = np.isin(cells, train_cells) & (cells != inner)
            ca = cells == inner
            m = _fit(make_models(seed)[model_name], X[tr], y_all[tr])
            resid.append(np.abs(m.predict(X[ca]) - y_all[ca]))
        resid = np.concatenate(resid)
        n = len(resid)
        q = np.quantile(resid, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
        tr, te = np.isin(cells, train_cells), cells == cell
        m = _fit(make_models(seed)[model_name], X[tr], y_all[tr])
        p = m.predict(X[te]) + offset[te]
        y = df.loc[te, "capacity"].values
        test = df[te]
        rows.append(pd.DataFrame({"cell": cell, "cycle": test["cycle"].values, "y": y, "pred": p,
                                  "lo": p - q, "hi": p + q}))
    return pd.concat(rows, ignore_index=True)


def gp_native_intervals(df, features, alpha=0.1, seed=0):
    """The Gaussian process's own Bayesian intervals, for comparison with conformal ones."""
    from scipy import stats
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for cell in df["cell"].unique():
        train, test = df[df["cell"] != cell], df[df["cell"] == cell]
        m = _fit(make_models(seed)["Gaussian process"], train[features].values,
                 train["capacity"].values)
        Xs = m.steps[0][1].transform(test[features].values)
        mu, sd = m.steps[-1][1].predict(Xs, return_std=True)
        rows.append(pd.DataFrame({"cell": cell, "cycle": test["cycle"].values,
                                  "y": test["capacity"].values, "pred": mu,
                                  "lo": mu - z * sd, "hi": mu + z * sd}))
    return pd.concat(rows, ignore_index=True)


def coverage_table(intervals, label):
    g = intervals.assign(inside=(intervals.y >= intervals.lo) & (intervals.y <= intervals.hi),
                         width=intervals.hi - intervals.lo)
    t = g.groupby("cell").agg(coverage=("inside", "mean"), width_mah=("width", "mean"))
    t.loc["All"] = [g["inside"].mean(), g["width"].mean()]
    t["width_mah"] *= 1000
    t["method"] = label
    return t.reset_index()
