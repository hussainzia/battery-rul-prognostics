"""Experiment 2: remaining-useful-life (RUL) prognostics from the capacity history.

At a prediction cycle k we only know the test cell's capacities up to k. Each method predicts the
cycle at which capacity falls to the end-of-life threshold (1.4 Ah), with uncertainty.

Methods
  Linear extrapolation   least-squares line through the observed capacities
  Particle filter        Bayesian state-space model (capacity + fade rate) whose prior fade rate
                         comes from the *other* cells ("fleet knowledge")
  Particle filter, vague the same filter with an uninformative prior (ablation)
  LSTM ensemble          recurrent network trained on the other cells' trajectories plus the
                         observed part of this one, forecasting recursively
"""

import numpy as np
from scipy import stats

HORIZON = 400   # longest forecast, in cycles


def _first_crossing(path, threshold, start):
    below = np.where(path <= threshold)[0]
    return start + int(below[0]) + 1 if len(below) else np.nan


# --------------------------------------------------------------------------- baseline
def linear_extrapolation(caps, k, threshold, **_):
    x = np.arange(1, k + 1)
    slope, icpt = np.polyfit(x, caps[:k], 1)
    if slope >= 0:
        return {"median": np.nan, "lo": np.nan, "hi": np.nan}
    eol = (threshold - icpt) / slope
    return {"median": float(max(eol, k)), "lo": np.nan, "hi": np.nan}


# --------------------------------------------------------------------------- particle filter
def fleet_prior(train_caps, ref_cycles=5):
    """Mean and spread of the relative fade rate (fraction of initial capacity per cycle)."""
    rates = []
    for y in train_caps:
        rel = y / y[:ref_cycles].mean()
        rates.append(np.polyfit(np.arange(1, len(rel) + 1), rel, 1)[0])
    rates = np.array(rates)
    mu = rates.mean()
    sd = max(rates.std(ddof=1) if len(rates) > 1 else 0, 0.35 * abs(mu))
    return float(mu), float(sd)


def particle_filter(caps, k, threshold, prior=None, n=4000, seed=0, ref_cycles=5,
                    q_level=1.5e-3, q_rate=2e-5, obs_sd=0.012, obs_df=3.0, **_):
    """Bootstrap particle filter on relative capacity s_t and fade rate r_t.

        s_t = s_{t-1} + r_{t-1} + w_t       w ~ N(0, q_level^2)   (also absorbs regeneration)
        r_t = r_{t-1} + e_t                 e ~ N(0, q_rate^2)    (rate can drift / accelerate)
        y_t = s_t + v_t                     v ~ Student-t(obs_df) (robust to capacity spikes)

    prior=(mu, sd) for the initial fade rate; None = vague prior N(0, 0.01^2).
    Returns the median and 90% interval of the predicted end-of-life cycle.
    """
    rng = np.random.default_rng(seed)
    ref = caps[:ref_cycles].mean()
    y = caps[:k] / ref
    thr = threshold / ref
    mu, sd = prior if prior is not None else (0.0, 0.01)

    s = y[0] + rng.normal(0, 0.01, n)
    r = rng.normal(mu, sd, n)
    w = np.full(n, 1.0 / n)
    for t in range(1, k):
        s = s + r + rng.normal(0, q_level, n)
        r = r + rng.normal(0, q_rate, n)
        w *= stats.t.pdf((y[t] - s) / obs_sd, obs_df)
        w += 1e-300
        w /= w.sum()
        if 1.0 / np.sum(w ** 2) < n / 2:                      # systematic resampling
            pos = (rng.random() + np.arange(n)) / n
            idx = np.minimum(np.searchsorted(np.cumsum(w), pos), n - 1)
            s, r, w = s[idx], r[idx], np.full(n, 1.0 / n)

    # forecast every particle forward until it crosses the threshold
    idx = rng.choice(n, size=n, p=w)
    s, r = s[idx].copy(), r[idx].copy()
    eol = np.full(n, np.nan)
    for h in range(1, HORIZON + 1):
        s = s + r + rng.normal(0, q_level, n)
        r = r + rng.normal(0, q_rate, n)
        hit = np.isnan(eol) & (s <= thr)
        eol[hit] = k + h
        if not np.isnan(eol).any():
            break
    eol[np.isnan(eol)] = k + HORIZON
    return {"median": float(np.median(eol)), "lo": float(np.quantile(eol, 0.05)),
            "hi": float(np.quantile(eol, 0.95)), "samples": eol}


# --------------------------------------------------------------------------- LSTM
def lstm_ensemble(caps, k, threshold, train_caps, window=20, members=5, epochs=400, seed=0,
                  ref_cycles=5, **_):
    """Small LSTMs trained on the *shape* of recent fade, rolled forward recursively.

    Input: the last `window` relative capacities minus the latest one (so the network sees the
    local trend, not the absolute level). Target: the next one-cycle change. Training data: every
    window of the other cells plus the observed part of this cell.
    """
    import torch
    from torch import nn

    def rel(y):
        return y / y[:ref_cycles].mean() - 1.0

    seqs = [rel(y) for y in train_caps] + [rel(caps[:k])]
    X, Y = [], []
    for sq in seqs:
        for i in range(len(sq) - window):
            w = sq[i:i + window]
            X.append(w - w[-1])
            Y.append(sq[i + window] - sq[i + window - 1])
    X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)
    Y = torch.tensor(np.array(Y), dtype=torch.float32).unsqueeze(-1)
    scale = float(Y.std()) or 1.0
    thr = threshold / caps[:ref_cycles].mean() - 1.0

    eols = []
    for m in range(members):
        torch.manual_seed(seed + m)
        lstm, head = nn.LSTM(1, 32, batch_first=True), nn.Linear(32, 1)

        def f(x):
            return head(lstm(x * 20)[0][:, -1])

        opt = torch.optim.Adam(list(lstm.parameters()) + list(head.parameters()), lr=5e-3)
        for _ in range(epochs):
            opt.zero_grad()
            loss = nn.functional.mse_loss(f(X), Y / scale)
            loss.backward()
            opt.step()
        hist = list(rel(caps[:k]))
        eol = k + HORIZON
        with torch.no_grad():
            for h in range(1, HORIZON + 1):
                w = np.array(hist[-window:])
                x = torch.tensor(w - w[-1], dtype=torch.float32).view(1, window, 1)
                hist.append(hist[-1] + float(f(x)) * scale)
                if hist[-1] <= thr:
                    eol = k + h
                    break
        eols.append(eol)
    eols = np.array(eols, float)
    return {"median": float(np.median(eols)), "lo": float(eols.min()), "hi": float(eols.max()),
            "samples": eols}


# --------------------------------------------------------------------------- calibration
PF_GRID = [{"q_level": ql, "q_rate": qr} for ql in (1.5e-3, 3e-3, 5e-3) for qr in (2e-5, 1e-4)]


def calibrate_pf(train, threshold, points=(40, 60, 80), grid=PF_GRID, n=2000, seed=0):
    """Choose the filter's noise levels using ONLY the training cells (nested, no test data).

    Each training cell that reaches end of life is predicted from the remaining training cells'
    prior; the setting with the lowest mean absolute RUL error wins.
    """
    from .data import eol_cycle
    scored = []
    for params in grid:
        errs = []
        for name, y in train.items():
            true = eol_cycle(y, threshold)
            if true is None:
                continue                                   # censored cell: no ground truth
            prior = fleet_prior([v for c, v in train.items() if c != name])
            for k in points:
                if k >= true:
                    continue
                p = particle_filter(y, k, threshold, prior=prior, n=n, seed=seed, **params)
                errs.append(abs(p["median"] - true))
        scored.append((np.mean(errs) if errs else np.inf, params))
    scored.sort(key=lambda t: t[0])
    return scored[0][1], scored


# --------------------------------------------------------------------------- metrics
def rul_metrics(true_eol, k, pred, alpha=0.2):
    """Error in cycles, relative accuracy and the alpha-lambda criterion (Saxena et al. 2008)."""
    true_rul = true_eol - k
    pred_rul = pred["median"] - k
    err = pred_rul - true_rul
    ra = 1 - abs(err) / true_rul if true_rul > 0 else np.nan
    covered = (pred["lo"] <= true_eol <= pred["hi"]) if np.isfinite(pred.get("lo", np.nan)) \
        else np.nan
    return {"true_rul": true_rul, "pred_rul": pred_rul, "error_cycles": err,
            "abs_error": abs(err), "relative_accuracy": ra,
            "alpha_lambda_ok": bool(abs(err) <= alpha * true_rul),
            "interval_covers_truth": covered,
            "interval_width": pred["hi"] - pred["lo"] if np.isfinite(pred.get("lo", np.nan))
            else np.nan}


def rul_experiment(caps, threshold, points=(40, 60, 80), lstm=True, progress=True, seed=0):
    """Leave-one-cell-out RUL benchmark. `caps` maps cell -> capacity array."""
    from .data import eol_cycle
    rows, samples = [], {}
    for cell, y in caps.items():
        true = eol_cycle(y, threshold)
        if true is None:
            continue                                       # censored: cannot be scored
        train = {c: v for c, v in caps.items() if c != cell}
        prior = fleet_prior(list(train.values()))
        params, _ = calibrate_pf(train, threshold, points, seed=seed)
        for k in points:
            if k >= true:
                continue
            preds = {
                "Linear extrapolation": linear_extrapolation(y, k, threshold),
                "Particle filter (vague prior)": particle_filter(y, k, threshold, prior=None,
                                                                 seed=seed, **params),
                "Particle filter (fleet prior)": particle_filter(y, k, threshold, prior=prior,
                                                                 seed=seed, **params),
            }
            if lstm:
                preds["LSTM ensemble"] = lstm_ensemble(y, k, threshold, list(train.values()),
                                                       seed=seed)
            for name, p in preds.items():
                rows.append({"cell": cell, "k": k, "method": name, "true_eol": true,
                             "pred_eol": p["median"], "lo": p["lo"], "hi": p["hi"],
                             "pf_q_level": params["q_level"], "pf_q_rate": params["q_rate"],
                             **rul_metrics(true, k, p)})
                if "samples" in p:
                    samples[(cell, k, name)] = p["samples"]
            if progress:
                print(f"  {cell} @ cycle {k}: true EOL {true} | " + ", ".join(
                    f"{n.split(' (')[0][:10]}{' ' + n.split('(')[1][:5] if '(' in n else ''} "
                    f"{p['median']:.0f}" for n, p in preds.items()))
    import pandas as pd
    return pd.DataFrame(rows), samples
