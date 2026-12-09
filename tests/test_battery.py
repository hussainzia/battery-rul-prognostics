import numpy as np
import pandas as pd
import pytest

from batteryrul.data import (CHARGE_FEATURES, DISCHARGE_FEATURES, LEAKY_FEATURES, _time_between,
                             charge_features, discharge_features, eol_cycle)
from batteryrul.prognostics import (calibrate_pf, fleet_prior, linear_extrapolation,
                                    particle_filter, rul_metrics)
from batteryrul.soh import add_relative, conformal_intervals, coverage_table


def synthetic_cell(n=150, c0=1.9, rate=-0.004, noise=0.005, seed=0):
    rng = np.random.default_rng(seed)
    return c0 + rate * np.arange(n) + rng.normal(0, noise, n)


def test_eol_cycle_and_censoring():
    assert eol_cycle([1.6, 1.5, 1.41, 1.40, 1.3]) == 4
    assert eol_cycle([1.6, 1.5, 1.45]) is None


def test_time_between_interpolates_falling_curve():
    t = np.arange(0, 101, 1.0)
    v = 4.2 - 0.01 * t          # 4.2 V -> 3.2 V
    assert _time_between(t, v, 3.9, 3.7) == pytest.approx(20, abs=1.01)


def test_leaky_feature_is_not_used_as_input():
    assert not set(LEAKY_FEATURES) & set(DISCHARGE_FEATURES + CHARGE_FEATURES)


def test_discharge_features_on_synthetic_curve():
    t = np.linspace(0, 3000, 600)
    i = np.r_[np.zeros(5), -2 * np.ones(595)]
    v = np.r_[np.full(5, 4.2), 4.0 - 1.2 * (t[5:] - t[5]) / 3000]
    temp = 24 + 10 * t / 3000
    f = discharge_features({"Time": t, "Voltage_measured": v, "Temperature_measured": temp,
                            "Current_measured": i, "Capacity": 1.7})
    assert f["capacity"] == 1.7
    assert f["dis_v_drop_60s"] > 0.2
    assert f["dis_t_3p9_3p7"] == pytest.approx(500, rel=0.02)


def test_charge_features_cc_then_cv():
    t = np.arange(0, 4000, 10.0)
    v = np.minimum(3.6 + t / 2000, 4.2)
    i = np.where(v < 4.2, 1.5, np.maximum(1.5 * np.exp(-(t - 1200) / 400), 0.01))
    f = charge_features({"Time": t, "Voltage_measured": v, "Current_measured": i,
                         "Temperature_measured": 24 + 0 * t})
    assert f["chg_cc_time"] == pytest.approx(1200, abs=15)
    assert f["chg_cv_time"] > 0


def test_relative_features_remove_cell_offset():
    df = pd.DataFrame({"cell": ["A"] * 10 + ["B"] * 10, "cycle": list(range(1, 11)) * 2,
                       "x": list(range(10)) + [v + 100 for v in range(10)],
                       "capacity": [2.0 - 0.01 * c for c in range(10)] * 2})
    r = add_relative(df, ["x"], ref_cycles=5)
    a, b = r[r.cell == "A"], r[r.cell == "B"]
    assert np.allclose(a["x"].values, b["x"].values)
    assert np.allclose(a["target"].values, b["target"].values)


def test_fleet_prior_recovers_rate():
    cells = [synthetic_cell(rate=-0.004, seed=s) for s in range(3)]
    mu, sd = fleet_prior(cells)
    assert mu == pytest.approx(-0.004 / 1.9, rel=0.1)
    assert sd > 0


def test_particle_filter_predicts_linear_fade():
    y = synthetic_cell(n=200, rate=-0.004, noise=0.003)
    true = eol_cycle(y)                                  # ~ cycle 125
    prior = fleet_prior([synthetic_cell(rate=-0.004, seed=s) for s in (5, 6)])
    p = particle_filter(y, 60, 1.4, prior=prior, n=2000, q_level=3e-3)
    assert abs(p["median"] - true) < 15
    assert p["lo"] <= p["median"] <= p["hi"]


def test_linear_extrapolation_exact_on_noise_free_line():
    y = 1.9 - 0.005 * np.arange(1, 201) + 0.005       # crosses 1.4 at cycle 101
    p = linear_extrapolation(y, 50, 1.4)
    assert p["median"] == pytest.approx(101, abs=0.5)


def test_rul_metrics_alpha_lambda():
    r = rul_metrics(true_eol=120, k=60, pred={"median": 125, "lo": 110, "hi": 140})
    assert r["true_rul"] == 60 and r["error_cycles"] == 5
    assert r["alpha_lambda_ok"] and r["interval_covers_truth"]


def test_calibration_uses_only_training_cells():
    train = {"a": synthetic_cell(seed=1), "b": synthetic_cell(seed=2),
             "c": synthetic_cell(seed=3)}
    params, scored = calibrate_pf(train, 1.4, points=(60,), n=500,
                                  grid=[{"q_level": 3e-3, "q_rate": 2e-5}])
    assert params == {"q_level": 3e-3, "q_rate": 2e-5}
    assert np.isfinite(scored[0][0])


def test_conformal_interval_covers_on_exchangeable_cells():
    rng = np.random.default_rng(0)
    rows = []
    for c in "ABCD":
        x = rng.normal(0, 1, 200)
        rows.append(pd.DataFrame({"cell": c, "cycle": np.arange(1, 201), "f": x,
                                  "capacity": 1.5 + 0.1 * x + rng.normal(0, 0.02, 200)}))
    df = pd.concat(rows, ignore_index=True)
    iv = conformal_intervals(df, ["f"], "Ridge regression", alpha=0.1, mode="absolute")
    cov = coverage_table(iv, "x")
    assert cov.loc[cov.cell == "All", "coverage"].item() == pytest.approx(0.9, abs=0.06)
