"""NASA Ames PCoE Li-ion battery aging data: download, parse, and per-cycle feature extraction.

Data: B. Saha and K. Goebel (2007), "Battery Data Set", NASA Ames Prognostics Data Repository.
Four 18650 cells (B0005, B0006, B0007, B0018), 2 Ah rated, cycled at 24 C:
  charge     CC 1.5 A to 4.2 V, then CV until the current falls to 20 mA
  discharge  CC 2 A until 2.7 / 2.5 / 2.2 / 2.5 V (cells 5 / 6 / 7 / 18)
"""

import os
import urllib.request

import numpy as np
import pandas as pd

CELLS = ["B0005", "B0006", "B0007", "B0018"]
CUTOFF_V = {"B0005": 2.7, "B0006": 2.5, "B0007": 2.2, "B0018": 2.5}
RATED_AH = 2.0
EOL_AH = 1.4            # end of life = 70% of rated capacity (the usual convention for this data)
MIRROR = "https://raw.githubusercontent.com/GDUT-ZJJ/NASA/main/dataset/{cell}.mat"
RAW_DIR = os.path.join("data", "raw")
PROCESSED = os.path.join("data", "nasa_cycles.csv")


def download(raw_dir=RAW_DIR):
    os.makedirs(raw_dir, exist_ok=True)
    for cell in CELLS:
        path = os.path.join(raw_dir, f"{cell}.mat")
        if not os.path.exists(path):
            print(f"[data] downloading {cell}.mat (~16 MB)")
            urllib.request.urlretrieve(MIRROR.format(cell=cell), path)
    return raw_dir


def _time_between(t, v, hi, lo):
    """Seconds for a falling voltage curve to go from `hi` to `lo` (linear interpolation)."""
    idx = np.arange(len(v))
    if v.max() < hi or v.min() > lo:
        return np.nan
    i_hi = idx[v <= hi][0]
    i_lo = idx[v <= lo][0]
    return float(t[i_lo] - t[i_hi])


def charge_features(d):
    """Health indicators from a CC-CV charge. Degraded cells reach 4.2 V sooner (shorter CC
    phase) and spend longer in the CV phase."""
    t = np.asarray(d["Time"], float)
    v = np.asarray(d["Voltage_measured"], float)
    i = np.asarray(d["Current_measured"], float)
    temp = np.asarray(d["Temperature_measured"], float)
    if len(t) < 10:
        return None
    reach = np.where(v >= 4.195)[0]
    cc_end = reach[0] if len(reach) else len(t) - 1
    tail = np.where((np.arange(len(t)) > cc_end) & (i < 0.05))[0]
    cv_end = tail[0] if len(tail) else len(t) - 1
    return {
        "chg_cc_time": float(t[cc_end] - t[0]),
        "chg_cv_time": float(t[cv_end] - t[cc_end]),
        "chg_v_start": float(np.median(v[1:4])),
        "chg_temp_rise": float(temp[: cc_end + 1].max() - temp[0]),
        "chg_cc_ah": float(np.trapezoid(np.clip(i[: cc_end + 1], 0, None), t[: cc_end + 1]) / 3600),
    }


def discharge_features(d):
    """Health indicators from the early, cutoff-independent part of a 2 A discharge.

    The full discharge time is NOT used: at constant current it *is* the capacity (leakage).
    """
    t = np.asarray(d["Time"], float)
    v = np.asarray(d["Voltage_measured"], float)
    temp = np.asarray(d["Temperature_measured"], float)
    i = np.asarray(d["Current_measured"], float)
    on = np.where(i < -1.0)[0]                   # load applied
    if len(on) < 10:
        return None
    k0 = on[0]
    v0 = float(v[max(k0 - 1, 0)])
    k60 = np.searchsorted(t, t[k0] + 60)
    k60 = min(k60, len(v) - 1)
    k300 = min(np.searchsorted(t, t[k0] + 300), len(v) - 1)
    return {
        "dis_v_drop_60s": v0 - float(v[k60]),               # ohmic + fast polarisation
        "dis_v_300s": float(v[k300]),
        "dis_t_3p9_3p7": _time_between(t, v, 3.9, 3.7),
        "dis_temp_rise_300s": float(temp[k300] - temp[k0]),
        "dis_t_temp_max": float(t[int(np.argmax(temp))] - t[k0]),
        "capacity": float(d["Capacity"]),
    }


def parse_cell(path, cell):
    import scipy.io as sio
    m = sio.loadmat(path, simplify_cells=True)
    cycles = m[cell]["cycle"]
    rows, last_charge, last_imp = [], None, None
    k = 0
    for c in cycles:
        if c["type"] == "charge":
            last_charge = charge_features(c["data"])
        elif c["type"] == "impedance":
            re, rct = c["data"].get("Re"), c["data"].get("Rct")
            if np.isscalar(re) and np.isfinite(re) and 0 < re < 1:
                last_imp = {"imp_re": float(re), "imp_rct": float(np.real(rct))}
        elif c["type"] == "discharge":
            f = discharge_features(c["data"])
            if f is None:
                continue
            k += 1
            row = {"cell": cell, "cycle": k, "ambient_c": c["ambient_temperature"], **f}
            row.update(last_charge or {})
            row.update(last_imp or {})
            rows.append(row)
    return pd.DataFrame(rows)


def build_dataset(raw_dir=RAW_DIR, out=PROCESSED):
    download(raw_dir)
    df = pd.concat([parse_cell(os.path.join(raw_dir, f"{c}.mat"), c) for c in CELLS],
                   ignore_index=True)
    df["soh"] = df["capacity"] / RATED_AH
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    return df


def load(path=PROCESSED):
    """Per-cycle table (one row per discharge). Built from the raw files on first use."""
    if not os.path.exists(path):
        return build_dataset(out=path)
    return pd.read_csv(path)


def eol_cycle(caps, threshold=EOL_AH):
    """First cycle (1-based) whose capacity is at or below the threshold, or None (censored)."""
    below = np.where(np.asarray(caps) <= threshold)[0]
    return int(below[0]) + 1 if len(below) else None


CHARGE_FEATURES = ["chg_cc_time", "chg_cv_time", "chg_v_start", "chg_temp_rise", "chg_cc_ah"]
# dis_t_temp_max is extracted but deliberately NOT used: the cell is hottest at the end of the
# discharge, so this is the full discharge time in disguise (r = 0.997 with capacity) - leakage.
DISCHARGE_FEATURES = ["dis_v_drop_60s", "dis_v_300s", "dis_t_3p9_3p7", "dis_temp_rise_300s"]
LEAKY_FEATURES = ["dis_t_temp_max"]
IMPEDANCE_FEATURES = ["imp_re", "imp_rct"]
