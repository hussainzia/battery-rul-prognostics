"""Figures for the paper-style README."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CELL_COLORS = {"B0005": SERIES[0], "B0006": SERIES[1], "B0007": SERIES[2], "B0018": SERIES[3]}
METHOD_COLORS = {"Linear extrapolation": SERIES[0], "Particle filter (vague prior)": SERIES[1],
                 "Particle filter (fleet prior)": SERIES[2], "LSTM ensemble": SERIES[3]}


def _style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(ax, t):
    ax.set_title(t, loc="left", fontsize=10, color=TEXT)


def plot_capacity(df, eol_ah, path):
    fig, ax = plt.subplots(figsize=(11, 4))
    for cell, g in df.groupby("cell"):
        ax.plot(g["cycle"], g["capacity"], color=CELL_COLORS[cell], linewidth=1.8)
        ax.annotate(cell, (g["cycle"].iloc[-1], g["capacity"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.axhline(eol_ah, color=TEXT, linestyle="--", linewidth=1.2)
    ax.text(2, eol_ah - 0.035, f"end of life: {eol_ah} Ah (70% of rated)", fontsize=8.5,
            color=TEXT_2)
    ax.set_xlabel("discharge cycle", color=TEXT_2, fontsize=9)
    ax.set_ylabel("capacity (Ah)", color=TEXT_2, fontsize=9)
    ax.set_xlim(0, df["cycle"].max() * 1.1)
    _title(ax, "NASA Li-ion cells: capacity fade with regeneration spikes after rest periods")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_soh_heatmap(summary, path, title):
    """RMSE (mAh) for every feature set x model; lower is better. Sequential single hue."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#e8f1fc", "#7fb2ee", "#257de0", "#0b3a75"])
    fig, ax = plt.subplots(figsize=(11, 0.9 + 0.5 * len(summary)))
    vals = summary.values
    im = ax.imshow(vals, cmap=cmap, aspect="auto", vmin=np.nanmin(vals),
                   vmax=np.nanpercentile(vals, 90))
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            dark = v > np.nanpercentile(vals, 55)
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if dark else TEXT,
                    fontweight="bold" if v == np.nanmin(vals) else "normal")
    ax.set_xticks(range(vals.shape[1]))
    ax.set_xticklabels(summary.columns, fontsize=9, color=TEXT)
    ax.set_yticks(range(vals.shape[0]))
    ax.set_yticklabels(summary.index, fontsize=9, color=TEXT)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("RMSE (mAh)", color=TEXT_2, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=TEXT_2)
    _title(ax, title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_soh_predictions(df, preds_by_model, path):
    cells = list(dict.fromkeys(df["cell"]))
    fig, axes = plt.subplots(1, len(cells), figsize=(12, 3.6), sharey=True)
    for ax, cell in zip(axes, cells):
        g = df[df["cell"] == cell]
        ax.plot(g["cycle"], g["capacity"], color=TEXT, linewidth=1.6, label="measured")
        for k, (name, p) in enumerate(preds_by_model.items()):
            ax.plot(g["cycle"], p[g.index], color=SERIES[[0, 1, 2][k % 3]], linewidth=1.3,
                    label=name)
        _title(ax, f"{cell} (unseen in training)")
        ax.set_xlabel("cycle", color=TEXT_2, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("capacity (Ah)", color=TEXT_2, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_conformal(intervals, label, path):
    cells = list(dict.fromkeys(intervals["cell"]))
    fig, axes = plt.subplots(1, len(cells), figsize=(12, 3.6), sharey=True)
    for ax, cell in zip(axes, cells):
        g = intervals[intervals["cell"] == cell]
        ax.fill_between(g["cycle"], g["lo"], g["hi"], color=SERIES[0], alpha=0.2, linewidth=0)
        ax.plot(g["cycle"], g["pred"], color=SERIES[0], linewidth=1.4)
        ax.plot(g["cycle"], g["y"], color=TEXT, linewidth=1.2)
        cov = ((g.y >= g.lo) & (g.y <= g.hi)).mean()
        _title(ax, f"{cell}: {cov:.0%} inside")
        ax.set_xlabel("cycle", color=TEXT_2, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("capacity (Ah)", color=TEXT_2, fontsize=9)
    handles = [plt.Line2D([], [], color=TEXT, label="measured"),
               plt.Line2D([], [], color=SERIES[0], label="prediction"),
               plt.Rectangle((0, 0), 1, 1, color=SERIES[0], alpha=0.2, label="90% interval")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(label, x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_rul_example(caps, cell, k, preds, threshold, path):
    """One prognostic snapshot: observed history, true future, predicted EOL distributions."""
    y = caps[cell]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1]})
    x = np.arange(1, len(y) + 1)
    a1.plot(x[:k], y[:k], color=TEXT, linewidth=1.8, label=f"observed (cycles 1-{k})")
    a1.plot(x[k - 1:], y[k - 1:], color=MUTED, linewidth=1.6, label="future (hidden from models)")
    a1.axhline(threshold, color=TEXT, linestyle="--", linewidth=1)
    a1.axvline(k, color=MUTED, linewidth=1)
    a1.text(k + 1, y.max(), "prediction point", fontsize=8.5, color=TEXT_2, va="top")
    a1.set_ylabel("capacity (Ah)", color=TEXT_2, fontsize=9)
    a1.legend(frameon=False, fontsize=9, loc="lower left")
    _title(a1, f"{cell}: forecasting end of life at cycle {k}")
    _style(a1)

    from .data import eol_cycle
    true = eol_cycle(y, threshold)
    names = [n for n in METHOD_COLORS if n in preds]
    for j, n in enumerate(names):
        p = preds[n]
        c = METHOD_COLORS[n]
        if np.isfinite(p.get("lo", np.nan)):
            a2.plot([p["lo"], p["hi"]], [j, j], color=c, linewidth=6, alpha=0.35,
                    solid_capstyle="butt")
        a2.plot(p["median"], j, "o", color=c, markersize=8)
    a2.axvline(true, color=TEXT, linewidth=1.4)
    a2.text(true + 1, len(names) - 0.4, f"true EOL = {true}", fontsize=8.5, color=TEXT)
    a2.set_yticks(range(len(names)))
    a2.set_yticklabels(names, fontsize=9, color=TEXT)
    a2.set_ylim(-0.6, len(names) - 0.2)
    a2.invert_yaxis()
    a2.set_xlabel("cycle", color=TEXT_2, fontsize=9)
    a2.set_xlim(0, max(len(y), true) * 1.5)
    _title(a2, "Predicted end-of-life cycle (dot = median, bar = 90% interval / ensemble range)")
    _style(a2, "x")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_rul_errors(rul, path):
    methods = [m for m in METHOD_COLORS if m in set(rul["method"])]
    points = sorted(rul["k"].unique())
    fig, ax = plt.subplots(figsize=(11, 3.8))
    width = 0.8 / len(methods)
    for j, m in enumerate(methods):
        g = rul[rul["method"] == m].groupby("k")["abs_error"].mean().reindex(points)
        xs = np.arange(len(points)) + (j - (len(methods) - 1) / 2) * width
        ax.bar(xs, g.values, width=width * 0.92, color=METHOD_COLORS[m], label=m)
        for xx, v in zip(xs, g.values):
            ax.text(xx, v + 2, f"{v:.0f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(points)))
    ax.set_xticklabels([f"predict at cycle {k}" for k in points], color=TEXT)
    ax.set_ylabel("mean |RUL error| (cycles)", color=TEXT_2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _title(ax, "RUL error by prediction point (mean over B0005, B0006, B0018; lower is better)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
