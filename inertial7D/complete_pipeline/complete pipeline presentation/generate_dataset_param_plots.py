#!/usr/bin/env python3
"""Generate compact, dense 2x4 parameter COUNT histograms (no density, no clutter)
for NRSur7dq4v2 (N=102,400) and SXS precessing NR (N=634), styled for Jacquenetta Beamer."""

import os
import h5py
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

REPO_ROOT = "/home/wiz/Aesur_ext"
OUT_DIR = os.path.join(REPO_ROOT, "inertial7D", "complete_pipeline", "complete pipeline presentation")
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

JQ_DARK = "#121212"
JQ_GRAY = "#757575"
JQ_BLUE = "#4A90E2"
JQ_BLUE_DARK = "#1F4E8C"
JQ_GREEN = "#27AE60"
JQ_GREEN_DARK = "#196F3D"
JQ_ORANGE = "#E67E22"
JQ_ORANGE_DARK = "#A04000"
JQ_PURPLE = "#8E44AD"
JQ_RED = "#C0392B"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
    "axes.edgecolor": JQ_DARK,
    "axes.linewidth": 0.85,
    "axes.labelcolor": JQ_DARK,
    "xtick.color": JQ_DARK,
    "ytick.color": JQ_DARK,
    "text.color": JQ_DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#DCDCDC",
    "grid.linewidth": 0.55,
    "grid.linestyle": "--",
})


def derived_spins(params):
    q = params[:, 0]
    c1 = params[:, 1:4]
    c2 = params[:, 4:7]
    m1 = q / (1.0 + q)
    m2 = 1.0 / (1.0 + q)
    chi_eff = m1 * c1[:, 2] + m2 * c2[:, 2]
    b_factor = (4.0 + 3.0 * q) / (q * (4.0 * q + 3.0))
    chi_p = np.maximum(np.hypot(c1[:, 0], c1[:, 1]), b_factor * np.hypot(c2[:, 0], c2[:, 1]))
    return chi_eff, chi_p


def make_param_grid(params, out_stem, n_bins=24, show_q_cut=False):
    chi_eff, chi_p = derived_spins(params)

    specs = [
        (params[:, 0], r"$q$", (1.0, 4.0), JQ_BLUE, JQ_BLUE_DARK, [1, 2, 3, 4]),
        (params[:, 1], r"$\chi_{1x}$", (-0.8, 0.8), JQ_GREEN, JQ_GREEN_DARK, [-0.8, -0.4, 0.0, 0.4, 0.8]),
        (params[:, 2], r"$\chi_{1y}$", (-0.8, 0.8), JQ_GREEN, JQ_GREEN_DARK, [-0.8, -0.4, 0.0, 0.4, 0.8]),
        (params[:, 3], r"$\chi_{1z}$", (-0.8, 0.8), JQ_GREEN, JQ_GREEN_DARK, [-0.8, -0.4, 0.0, 0.4, 0.8]),
        (params[:, 4], r"$\chi_{2x}$", (-0.8, 0.8), JQ_ORANGE, JQ_ORANGE_DARK, [-0.8, -0.4, 0.0, 0.4, 0.8]),
        (params[:, 5], r"$\chi_{2y}$", (-0.8, 0.8), JQ_ORANGE, JQ_ORANGE_DARK, [-0.8, -0.4, 0.0, 0.4, 0.8]),
        (params[:, 6], r"$\chi_{2z}$", (-0.8, 0.8), JQ_ORANGE, JQ_ORANGE_DARK, [-0.8, -0.4, 0.0, 0.4, 0.8]),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(10.8, 4.7), dpi=220)
    axes_flat = axes.ravel()

    for idx, (vals, label, xlim, fc, ec, xticks) in enumerate(specs):
        ax = axes_flat[idx]
        ax.hist(vals, bins=n_bins, range=xlim, color=fc, alpha=0.72, edgecolor=ec, linewidth=0.6)
        if idx == 0 and show_q_cut:
            ax.axvline(3.5, color=JQ_RED, ls="--", lw=1.2)
            ax.text(3.45, 0.93, r"$q\!=\!3.5$", transform=ax.get_xaxis_transform(),
                    ha="right", va="top", fontsize=8.0, color=JQ_RED, fontweight="bold")
        ax.set_xlim(xlim[0] - 0.03 * (xlim[1] - xlim[0]), xlim[1] + 0.03 * (xlim[1] - xlim[0]))
        ax.set_xticks(xticks)
        ax.set_xlabel(label, fontsize=10.5, labelpad=2)
        if idx % 4 == 0:
            ax.set_ylabel("Count", fontsize=10.0, labelpad=3)
        ax.grid(True, axis="y", alpha=0.6)
        ax.tick_params(axis="both", labelsize=8.6, length=2.8)
        if len(params) >= 10000:
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y/1000:.1f}k" if y >= 1000 else f"{int(y)}"))
        else:
            ax.yaxis.set_major_locator(mticker.MaxNLocator(4, integer=True))

    # 8th panel: derived spins (chi_eff and chi_p) counts
    ax = axes_flat[7]
    ax.hist(chi_eff, bins=n_bins, range=(-0.8, 0.8), color=JQ_BLUE, alpha=0.45, edgecolor=JQ_BLUE_DARK, linewidth=0.7, label=r"$\chi_{\mathrm{eff}}$")
    ax.hist(chi_p, bins=n_bins, range=(-0.8, 0.8), color=JQ_PURPLE, alpha=0.45, edgecolor="#5B2C6F", linewidth=0.7, label=r"$\chi_p$")
    ax.set_xlim(-0.85, 0.85)
    ax.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    ax.set_xlabel(r"$\chi_{\mathrm{eff}},\ \chi_p$", fontsize=10.5, labelpad=2)
    ax.grid(True, axis="y", alpha=0.6)
    ax.tick_params(axis="both", labelsize=8.6, length=2.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.5, handlelength=1.2)
    if len(params) >= 10000:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y/1000:.0f}k" if y >= 1000 else f"{int(y)}"))
    else:
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4, integer=True))

    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.11, top=0.97, wspace=0.24, hspace=0.34)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"{out_stem}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_stem}.pdf/.png (N={len(params):,})")


if __name__ == "__main__":
    with h5py.File(os.path.join(REPO_ROOT, "datasets", "NRSur7dq4v2_dataset.hdf"), "r") as f:
        p_nrsur = f["Parameters"][:].astype(np.float64)
    make_param_grid(p_nrsur, "nrsur_param_counts", n_bins=30, show_q_cut=True)

    with h5py.File(os.path.join(REPO_ROOT, "datasets", "sxs_dataset_prec.h5"), "r") as f:
        p_sxs = f["Parameters"][:].astype(np.float64)
    make_param_grid(p_sxs, "sxs_param_counts", n_bins=20, show_q_cut=True)
