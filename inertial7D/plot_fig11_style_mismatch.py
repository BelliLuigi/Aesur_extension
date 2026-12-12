"""Reproduce the visual style of Fig. 11 from Ravishankar et al. (arXiv:2609.07873v1)
using our SXS_prec holdout test-set (N=95) white-noise mismatches (TasosOverlapTorch):
  - NRSur7dq4v2
  - IRMAE Mappers (pre-FT)
  - 2irmae_sxs_finetune

Features matching Fig. 11:
  - Unfilled step-outline histograms on log x-axis [1e-6, 1e-1]
  - Inward major & minor ticks on x-axis (top & bottom), no y-axis ticks
  - Open square (□) markers at the top for median
  - Open left-pointing triangle (◁) markers at the top for 95th percentile
  - Clean serif typography and frameless top-left legend

Outputs:
  - runs/fig11_style_sxs_prec_test_mismatch.png
  - runs/fig11_style_sxs_prec_test_mismatch.pdf
"""

import os
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)


def main():
    npz_path = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_mismatches.npz")
    d = np.load(npz_path, allow_pickle=True)

    series = [
        ("2irmae_sxs_finetune",    d["ft_joint_mm"],    "#e6ab02"),  # gold/yellow (like NRSur7dq4v2_Fast)
        ("NRSur7dq4v2",            d["nrsur_joint_mm"], "#1b9e77"),  # green (like NRSur7dq4v2)
        ("IRMAE Mappers (pre-FT)", d["base_joint_mm"],  "#d95f02"),  # orange (like NRSur7dq4)
    ]

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.9,
    })

    fig, ax = plt.subplots(figsize=(6.4, 3.6))

    bins = np.logspace(-6, -1, 21)  # 20 smooth log bins across [1e-6, 1e-1]
    max_h = 0.0
    stats_out = []

    for label, vals, color in series:
        clipped = np.clip(vals, 1e-6, 1e-1)
        counts, _, _ = ax.hist(
            clipped, bins=bins, density=False, histtype="step",
            color=color, linewidth=1.55, label=label,
        )
        max_h = max(max_h, float(counts.max()))
        med = float(np.median(vals))
        p95 = float(np.percentile(vals, 95))
        stats_out.append((label, color, med, p95))

    y_top = max_h * 1.24
    y_mark = max_h * 1.13

    for label, color, med, p95 in stats_out:
        ax.scatter(
            [med], [y_mark], marker="s", s=46,
            facecolors="none", edgecolors=color, linewidths=1.4, zorder=5,
        )
        ax.scatter(
            [p95], [y_mark], marker="<", s=48,
            facecolors="none", edgecolors=color, linewidths=1.4, zorder=5,
        )
        print(f"{label:<24s} | median = {med:.3e} | p95 = {p95:.3e}")

    ax.set_xscale("log")
    ax.set_xlim(1e-6, 1e-1)
    ax.set_ylim(0, y_top)
    ax.set_yticks([])

    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=60))
    ax.tick_params(axis="x", which="major", direction="in", length=5.0, width=0.9, top=False, bottom=True, labelsize=10.5)
    ax.tick_params(axis="x", which="minor", direction="in", length=2.6, width=0.7, top=False, bottom=True)

    ax.set_xlabel("White Noise Mismatch", fontsize=12.5, labelpad=4)
    ax.legend(loc="upper left", frameon=False, fontsize=9.2, handlelength=1.8, borderaxespad=0.6)

    plt.tight_layout()
    out_png = os.path.join(REPO_ROOT, "runs/fig11_style_sxs_prec_test_mismatch.png")
    out_pdf = os.path.join(REPO_ROOT, "runs/fig11_style_sxs_prec_test_mismatch.pdf")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved:\n  {out_png}\n  {out_pdf}")


if __name__ == "__main__":
    main()
