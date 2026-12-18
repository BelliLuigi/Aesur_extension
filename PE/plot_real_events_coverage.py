#!/usr/bin/env python3
"""
Plot the (q, chi_eff, chi_p) parameter-space coverage of the 6 selected real LVK events
overlaid on the SXS NR dataset and the finetuned_sxs PE prior domain.

Usage:
    .venv/bin/python PE/plot_real_events_coverage.py
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

SXS_H5 = "datasets/sxs_dataset_prec.h5"
OUT_PATH = "PE/out/real_events_param_space.png"

# Published GWTC-1 / GWTC-2.1 / GWTC-3 catalog medians and 90% symmetric credible intervals
# Format: (median, err_minus, err_plus)
REAL_EVENTS_SUMMARY = [
    {
        "name": "GW150914",
        "short": "GW150914",
        "q": (1.16, 0.14, 0.24),
        "chi_eff": (-0.01, 0.13, 0.12),
        "chi_p": (0.31, 0.24, 0.44),
        "m_det": 72,
        "snr": 25.0,
        "color": "#1f77b4",
        "marker": "o",
        "offsets": {"qe": (6, -15), "qp": (8, -15), "ep": (-28, -20)},
    },
    {
        "name": "GW200129_065458",
        "short": "GW200129",
        "q": (1.27, 0.24, 0.58),
        "chi_eff": (0.11, 0.16, 0.11),
        "chi_p": (0.65, 0.35, 0.28),
        "m_det": 75,
        "snr": 26.8,
        "color": "#d62728",
        "marker": "D",
        "offsets": {"qe": (-6, 11), "qp": (10, 10), "ep": (-18, 14)},
    },
    {
        "name": "GW191109_010717",
        "short": "GW191109",
        "q": (1.37, 0.31, 0.67),
        "chi_eff": (-0.29, 0.31, 0.42),
        "chi_p": (0.63, 0.37, 0.30),
        "m_det": 140,
        "snr": 17.3,
        "color": "#9467bd",
        "marker": "s",
        "offsets": {"qe": (10, -14), "qp": (18, -4), "ep": (-64, 8)},
    },
    {
        "name": "GW190519_153544",
        "short": "GW190519",
        "q": (1.60, 0.45, 0.78),
        "chi_eff": (0.33, 0.24, 0.20),
        "chi_p": (0.45, 0.31, 0.38),
        "m_det": 153,
        "snr": 15.9,
        "color": "#2ca02c",
        "marker": "^",
        "offsets": {"qe": (10, 6), "qp": (10, -14), "ep": (8, -15)},
    },
    {
        "name": "GW190517_055101",
        "short": "GW190517",
        "q": (1.54, 0.43, 0.79),
        "chi_eff": (0.52, 0.19, 0.19),
        "chi_p": (0.49, 0.29, 0.32),
        "m_det": 84,
        "snr": 10.8,
        "color": "#ff7f0e",
        "marker": "v",
        "offsets": {"qe": (8, 9), "qp": (10, 6), "ep": (-54, 10)},
    },
    {
        "name": "GW190929_012149",
        "short": "GW190929",
        "q": (2.47, 0.95, 1.53),
        "chi_eff": (-0.03, 0.28, 0.23),
        "chi_p": (0.41, 0.31, 0.42),
        "m_det": 142,
        "snr": 9.7,
        "color": "#17becf",
        "marker": "P",
        "offsets": {"qe": (8, 8), "qp": (8, -15), "ep": (-62, 6)},
    },
]

# Untouched SXS holdout test-set injections (exact ground-truth coordinates, no error bars)
SXS_INJECTIONS = [
    {
        "name": "SXS:BBH:3328",
        "short": "SXS:3328",
        "tag": "idx 39, current",
        "q": 2.756,
        "chi_eff": 0.239,
        "chi_p": 0.616,
        "color": "#111111",
        "facecolor": "#ffd700",
        "offsets": {"qe": (-18, 12), "qp": (-24, -18), "ep": (12, -3)},
    },
    {
        "name": "SXS:BBH:3292",
        "short": "SXS:3292",
        "tag": "idx 31, high-q high-spin",
        "q": 3.140,
        "chi_eff": -0.246,
        "chi_p": 0.646,
        "color": "#8b004b",
        "facecolor": "#ff2a85",
        "offsets": {"qe": (-20, -18), "qp": (-14, 12), "ep": (-62, -16)},
    },
    {
        "name": "SXS:BBH:2153",
        "short": "SXS:2153",
        "tag": "idx 10, high-q low-spin",
        "q": 3.000,
        "chi_eff": 0.150,
        "chi_p": 0.000,
        "color": "#004c4c",
        "facecolor": "#00c2a8",
        "offsets": {"qe": (10, -14), "qp": (-18, 12), "ep": (10, 8)},
    },
]


def load_sxs_params(path: str):
    with h5py.File(path, "r") as f:
        p = np.asarray(f["Parameters"][:], dtype=np.float64)
    q = p[:, 0]
    c1x, c1y, c1z = p[:, 1], p[:, 2], p[:, 3]
    c2x, c2y, c2z = p[:, 4], p[:, 5], p[:, 6]
    a1 = np.sqrt(c1x**2 + c1y**2 + c1z**2)
    a2 = np.sqrt(c2x**2 + c2y**2 + c2z**2)
    m1 = q / (1.0 + q)
    m2 = 1.0 / (1.0 + q)
    chi_eff = m1 * c1z + m2 * c2z
    b1 = 2.0 + 1.5 / q
    b2 = 2.0 + 1.5 * q
    c1p = np.hypot(c1x, c1y)
    c2p = np.hypot(c2x, c2y)
    chi_p = np.maximum(c1p, (b2 / b1) * (m2 / m1) ** 2 * c2p)
    in_domain = (q >= 1.0) & (q <= 3.5) & (a1 <= 0.805) & (a2 <= 0.805)
    return q, chi_eff, chi_p, in_domain


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    q_sxs, xe_sxs, xp_sxs, in_dom = load_sxs_params(SXS_H5)

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 11,
        "legend.fontsize": 9.2,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Helper to draw domain box & SXS scatter
    def draw_sxs(ax, x_arr, y_arr):
        ax.scatter(
            x_arr[in_dom], y_arr[in_dom],
            s=14, c="#8fa3b8", alpha=0.38, edgecolors="none", zorder=1,
            label="SXS NR dataset (in PE domain)",
        )
        if np.any(~in_dom):
            ax.scatter(
                x_arr[~in_dom], y_arr[~in_dom],
                s=10, c="#cccccc", alpha=0.25, edgecolors="none", zorder=0,
            )

    # Panel 1: (q, chi_eff)
    ax = axes[0]
    ax.add_patch(patches.Rectangle((1.0, -0.8), 2.5, 1.6, facecolor="#eef4fa", edgecolor="#4a6fa5",
                                   linestyle="--", linewidth=1.3, zorder=0))
    draw_sxs(ax, q_sxs, xe_sxs)
    ax.axhline(0.0, color="#999999", lw=0.8, ls=":", zorder=1)
    ax.set_xlim(0.85, 4.15)
    ax.set_ylim(-0.92, 0.92)
    ax.set_xlabel(r"Mass ratio $q = m_1 / m_2$")
    ax.set_ylabel(r"Effective aligned spin $\chi_{\mathrm{eff}}$")
    ax.set_title(r"$q$ vs $\chi_{\mathrm{eff}}$")
    ax.grid(alpha=0.25)

    # Panel 2: (q, chi_p)
    ax = axes[1]
    ax.add_patch(patches.Rectangle((1.0, 0.0), 2.5, 0.8, facecolor="#eef4fa", edgecolor="#4a6fa5",
                                   linestyle="--", linewidth=1.3, zorder=0))
    draw_sxs(ax, q_sxs, xp_sxs)
    ax.set_xlim(0.85, 4.15)
    ax.set_ylim(-0.04, 1.02)
    ax.set_xlabel(r"Mass ratio $q = m_1 / m_2$")
    ax.set_ylabel(r"Effective precessing spin $\chi_p$")
    ax.set_title(r"$q$ vs $\chi_p$")
    ax.grid(alpha=0.25)

    # Panel 3: (chi_eff, chi_p)
    ax = axes[2]
    # Exact spin-ball envelope for |chi_1| <= 0.8 (upper semicircle of radius 0.8)
    theta = np.linspace(0, np.pi, 300)
    ax.fill(0.8 * np.cos(theta), 0.8 * np.sin(theta), facecolor="#eef4fa", edgecolor="#4a6fa5",
            linestyle="--", linewidth=1.3, zorder=0)
    # Reference circle for |chi| <= 1.0 (physical Kerr limit)
    ax.plot(np.cos(theta), np.sin(theta), color="#bbbbbb", lw=1.0, ls=":", zorder=1, label=r"Kerr limit ($|\chi|=1$)")
    draw_sxs(ax, xe_sxs, xp_sxs)
    ax.axvline(0.0, color="#999999", lw=0.8, ls=":", zorder=1)
    ax.set_xlim(-0.92, 0.92)
    ax.set_ylim(-0.04, 1.02)
    ax.set_xlabel(r"Effective aligned spin $\chi_{\mathrm{eff}}$")
    ax.set_ylabel(r"Effective precessing spin $\chi_p$")
    ax.set_title(r"$\chi_{\mathrm{eff}}$ vs $\chi_p$  ($|\chi_i| \leq 0.8$ domain)")
    ax.grid(alpha=0.25)

    # Plot the 6 real events with 90% CI error bars
    legend_handles = []
    for ev in REAL_EVENTS_SUMMARY:
        q0, q_lo, q_hi = ev["q"]
        xe0, xe_lo, xe_hi = ev["chi_eff"]
        xp0, xp_lo, xp_hi = ev["chi_p"]
        ms = 6.5 + 0.18 * ev["snr"]

        panels = [
            (axes[0], q0, xe0, [[q_lo], [q_hi]], [[xe_lo], [xe_hi]], ev["offsets"]["qe"]),
            (axes[1], q0, xp0, [[q_lo], [q_hi]], [[xp_lo], [xp_hi]], ev["offsets"]["qp"]),
            (axes[2], xe0, xp0, [[xe_lo], [xe_hi]], [[xp_lo], [xp_hi]], ev["offsets"]["ep"]),
        ]
        for idx, (pax, x, y, xerr, yerr, (dx, dy)) in enumerate(panels):
            pax.errorbar(
                x, y, xerr=xerr, yerr=yerr,
                fmt="none", ecolor=ev["color"], elinewidth=1.4, capsize=2.8, alpha=0.62, zorder=3,
            )
            h = pax.plot(
                x, y, marker=ev["marker"], markersize=ms, color=ev["color"],
                markeredgecolor="white", markeredgewidth=0.9, linestyle="none", zorder=4,
            )[0]
            if idx == 0:
                h.set_label(f"{ev['short']}  (SNR {ev['snr']:.1f}, $M_{{\\mathrm{{det}}}}\\approx{ev['m_det']}\\,M_\\odot$)")
                legend_handles.append(h)
            pax.annotate(
                ev["short"], (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=8.3, fontweight="bold", color=ev["color"], zorder=5,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.75),
            )

    # Plot SXS holdout test-set injections as prominent stars
    sxs_inj_handles = []
    for inj in SXS_INJECTIONS:
        panels = [
            (axes[0], inj["q"], inj["chi_eff"], inj["offsets"]["qe"]),
            (axes[1], inj["q"], inj["chi_p"], inj["offsets"]["qp"]),
            (axes[2], inj["chi_eff"], inj["chi_p"], inj["offsets"]["ep"]),
        ]
        for idx, (pax, x, y, (dx, dy)) in enumerate(panels):
            h = pax.plot(
                x, y, marker="*", markersize=14.5,
                markerfacecolor=inj["facecolor"], markeredgecolor=inj["color"],
                markeredgewidth=1.2, linestyle="none", zorder=6,
            )[0]
            if idx == 0:
                h.set_label(
                    f"{inj['name']} [{inj['tag']}] ($q={inj['q']:.2f},\\,\\chi_{{\\mathrm{{eff}}}}={inj['chi_eff']:+.2f},\\,\\chi_p={inj['chi_p']:.2f}$)"
                )
                sxs_inj_handles.append(h)
            pax.annotate(
                inj["short"], (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=8.0, fontweight="bold", color=inj["color"], zorder=7,
                bbox=dict(boxstyle="round,pad=0.18", fc="#fffdf0", ec=inj["color"], lw=0.7, alpha=0.9),
            )

    # Add domain & SXS entries to bottom legend
    domain_patch = patches.Patch(facecolor="#eef4fa", edgecolor="#4a6fa5", linestyle="--",
                                 label=r"finetuned_sxs PE domain ($q\in[1,3.5],\,|\chi_i|\leq 0.8$)")
    sxs_handle = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#8fa3b8",
                            markersize=6, alpha=0.7, label=f"SXS NR waveforms (N={int(in_dom.sum())} in domain)")
    all_handles = legend_handles + sxs_inj_handles + [domain_patch, sxs_handle]

    fig.suptitle(
        "Parameter-Space Coverage: 6 Real LVK Events + 3 SXS Holdout Injections",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.legend(
        handles=all_handles, loc="lower center", ncol=3, frameon=True,
        framealpha=0.95, bbox_to_anchor=(0.5, -0.05),
    )
    fig.tight_layout(rect=[0.0, 0.14, 1.0, 0.94])
    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
