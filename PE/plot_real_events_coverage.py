#!/usr/bin/env python3
"""
Publication-style (q, chi_eff, chi_p) parameter-space coverage plot of the 6 real LVK events
and 3 untouched SXS holdout injections overlaid on the SXS NR dataset and PE prior domain.

Matches the STIX serif / Okabe-Ito scientific style of PE/compare_pe.py.

Usage:
    .venv/bin/python PE/plot_real_events_coverage.py
"""

import argparse
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

SXS_H5 = "datasets/sxs_dataset_prec.h5"
OUT_PNG = "PE/out/real_events_param_space.png"
OUT_PDF = "PE/out/real_events_param_space.pdf"
SLIDE_OUT_PNG = "PE/out/real_events_param_space_slide.png"
SLIDE_OUT_PDF = "PE/out/real_events_param_space_slide.pdf"

# Published GWTC-1 / GWTC-2.1 / GWTC-3 catalog medians and 90% symmetric credible intervals
# Colorblind-safe Okabe-Ito / Tol scientific palette
REAL_EVENTS_SUMMARY = [
    {
        "name": "GW150914",
        "short": "GW150914",
        "q": (1.16, 0.14, 0.24),
        "chi_eff": (-0.01, 0.13, 0.12),
        "chi_p": (0.31, 0.24, 0.44),
        "m_det": 72,
        "snr": 25.0,
        "color": "#0072B2",
        "marker": "o",
        "offsets": {"qe": (7, -14), "qp": (8, -14), "ep": (-28, -18)},
    },
    {
        "name": "GW200129_065458",
        "short": "GW200129",
        "q": (1.27, 0.24, 0.58),
        "chi_eff": (0.11, 0.16, 0.11),
        "chi_p": (0.65, 0.35, 0.28),
        "m_det": 75,
        "snr": 26.8,
        "color": "#D55E00",
        "marker": "D",
        "offsets": {"qe": (-8, 10), "qp": (9, 9), "ep": (-20, 12)},
    },
    {
        "name": "GW191109_010717",
        "short": "GW191109",
        "q": (1.37, 0.31, 0.67),
        "chi_eff": (-0.29, 0.31, 0.42),
        "chi_p": (0.63, 0.37, 0.30),
        "m_det": 140,
        "snr": 17.3,
        "color": "#7A5195",
        "marker": "s",
        "offsets": {"qe": (9, -13), "qp": (16, -3), "ep": (-64, 9)},
    },
    {
        "name": "GW190519_153544",
        "short": "GW190519",
        "q": (1.60, 0.45, 0.78),
        "chi_eff": (0.33, 0.24, 0.20),
        "chi_p": (0.45, 0.31, 0.38),
        "m_det": 153,
        "snr": 15.9,
        "color": "#009E73",
        "marker": "^",
        "offsets": {"qe": (9, 6), "qp": (9, -13), "ep": (8, -14)},
    },
    {
        "name": "GW190517_055101",
        "short": "GW190517",
        "q": (1.54, 0.43, 0.79),
        "chi_eff": (0.52, 0.19, 0.19),
        "chi_p": (0.49, 0.29, 0.32),
        "m_det": 84,
        "snr": 10.8,
        "color": "#CC79A7",
        "marker": "v",
        "offsets": {"qe": (8, 8), "qp": (9, 6), "ep": (-56, 10)},
    },
    {
        "name": "GW190929_012149",
        "short": "GW190929",
        "q": (2.47, 0.95, 1.53),
        "chi_eff": (-0.03, 0.28, 0.23),
        "chi_p": (0.41, 0.31, 0.42),
        "m_det": 142,
        "snr": 9.7,
        "color": "#33A0B8",
        "marker": "P",
        "offsets": {"qe": (8, 8), "qp": (8, -14), "ep": (-62, 6)},
    },
]

# Untouched SXS holdout test-set injections (exact ground-truth coordinates, 5 l=2 modes)
SXS_INJECTIONS = [
    {
        "name": "SXS:BBH:3328",
        "short": "SXS:3328",
        "tag": "idx 39",
        "q": 2.756,
        "chi_eff": 0.239,
        "chi_p": 0.616,
        "color": "#1A1D21",
        "facecolor": "#E6AB02",
        "offsets": {"qe": (-18, 12), "qp": (-22, -16), "ep": (10, -4)},
    },
    {
        "name": "SXS:BBH:3292",
        "short": "SXS:3292",
        "tag": "idx 31",
        "q": 3.140,
        "chi_eff": -0.246,
        "chi_p": 0.646,
        "color": "#6E0D25",
        "facecolor": "#C81D4E",
        "offsets": {"qe": (-20, -17), "qp": (-14, 11), "ep": (-62, -16)},
    },
    {
        "name": "SXS:BBH:2153",
        "short": "SXS:2153",
        "tag": "idx 10",
        "q": 3.000,
        "chi_eff": 0.150,
        "chi_p": 0.000,
        "color": "#0B3D3B",
        "facecolor": "#1B9E77",
        "offsets": {"qe": (10, -14), "qp": (-18, 11), "ep": (10, 7)},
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
    parser = argparse.ArgumentParser(description="Plot (q, chi_eff, chi_p) parameter-space coverage.")
    parser.add_argument(
        "--slide",
        action="store_true",
        help="Generate 2x2 slide version (no suptitle, 3 plots + 1 legend panel) sized for 16:9 Beamer.",
    )
    args = parser.parse_args()

    out_png = SLIDE_OUT_PNG if args.slide else OUT_PNG
    out_pdf = SLIDE_OUT_PDF if args.slide else OUT_PDF
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    q_sxs, xe_sxs, xp_sxs, in_dom = load_sxs_params(SXS_H5)

    if args.slide:
        rc_style = {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "axes.labelsize": 12.0,
            "axes.titlesize": 12.2,
        }
    else:
        rc_style = {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.85,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "axes.labelsize": 11.5,
            "axes.titlesize": 11.8,
        }

    with plt.rc_context(rc_style):
        if args.slide:
            fig, grid = plt.subplots(2, 2, figsize=(10.9, 4.72), dpi=250)
            axes = [grid[0, 0], grid[0, 1], grid[1, 0]]
            leg_ax = grid[1, 1]
            leg_ax.axis("off")
        else:
            fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.1), dpi=250)
        fig.patch.set_facecolor("white")

        def style_ax(ax):
            ax.tick_params(which="both", top=True, right=True, length=3.8, width=0.75)
            ax.grid(color="#D5DBE3", linestyle="-", linewidth=0.55, alpha=0.65, zorder=0)

        def draw_sxs(ax, x_arr, y_arr):
            ax.scatter(
                x_arr[in_dom], y_arr[in_dom],
                s=13, c="#7F95AC", alpha=0.35, edgecolors="none", zorder=1,
            )
            if np.any(~in_dom):
                ax.scatter(
                    x_arr[~in_dom], y_arr[~in_dom],
                    s=9, c="#C4CBD3", alpha=0.24, edgecolors="none", zorder=0,
                )

        # Panel 1: (q, chi_eff)
        ax = axes[0]
        style_ax(ax)
        ax.add_patch(
            patches.Rectangle(
                (1.0, -0.8), 2.5, 1.6,
                facecolor="#EEF3F8", edgecolor="#3B5B8C", linestyle="--", linewidth=1.2, zorder=0,
            )
        )
        draw_sxs(ax, q_sxs, xe_sxs)
        ax.axhline(0.0, color="#8C939D", lw=0.75, ls=":", zorder=1)
        ax.set_xlim(0.85, 4.15)
        ax.set_ylim(-0.92, 0.92)
        ax.set_xlabel(r"Mass ratio $q = m_1 / m_2$", labelpad=3)
        ax.set_ylabel(r"Effective aligned spin $\chi_{\mathrm{eff}}$", labelpad=3)
        ax.set_title(r"$q$ vs $\chi_{\mathrm{eff}}$", pad=4)

        # Panel 2: (q, chi_p)
        ax = axes[1]
        style_ax(ax)
        ax.add_patch(
            patches.Rectangle(
                (1.0, 0.0), 2.5, 0.8,
                facecolor="#EEF3F8", edgecolor="#3B5B8C", linestyle="--", linewidth=1.2, zorder=0,
            )
        )
        draw_sxs(ax, q_sxs, xp_sxs)
        ax.set_xlim(0.85, 4.15)
        ax.set_ylim(-0.04, 1.02)
        ax.set_xlabel(r"Mass ratio $q = m_1 / m_2$", labelpad=3)
        ax.set_ylabel(r"Effective precessing spin $\chi_p$", labelpad=3)
        ax.set_title(r"$q$ vs $\chi_p$", pad=4)

        # Panel 3: (chi_eff, chi_p)
        ax = axes[2]
        style_ax(ax)
        theta = np.linspace(0.0, np.pi, 320)
        ax.fill(
            0.8 * np.cos(theta), 0.8 * np.sin(theta),
            facecolor="#EEF3F8", edgecolor="#3B5B8C", linestyle="--", linewidth=1.2, zorder=0,
        )
        draw_sxs(ax, xe_sxs, xp_sxs)
        ax.axvline(0.0, color="#8C939D", lw=0.75, ls=":", zorder=1)
        ax.set_xlim(-0.92, 0.92)
        ax.set_ylim(-0.04, 1.02)
        ax.set_xlabel(r"Effective aligned spin $\chi_{\mathrm{eff}}$", labelpad=3)
        ax.set_ylabel(r"Effective precessing spin $\chi_p$", labelpad=3)
        ax.set_title(r"$\chi_{\mathrm{eff}}$ vs $\chi_p$  ($|\vec{\chi}_i| \leq 0.8$ domain)", pad=4)

        # Plot 6 real LVK events with GWTC 90% CI error bars
        legend_handles = []
        for ev in REAL_EVENTS_SUMMARY:
            q0, q_lo, q_hi = ev["q"]
            xe0, xe_lo, xe_hi = ev["chi_eff"]
            xp0, xp_lo, xp_hi = ev["chi_p"]
            ms = 6.2 + 0.16 * ev["snr"]

            panels = [
                (axes[0], q0, xe0, [[q_lo], [q_hi]], [[xe_lo], [xe_hi]]),
                (axes[1], q0, xp0, [[q_lo], [q_hi]], [[xp_lo], [xp_hi]]),
                (axes[2], xe0, xp0, [[xe_lo], [xe_hi]], [[xp_lo], [xp_hi]]),
            ]
            for idx, (pax, x, y, xerr, yerr) in enumerate(panels):
                pax.errorbar(
                    x, y, xerr=xerr, yerr=yerr,
                    fmt="none", ecolor=ev["color"], elinewidth=1.25, capsize=2.5, alpha=0.65, zorder=3,
                )
                h = pax.plot(
                    x, y, marker=ev["marker"], markersize=ms, color=ev["color"],
                    markeredgecolor="white", markeredgewidth=0.85, linestyle="none", zorder=4,
                )[0]
                if idx == 0:
                    h.set_label(ev["name"])
                    legend_handles.append(h)

        # Plot 3 untouched SXS holdout injections as prominent stars
        sxs_inj_handles = []
        for inj in SXS_INJECTIONS:
            panels = [
                (axes[0], inj["q"], inj["chi_eff"]),
                (axes[1], inj["q"], inj["chi_p"]),
                (axes[2], inj["chi_eff"], inj["chi_p"]),
            ]
            for idx, (pax, x, y) in enumerate(panels):
                h = pax.plot(
                    x, y, marker="*", markersize=13.5,
                    markerfacecolor=inj["facecolor"], markeredgecolor=inj["color"],
                    markeredgewidth=1.05, linestyle="none", zorder=6,
                )[0]
                if idx == 0:
                    h.set_label(inj["name"])
                    sxs_inj_handles.append(h)

        domain_patch = patches.Patch(
            facecolor="#EEF3F8", edgecolor="#3B5B8C", linestyle="--", linewidth=1.1,
            label="PE prior domain",
        )
        sxs_handle = plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="#7F95AC",
            markersize=6.2 if args.slide else 5.8, alpha=0.75, label="SXS NR catalog",
        )
        all_handles = legend_handles + sxs_inj_handles + [domain_patch, sxs_handle]

        if args.slide:
            leg = leg_ax.legend(
                handles=all_handles,
                loc="center",
                ncol=2,
                frameon=True,
                fancybox=True,
                framealpha=0.98,
                facecolor="#FAFAFB",
                edgecolor="#C8CDD5",
                fontsize=10.8,
                borderpad=0.8,
                columnspacing=1.5,
                labelspacing=0.6,
                handletextpad=0.65,
                markerscale=1.0,
            )
            leg.get_frame().set_linewidth(0.95)
            fig.subplots_adjust(left=0.075, right=0.99, bottom=0.105, top=0.945, wspace=0.22, hspace=0.41)
            fig.savefig(out_png, dpi=250, bbox_inches="tight", pad_inches=0.04, facecolor="white")
            fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        else:
            fig.suptitle(
                "Parameter-Space Coverage: Real LVK Events and Untouched SXS Holdout Injections",
                fontsize=13.2, fontweight="bold", y=0.985,
            )
            leg = fig.legend(
                handles=all_handles,
                loc="lower center",
                ncol=4,
                frameon=True,
                fancybox=True,
                framealpha=0.98,
                facecolor="#FAFAFB",
                edgecolor="#C8CDD5",
                fontsize=9.2,
                bbox_to_anchor=(0.5, -0.045),
                borderpad=0.65,
                columnspacing=1.6,
                labelspacing=0.45,
            )
            leg.get_frame().set_linewidth(0.9)

            fig.tight_layout(rect=[0.0, 0.125, 1.0, 0.94])
            fig.savefig(out_png, dpi=250, bbox_inches="tight", facecolor="white")
            fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved: {out_png} (and {out_pdf})")


if __name__ == "__main__":
    main()
