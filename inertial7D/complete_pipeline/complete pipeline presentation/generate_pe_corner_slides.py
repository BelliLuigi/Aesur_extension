#!/usr/bin/env python3
"""
Generate 16:9 Beamer slide-ready overlaid 5D PE corner plots for the 9 signals
(6 real LVK events + 3 untouched SXS holdout injections) from runs/PE_runs/out/.

Layout (matches Jacquenetta 16:9 slide area ~13.3 cm x 6.0 cm):
  - No suptitle (the Beamer frame title carries the signal name)
  - Left (~57% width): crisp 5x5 overlaid corner plot (M_c, q=m1/m2, d_L, chi_eff, chi_p)
  - Right (~39% width): compact legend + metadata + Ref/Truth & JSD-vs-NRSur7dq4 + log B card

Usage:
  .venv/bin/python "inertial7D/complete_pipeline/complete pipeline presentation/generate_pe_corner_slides.py"
  .venv/bin/python "inertial7D/complete_pipeline/complete pipeline presentation/generate_pe_corner_slides.py" --signals GW150914 sxs_3328
"""

import argparse
import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
PE_DIR = os.path.join(REPO_ROOT, "PE")
if PE_DIR not in sys.path:
    sys.path.insert(0, PE_DIR)

import bilby  # noqa: E402
import corner  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

from compare_pe import (  # noqa: E402
    COLORS,
    DISPLAY_NAMES,
    GWOSC_REFERENCE,
    MODELS,
    ensure_derived_columns,
)
from waveforms import convert_precessing_bbh_parameters  # noqa: E402

DEFAULT_RUNS_DIR = os.path.join(REPO_ROOT, "runs", "PE_runs", "out")
DEFAULT_FIG_DIR = os.path.join(SCRIPT_DIR, "figs")

# Presentation order: matches PE/plot_real_events_coverage.py
SIGNAL_ORDER = [
    "GW150914",
    "GW200129_065458",
    "GW191109_010717",
    "GW190519_153544",
    "GW190517_055101",
    "GW190929_012149",
    "sxs_3328",
    "sxs_3292",
    "sxs_2153",
]

CORNER_PARAMS = ["chirp_mass", "q_sur", "luminosity_distance", "chi_eff", "chi_p"]
CORNER_LABELS = [
    r"$\mathcal{M}_c\,[M_\odot]$",
    r"$q = m_1/m_2$",
    r"$d_L\,[\mathrm{Mpc}]$",
    r"$\chi_{\mathrm{eff}}$",
    r"$\chi_p$",
]
SHORT_SYMBOLS = {
    "chirp_mass": r"$\mathcal{M}_c$",
    "q_sur": r"$q$",
    "luminosity_distance": r"$d_L$",
    "chi_eff": r"$\chi_{\mathrm{eff}}$",
    "chi_p": r"$\chi_p$",
}


def compute_inj_truths(raw_truths):
    """Add derived Cartesian spins, q_sur, chi_eff, and chi_p to injection truths."""
    if raw_truths is None:
        return None
    t = dict(raw_truths)
    p, _ = convert_precessing_bbh_parameters(t)
    t.update(p)
    if "mass_ratio" in t:
        q_sur = 1.0 / float(t["mass_ratio"])
        m1, m2 = q_sur / (1.0 + q_sur), 1.0 / (1.0 + q_sur)
        t["q_sur"] = q_sur
        if {"chi_1z", "chi_2z"}.issubset(t):
            t["chi_eff"] = m1 * float(t["chi_1z"]) + m2 * float(t["chi_2z"])
        if {"chi_1x", "chi_1y", "chi_2x", "chi_2y"}.issubset(t):
            b1, b2 = 2.0 + 1.5 / q_sur, 2.0 + 1.5 * q_sur
            c1p = float(np.hypot(t["chi_1x"], t["chi_1y"]))
            c2p = float(np.hypot(t["chi_2x"], t["chi_2y"]))
            t["chi_p"] = max(c1p, (b2 / b1) * (m2 / m1) ** 2 * c2p)
    return t


def load_signal(sig_dir, sig_name):
    """Load posteriors, benchmarks, mode, and injection truths for one signal."""
    mode = "injection" if sig_name.startswith("sxs_") else "real"
    posteriors = {}
    benchmarks = {}
    inj_truths = None

    summary_path = os.path.join(sig_dir, f"{mode}_comparison_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            summ = json.load(f)
        benchmarks = dict(summ.get("benchmarks", {}))

    for m in MODELS:
        res_path = os.path.join(sig_dir, f"{mode}_{sig_name}_{m}_result.json")
        if os.path.exists(res_path):
            res = bilby.result.read_in_result(res_path)
            posteriors[m] = ensure_derived_columns(res.posterior)
            if inj_truths is None and res.injection_parameters is not None:
                inj_truths = compute_inj_truths(res.injection_parameters)
        if m not in benchmarks:
            bench_path = os.path.join(sig_dir, f"{mode}_{sig_name}_{m}_benchmark.json")
            if os.path.exists(bench_path):
                with open(bench_path, "r") as f:
                    benchmarks[m] = json.load(f)

    return mode, posteriors, benchmarks, inj_truths


def _fmt_ref_val(pname, gwosc_ref, inj_truths):
    if gwosc_ref is not None and pname in gwosc_ref:
        med, lo, hi = gwosc_ref[pname]
        if pname == "luminosity_distance":
            return rf"${med:.0f}^{{+{hi:.0f}}}_{{-{lo:.0f}}}$"
        if pname == "chirp_mass":
            return rf"${med:.1f}^{{+{hi:.1f}}}_{{-{lo:.1f}}}$"
        if pname == "chi_eff":
            return rf"${med:+.2f}^{{+{hi:.2f}}}_{{-{lo:.2f}}}$"
        return rf"${med:.2f}^{{+{hi:.2f}}}_{{-{lo:.2f}}}$"
    if inj_truths is not None and pname in inj_truths:
        val = float(inj_truths[pname])
        if pname == "luminosity_distance":
            return rf"${val:.0f}\,\mathrm{{Mpc}}$"
        if pname == "chirp_mass":
            return rf"${val:.2f}\,M_\odot$"
        if pname == "chi_eff":
            return rf"${val:+.3f}$"
        return rf"${val:.3f}$"
    return "—"


def draw_sidebar(fig, mode, sig_name, model_handles, ref_handles, benchmarks, gwosc_ref, inj_truths):
    """Draw enlarged legend + metadata + Ref/Truth sidebar on the right of the slide."""
    contour_handle = plt.Line2D(
        [0], [0], color="#555A64", lw=1.3, ls="-", alpha=0.82,
        label="68% & 95% CR",
    )

    # 1. Legend card (top-right, narrower & white background)
    leg_ax = fig.add_axes([0.672, 0.705, 0.318, 0.262])
    leg_ax.axis("off")
    leg_card = FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0,
        boxstyle="round,pad=0.0,rounding_size=0.04",
        facecolor="none",
        edgecolor="#C8CDD5",
        linewidth=0.95,
        transform=leg_ax.transAxes,
        zorder=0,
    )
    leg_ax.add_patch(leg_card)

    leg = leg_ax.legend(
        handles=model_handles + ref_handles + [contour_handle],
        loc="center",
        ncol=1,
        frameon=False,
        fontsize=10.2,
        handlelength=2.0,
        handletextpad=0.6,
        labelspacing=0.45,
    )
    for text in leg.get_texts():
        text.set_color("#1A1D21")

    # 2. Metadata + Ref/Truth card (bottom-right, white background)
    ax = fig.add_axes([0.672, 0.055, 0.318, 0.610])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    card = FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0,
        boxstyle="round,pad=0.0,rounding_size=0.03",
        facecolor="none",
        edgecolor="#C8CDD5",
        linewidth=0.95,
        clip_on=False,
        zorder=0,
    )
    ax.add_patch(card)

    # Metadata lines (Templates line removed)
    ref_bench = next((benchmarks[m] for m in MODELS if m in benchmarks), None)
    meta_lines = []
    if ref_bench:
        dmeta = ref_bench.get("data_meta", {})
        if dmeta.get("sxs_name"):
            inj_modes = dmeta.get("injection_modes", "")
            mode_short = "5 modes" if "5 modes" in inj_modes else (inj_modes or "NR inj.")
            meta_lines.append(("Signal", f"{dmeta['sxs_name']} ({mode_short})"))
        else:
            ev_name = dmeta.get("event_name", sig_name)
            meta_lines.append(("Event", f"{ev_name}"))
        if "network_snr" in dmeta:
            ifos = "+".join(dmeta.get("optimal_snrs", {}).keys())
            snr_str = f"{dmeta['network_snr']:.1f} ({ifos})"
            if inj_truths and "total_mass" in inj_truths:
                snr_str += rf", $M_{{\mathrm{{det}}}}={inj_truths['total_mass']:.0f}\,M_\odot$"
            meta_lines.append(("SNR", snr_str))

    y = 0.935
    dy_meta = 0.095 if len(meta_lines) == 1 else 0.088
    for key, val in meta_lines:
        ax.text(0.055, y, key, fontsize=9.8, fontweight="bold", color="#333942", va="top", ha="left")
        ax.text(0.245, y, val, fontsize=9.6, color="#1A1D21", va="top", ha="left")
        y -= dy_meta

    # Divider
    y -= 0.015
    ax.plot([0.045, 0.955], [y, y], color="#C8CDD5", lw=0.85)
    y -= 0.050

    # Reference / Truth table (larger font)
    if gwosc_ref is not None:
        cat_lbl = gwosc_ref.get("_source", {}).get("catalog", "GWTC")
        ref_header = f"{cat_lbl} (median, 90% CI)"
    else:
        ref_header = "Injected SXS NR Truth"
    ax.text(0.055, y, ref_header, fontsize=10.2, fontweight="bold", color="#1A1D21", va="top", ha="left")
    y -= 0.100

    dy_row = (y - 0.040) / len(CORNER_PARAMS)
    for pname in CORNER_PARAMS:
        sym = SHORT_SYMBOLS[pname]
        unit_hint = ""
        if gwosc_ref is not None and pname == "chirp_mass":
            unit_hint = r" [$M_\odot$]"
        elif gwosc_ref is not None and pname == "luminosity_distance":
            unit_hint = r" [Mpc]"
        ref_str = _fmt_ref_val(pname, gwosc_ref, inj_truths)

        ax.text(0.058, y, f"{sym}{unit_hint}", fontsize=11.6, color="#1A1D21", va="top", ha="left")
        ax.text(0.942, y, ref_str, fontsize=11.6, color="#111315", va="top", ha="right")
        y -= dy_row


def make_slide_corner(sig_name, runs_dir, fig_dir):
    sig_dir = os.path.join(runs_dir, sig_name)
    if not os.path.isdir(sig_dir):
        raise FileNotFoundError(f"Signal directory not found: {sig_dir}")

    mode, posteriors, benchmarks, inj_truths = load_signal(sig_dir, sig_name)
    datasets = []
    present = []
    for m in MODELS:
        if m in posteriors and all(p in posteriors[m].columns for p in CORNER_PARAMS):
            datasets.append(posteriors[m][CORNER_PARAMS].to_numpy(dtype=np.float64))
            present.append(m)

    if not datasets:
        raise RuntimeError(f"No valid posteriors found for {sig_name} in {sig_dir}")

    gwosc_ref = GWOSC_REFERENCE.get(sig_name) if mode == "real" else None
    truths = [float(inj_truths[p]) for p in CORNER_PARAMS] if (mode == "injection" and inj_truths) else None

    # Shared axis ranges across all models (+ truths / GWOSC medians)
    ranges = []
    for col_i, pname in enumerate(CORNER_PARAMS):
        vals = np.concatenate([d[:, col_i] for d in datasets])
        lo, hi = np.percentile(vals, [0.5, 99.5])
        if truths is not None:
            lo = min(lo, truths[col_i])
            hi = max(hi, truths[col_i])
        if gwosc_ref is not None and pname in gwosc_ref:
            med = float(gwosc_ref[pname][0])
            lo = min(lo, med)
            hi = max(hi, med)
        pad = 0.09 * max(hi - lo, 1e-6)
        ranges.append((lo - pad, hi + pad))

    rc_style = {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.labelsize": 10.6,
    }

    with plt.rc_context(rc_style):
        fig = plt.figure(figsize=(10.9, 4.72), dpi=220)
        fig.patch.set_facecolor("none")

        model_handles = []
        for m, data in zip(present, datasets):
            corner.corner(
                data,
                fig=fig,
                labels=CORNER_LABELS,
                label_kwargs={"fontsize": 10.6},
                labelpad=0.06,
                range=ranges,
                truths=truths,
                truth_color="#1A1A1A",
                color=COLORS[m],
                smooth=1.0,
                bins=30,
                levels=(0.68, 0.95),
                plot_datapoints=False,
                plot_density=False,
                fill_contours=False,
                hist_kwargs={"density": True, "linewidth": 1.6, "alpha": 0.94},
                contour_kwargs={"linewidths": 1.5, "alpha": 0.94},
                max_n_ticks=3,
            )
            model_handles.append(
                plt.Line2D([0], [0], color=COLORS[m], lw=2.2, label=DISPLAY_NAMES[m])
            )

        ndim = len(CORNER_PARAMS)
        axes = np.array(fig.axes[: ndim * ndim]).reshape((ndim, ndim))

        # Place corner plot cleanly in the left ~64% of the 16:9 canvas
        fig.subplots_adjust(left=0.072, right=0.650, bottom=0.128, top=0.974, wspace=0.082, hspace=0.075)

        for i in range(ndim):
            for j in range(ndim):
                ax = axes[i, j]
                ax.set_facecolor("none")
                if j > i:
                    continue
                ax.tick_params(which="both", top=(i > j), right=(i > j), length=2.8, width=0.68, pad=2.0)
                if i == j:
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                if i == ndim - 1:
                    ax.tick_params(axis="x", labelrotation=32)
                    for lbl in ax.get_xticklabels():
                        lbl.set_ha("right")
                if j == 0 and i > 0:
                    ax.yaxis.set_label_coords(-0.34, 0.5)
                if i == ndim - 1:
                    ax.xaxis.set_label_coords(0.5, -0.46)

        ref_handles = []
        if truths is not None:
            for i in range(ndim):
                for j in range(i):
                    axes[i, j].plot(
                        truths[j], truths[i],
                        marker="o", markersize=4.0,
                        markerfacecolor="#1A1A1A", markeredgecolor="white",
                        markeredgewidth=0.6, linestyle="none", zorder=8,
                    )
            ref_bench = next((benchmarks[m] for m in MODELS if m in benchmarks), None)
            inj_modes = (ref_bench or {}).get("data_meta", {}).get("injection_modes", "")
            mode_short = "5 modes" if "5 modes" in inj_modes else (inj_modes or "NR inj.")
            ref_handles.append(
                plt.Line2D(
                    [0], [0], color="#1A1A1A", lw=1.3, ls="-", marker="o",
                    markersize=4.2, markeredgecolor="white", label=f"NR truth ({mode_short})",
                )
            )
        elif gwosc_ref is not None:
            for i, p_i in enumerate(CORNER_PARAMS):
                if p_i not in gwosc_ref:
                    continue
                med_i, lo_i, hi_i = gwosc_ref[p_i]
                axes[i, i].axvspan(med_i - lo_i, med_i + hi_i, color="#2B303A", alpha=0.11, zorder=0)
                axes[i, i].axvline(med_i, color="#1A1D21", lw=1.25, ls="--", zorder=6)
                for j in range(i):
                    p_j = CORNER_PARAMS[j]
                    if p_j not in gwosc_ref:
                        continue
                    med_j, lo_j, hi_j = gwosc_ref[p_j]
                    axes[i, j].errorbar(
                        med_j, med_i,
                        xerr=[[lo_j], [hi_j]],
                        yerr=[[lo_i], [hi_i]],
                        fmt="D",
                        color="#1A1D21",
                        markerfacecolor="#1A1D21",
                        markeredgecolor="white",
                        markeredgewidth=0.6,
                        markersize=4.3,
                        ecolor="#1A1D21",
                        elinewidth=0.95,
                        capsize=1.8,
                        alpha=0.82,
                        zorder=7,
                    )
            cat_short = gwosc_ref.get("_source", {}).get("catalog", "GWTC")
            ref_handles.append(
                plt.Line2D(
                    [0], [0], color="#1A1D21", lw=1.25, ls="--", marker="D",
                    markersize=4.3, markeredgecolor="white", label=f"{cat_short} med & 90%",
                )
            )

        draw_sidebar(
            fig, mode, sig_name, model_handles, ref_handles,
            benchmarks, gwosc_ref, inj_truths,
        )

        os.makedirs(fig_dir, exist_ok=True)
        out_pdf = os.path.join(fig_dir, f"pe_corner_{sig_name}.pdf")
        out_png = os.path.join(fig_dir, f"pe_corner_{sig_name}.png")
        fig.savefig(out_pdf, transparent=True)
        fig.savefig(out_png, dpi=220, transparent=True)
        plt.close(fig)
        print(f"Saved: {out_pdf} (and .png)")


def main():
    parser = argparse.ArgumentParser(description="Generate 16:9 Beamer slide corner plots for PE runs.")
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR, help="Root PE output directory.")
    parser.add_argument("--fig-dir", default=DEFAULT_FIG_DIR, help="Output figs directory.")
    parser.add_argument(
        "--signals",
        nargs="+",
        default=SIGNAL_ORDER,
        help="Signal directory names to render (default: all 9 signals).",
    )
    args = parser.parse_args()

    for sig in args.signals:
        make_slide_corner(sig, args.runs_dir, args.fig_dir)


if __name__ == "__main__":
    main()
