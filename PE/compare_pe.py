#!/usr/bin/env python3
"""
Compare batched PE posteriors, Jensen-Shannon divergences, log Bayes factors,
and timing benchmarks across nrsur7dq4, nrsur7dq4v2, and finetuned_sxs.

Usage:
  .venv/bin/python PE/compare_pe.py --outdir PE/out --mode injection
"""

import argparse
import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

PE_DIR = os.path.dirname(os.path.abspath(__file__))
if PE_DIR not in sys.path:
    sys.path.insert(0, PE_DIR)

import bilby  # noqa: E402
import corner  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.distance import jensenshannon  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from waveforms import convert_precessing_bbh_parameters  # noqa: E402

MODELS = ["nrsur7dq4", "nrsur7dq4v2", "finetuned_sxs"]
# Colorblind-safe Okabe-Ito scientific palette
COLORS = {
    "nrsur7dq4": "#0072B2",
    "nrsur7dq4v2": "#D55E00",
    "finetuned_sxs": "#009E73",
}
DISPLAY_NAMES = {
    "nrsur7dq4": "NRSur7dq4",
    "nrsur7dq4v2": "NRSur7dq4v2",
    "finetuned_sxs": "Finetuned SXS",
}

# Published GWTC-1 / GWTC-2.1 / GWTC-3 detector-frame medians and 90% CIs: (med, err_minus, err_plus)
GWOSC_REFERENCE = {
    "GW150914": {
        "chirp_mass":          (31.0,  1.5,    1.5),
        "q_sur":               (1.16,  0.14,   0.24),
        "mass_ratio":          (0.86,  0.15,   0.12),
        "luminosity_distance": (440.0, 170.0,  150.0),
        "chi_eff":             (-0.01, 0.13,   0.12),
        "chi_p":               (0.31,  0.24,   0.44),
    },
    "GW200129_065458": {
        "chirp_mass":          (32.1,  1.5,    1.8),
        "q_sur":               (1.27,  0.24,   0.58),
        "mass_ratio":          (0.79,  0.25,   0.18),
        "luminosity_distance": (890.0, 370.0,  260.0),
        "chi_eff":             (0.11,  0.16,   0.11),
        "chi_p":               (0.65,  0.35,   0.28),
    },
    "GW191109_010717": {
        "chirp_mass":          (59.4,  8.5,    10.5),
        "q_sur":               (1.37,  0.31,   0.67),
        "mass_ratio":          (0.73,  0.24,   0.21),
        "luminosity_distance": (1290.0, 650.0, 1130.0),
        "chi_eff":             (-0.29, 0.31,   0.42),
        "chi_p":               (0.63,  0.37,   0.30),
    },
    "GW190519_153544": {
        "chirp_mass":          (64.5,  9.5,    9.5),
        "q_sur":               (1.60,  0.45,   0.78),
        "mass_ratio":          (0.62,  0.20,   0.25),
        "luminosity_distance": (2530.0, 920.0, 1830.0),
        "chi_eff":             (0.33,  0.24,   0.20),
        "chi_p":               (0.45,  0.31,   0.38),
    },
    "GW190517_055101": {
        "chirp_mass":          (35.6,  4.0,    4.5),
        "q_sur":               (1.54,  0.43,   0.79),
        "mass_ratio":          (0.65,  0.22,   0.25),
        "luminosity_distance": (1860.0, 840.0, 1620.0),
        "chi_eff":             (0.52,  0.19,   0.19),
        "chi_p":               (0.49,  0.29,   0.32),
    },
    "GW190929_012149": {
        "chirp_mass":          (53.5,  9.5,    14.0),
        "q_sur":               (2.47,  0.95,   1.53),
        "mass_ratio":          (0.40,  0.15,   0.26),
        "luminosity_distance": (3100.0, 1300.0, 2500.0),
        "chi_eff":             (-0.03, 0.28,   0.23),
        "chi_p":               (0.41,  0.31,   0.42),
    },
}


def ensure_derived_columns(df):
    """Ensure q_sur, chi_1x..chi_2z, chi_eff, and chi_p exist on a posterior DataFrame."""
    df = df.copy()
    p, _ = convert_precessing_bbh_parameters({k: df[k].to_numpy() for k in df.columns})
    for k in ("chi_1x", "chi_1y", "chi_1z", "chi_2x", "chi_2y", "chi_2z"):
        if k not in df.columns and k in p:
            df[k] = p[k]
    if "mass_ratio" in df.columns:
        q_sur = 1.0 / df["mass_ratio"].to_numpy(dtype=np.float64)
        df["q_sur"] = q_sur
        m1 = q_sur / (1.0 + q_sur)
        m2 = 1.0 / (1.0 + q_sur)
        if {"chi_1z", "chi_2z"}.issubset(df.columns):
            df["chi_eff"] = m1 * df["chi_1z"].to_numpy() + m2 * df["chi_2z"].to_numpy()
        if {"chi_1x", "chi_1y", "chi_2x", "chi_2y"}.issubset(df.columns):
            b1 = 2.0 + 1.5 / q_sur
            b2 = 2.0 + 1.5 * q_sur
            c1p = np.hypot(df["chi_1x"].to_numpy(), df["chi_1y"].to_numpy())
            c2p = np.hypot(df["chi_2x"].to_numpy(), df["chi_2y"].to_numpy())
            df["chi_p"] = np.maximum(c1p, (b2 / b1) * (m2 / m1) ** 2 * c2p)
    return df


def js_divergence_nats(samples_a, samples_b, n_grid=512):
    """Compute Jensen-Shannon divergence in nats between two 1D sample arrays."""
    a = np.asarray(samples_a, dtype=np.float64)
    b = np.asarray(samples_b, dtype=np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    lo = min(np.min(a), np.min(b))
    hi = max(np.max(a), np.max(b))
    grid = np.linspace(lo, hi, n_grid)
    pa = np.clip(gaussian_kde(a)(grid), 1e-30, None)
    pb = np.clip(gaussian_kde(b)(grid), 1e-30, None)
    pa /= pa.sum()
    pb /= pb.sum()
    return float(jensenshannon(pa, pb, base=np.e) ** 2)


def _best_batch_stats(bench):
    """Extract peak batched throughput (largest batch size) from microbenchmark dict."""
    mb = bench.get("microbenchmark", {})
    if not mb:
        return 0.0, 0.0
    max_bs = str(max(int(k) for k in mb.keys()))
    entry = mb[max_bs]
    return float(entry["waveform_pts_per_s"]), float(entry["likelihood_pts_per_s"])


def _draw_reference_panel(fig, meta_rows, ref_header, ref_rows):
    """Draw a publication-style LaTeX metadata + reference parameter card in the upper-right empty space."""
    if not meta_rows and not ref_rows:
        return

    # Strictly inside columns 3-4 with clean margin from the (2,2) diagonal histogram
    ax = fig.add_axes([0.625, 0.485, 0.355, 0.305])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    from matplotlib.patches import FancyBboxPatch
    card = FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor="#FAFAFB",
        edgecolor="#C8CDD5",
        linewidth=0.9,
        clip_on=False,
        zorder=0,
    )
    ax.add_patch(card)

    y = 0.93
    dy_meta = 0.078
    for key, val in meta_rows:
        ax.text(0.055, y, key, fontsize=8.7, fontweight="bold", color="#333942", va="top", ha="left")
        ax.text(0.36, y, val, fontsize=8.7, color="#1A1D21", va="top", ha="left")
        y -= dy_meta

    if ref_rows:
        y -= 0.014
        ax.plot([0.05, 0.95], [y, y], color="#C8CDD5", lw=0.8)
        y -= 0.032
        ax.text(0.055, y, ref_header, fontsize=8.8, fontweight="bold", color="#1A1D21", va="top", ha="left")
        y -= 0.082
        dy_row = min(0.084, (y - 0.04) / max(len(ref_rows), 1))
        for sym, val_str in ref_rows:
            ax.text(0.06, y, sym, fontsize=9.0, color="#22262B", va="top", ha="left")
            ax.text(0.945, y, val_str, fontsize=8.8, color="#111315", va="top", ha="right")
            y -= dy_row


def plot_overlaid_corner(
    posteriors,
    params,
    labels,
    truths,
    out_path,
    title,
    meta_rows=None,
    ref_header=None,
    ref_rows=None,
    gwosc_ref=None,
    truth_label="Injected NR truth",
):
    datasets = []
    present = []
    for m in MODELS:
        if m not in posteriors:
            continue
        df = posteriors[m]
        if not all(p in df.columns for p in params):
            continue
        datasets.append(df[params].to_numpy(dtype=np.float64))
        present.append(m)

    if not datasets:
        return

    # Publication-grade rcParams scoped locally
    rc_style = {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.85,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.labelsize": 11.5,
    }

    # Shared axis ranges across all models (plus exact truths or GWOSC medians)
    ranges = []
    for col_i, pname in enumerate(params):
        vals = np.concatenate([d[:, col_i] for d in datasets])
        lo, hi = np.percentile(vals, [0.5, 99.5])
        if truths is not None and truths[col_i] is not None:
            lo = min(lo, float(truths[col_i]))
            hi = max(hi, float(truths[col_i]))
        if gwosc_ref is not None and pname in gwosc_ref:
            med = float(gwosc_ref[pname][0])
            lo = min(lo, med)
            hi = max(hi, med)
        pad = 0.09 * max(hi - lo, 1e-6)
        ranges.append((lo - pad, hi + pad))

    with plt.rc_context(rc_style):
        fig = None
        model_handles = []
        for m, data in zip(present, datasets):
            fig = corner.corner(
                data,
                fig=fig,
                labels=labels,
                label_kwargs={"fontsize": 11.5},
                range=ranges,
                truths=truths,
                truth_color="#1A1A1A",
                color=COLORS[m],
                smooth=1.0,
                bins=32,
                levels=(0.68, 0.95),
                plot_datapoints=False,
                plot_density=False,
                fill_contours=False,
                hist_kwargs={"density": True, "linewidth": 1.65, "alpha": 0.92},
                contour_kwargs={"linewidths": 1.55, "alpha": 0.92},
                max_n_ticks=4,
            )
            model_handles.append(
                plt.Line2D([0], [0], color=COLORS[m], lw=2.3, label=DISPLAY_NAMES[m])
            )

        if fig is None:
            return

        ndim = len(params)
        axes = np.array(fig.axes).reshape((ndim, ndim))

        # Clean up spines and ticks across all panels
        for i in range(ndim):
            for j in range(ndim):
                ax = axes[i, j]
                if j > i:
                    continue
                ax.tick_params(which="both", top=(i > j), right=(i > j), length=3.5, width=0.75)
                if i == j:
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)

        # Refine exact truth crosshairs & add clean center dot on 2D panels
        if truths is not None:
            for i in range(ndim):
                for j in range(i):
                    if truths[j] is not None and truths[i] is not None:
                        axes[i, j].plot(
                            truths[j], truths[i],
                            marker="o", markersize=4.8,
                            markerfacecolor="#1A1A1A", markeredgecolor="white",
                            markeredgewidth=0.7, linestyle="none", zorder=8,
                        )

        # Overlay GWOSC published medians + 90% CIs on real-event corner plots
        ref_handles = []
        if gwosc_ref is not None:
            for i, p_i in enumerate(params):
                if p_i not in gwosc_ref:
                    continue
                med_i, lo_i, hi_i = gwosc_ref[p_i]
                ax_diag = axes[i, i]
                ax_diag.axvspan(med_i - lo_i, med_i + hi_i, color="#2B303A", alpha=0.11, zorder=0)
                ax_diag.axvline(med_i, color="#1A1D21", lw=1.45, ls="--", zorder=6)
                for j in range(i):
                    p_j = params[j]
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
                        markeredgewidth=0.75,
                        markersize=5.4,
                        ecolor="#1A1D21",
                        elinewidth=1.1,
                        capsize=2.2,
                        alpha=0.82,
                        zorder=7,
                    )
            ref_handles.append(
                plt.Line2D(
                    [0], [0], color="#1A1D21", lw=1.4, ls="--", marker="D",
                    markersize=5.2, markeredgecolor="white", label="GWOSC median & 90% CI",
                )
            )
        elif truths is not None:
            ref_handles.append(
                plt.Line2D(
                    [0], [0], color="#1A1A1A", lw=1.4, ls="-", marker="o",
                    markersize=4.8, markeredgecolor="white", label=truth_label,
                )
            )

        contour_handle = plt.Line2D(
            [0], [0], color="#555A64", lw=1.1, ls="-", alpha=0.75,
            label="Contours: 68% & 95% CR",
        )
        all_handles = model_handles + ref_handles + [contour_handle]

        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)

        # Crisp scientific legend anchored neatly above the reference card in upper-right empty space
        leg = fig.legend(
            handles=all_handles,
            loc="upper left",
            bbox_to_anchor=(0.625, 0.955),
            frameon=True,
            fancybox=True,
            framealpha=0.98,
            facecolor="#FAFAFB",
            edgecolor="#C8CDD5",
            fontsize=9.2,
            handlelength=2.0,
            borderpad=0.6,
            labelspacing=0.42,
        )
        leg.get_frame().set_linewidth(0.9)

        _draw_reference_panel(fig, meta_rows or [], ref_header or "", ref_rows or [])

        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
        pdf_path = os.path.splitext(out_path)[0] + ".pdf"
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved corner plot: {out_path} (and {pdf_path})")


def plot_timing_bar(benchmarks, out_path):
    present = [m for m in MODELS if m in benchmarks]
    if not present:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(len(present))
    names = [DISPLAY_NAMES[m] for m in present]
    colors = [COLORS[m] for m in present]

    wf_pts = [_best_batch_stats(benchmarks[m])[0] for m in present]
    ll_pts = [_best_batch_stats(benchmarks[m])[1] for m in present]
    axes[0].bar(x - 0.18, wf_pts, width=0.34, color=colors, alpha=0.9, label="Batched waveform")
    axes[0].bar(x + 0.18, ll_pts, width=0.34, color=colors, alpha=0.45, hatch="//", label="Full BatchedLikelihood")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("Throughput [points / s]")
    axes[0].set_title("Batched Evaluation Throughput")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.35)

    pe_s = [benchmarks[m].get("pe_wall_time_s", 0.0) for m in present]
    axes[1].bar(x, pe_s, width=0.5, color=colors, alpha=0.85)
    for xi, val in zip(x, pe_s):
        axes[1].text(xi, val * 1.02 if val > 0 else 0.05, f"{val:.1f}s", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("Wall-clock time [s]")
    axes[1].set_title("Total PE Runtime")
    axes[1].grid(axis="y", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved timing plot: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare batched PE results and timing benchmarks.")
    parser.add_argument("--outdir", default="PE/out", help="Directory containing Bilby outputs.")
    parser.add_argument("--mode", default="injection", choices=["injection", "real"])
    parser.add_argument(
        "--event",
        default=None,
        help="Real event name (e.g. GW191109_010717). Auto-detected from --outdir if omitted.",
    )
    parser.add_argument(
        "--q-gt-one",
        action="store_true",
        help="Plot q = m_1/m_2 >= 1 instead of LVK/Bilby mass ratio q = m_2/m_1 <= 1.",
    )
    args = parser.parse_args()

    posteriors = {}
    benchmarks = {}
    inj_truths = None

    def _find_label(model_name):
        candidates = []
        base = os.path.basename(os.path.normpath(args.outdir))
        if args.event:
            candidates.append(f"{args.mode}_{args.event}_{model_name}")
        if base and base not in ("out", "."):
            candidates.append(f"{args.mode}_{base}_{model_name}")
        candidates.append(f"{args.mode}_{model_name}")
        for cand in candidates:
            for suffix in ("_result.json", "_benchmark.json", "_microbenchmark.json"):
                if os.path.exists(os.path.join(args.outdir, f"{cand}{suffix}")):
                    return cand
        return candidates[0]

    for m in MODELS:
        label = _find_label(m)
        res_path = os.path.join(args.outdir, f"{label}_result.json")
        bench_path = os.path.join(args.outdir, f"{label}_benchmark.json")
        micro_path = os.path.join(args.outdir, f"{label}_microbenchmark.json")
        if os.path.exists(res_path):
            res = bilby.result.read_in_result(res_path)
            posteriors[m] = ensure_derived_columns(res.posterior)
            if inj_truths is None and res.injection_parameters is not None:
                inj_truths = dict(res.injection_parameters)
        if os.path.exists(bench_path):
            with open(bench_path, "r") as f:
                benchmarks[m] = json.load(f)
        elif os.path.exists(micro_path):
            with open(micro_path, "r") as f:
                benchmarks[m] = json.load(f)

    if not posteriors and not benchmarks:
        raise FileNotFoundError(f"No *_result.json or *benchmark.json files found in {args.outdir}")

    if inj_truths is not None:
        p, _ = convert_precessing_bbh_parameters(inj_truths)
        inj_truths.update(p)
        if "mass_ratio" in inj_truths:
            q_sur = 1.0 / inj_truths["mass_ratio"]
            m1, m2 = q_sur / (1.0 + q_sur), 1.0 / (1.0 + q_sur)
            inj_truths["q_sur"] = q_sur
            inj_truths["chi_eff"] = m1 * inj_truths["chi_1z"] + m2 * inj_truths["chi_2z"]
            b1, b2 = 2.0 + 1.5 / q_sur, 2.0 + 1.5 * q_sur
            c1p = np.hypot(inj_truths["chi_1x"], inj_truths["chi_1y"])
            c2p = np.hypot(inj_truths["chi_2x"], inj_truths["chi_2y"])
            inj_truths["chi_p"] = max(c1p, (b2 / b1) * (m2 / m1) ** 2 * c2p)

    print("\n=== BATCHED PE TIMING & EVIDENCE SUMMARY ===")
    header = f"{'Model':<16} {'WF(pts/s)':>10} {'LogL(pts/s)':>12} {'PE Wall(s)':>11} {'logBF':>9} {'N_samp':>8}"
    print(header)
    print("-" * len(header))
    for m in MODELS:
        if m not in benchmarks:
            continue
        b = benchmarks[m]
        wf_pts, ll_pts = _best_batch_stats(b)
        print(
            f"{DISPLAY_NAMES[m]:<16} "
            f"{wf_pts:>10.1f} "
            f"{ll_pts:>12.1f} "
            f"{b.get('pe_wall_time_s', 0.0):>11.1f} "
            f"{b.get('log_bayes_factor', float('nan')):>9.2f} "
            f"{b.get('n_posterior_samples', 0):>8d}"
        )

    key_params = ["chirp_mass", "q_sur", "chi_eff", "chi_p", "luminosity_distance", "theta_jn"]
    js_results = {}
    present_p = [m for m in MODELS if m in posteriors]
    if len(present_p) >= 2:
        print("\n=== PAIRWISE JENSEN-SHANNON DIVERGENCE [nats] ===")
        for i in range(len(present_p)):
            for j in range(i + 1, len(present_p)):
                m1_name, m2_name = present_p[i], present_p[j]
                pair = f"{m1_name}_vs_{m2_name}"
                js_results[pair] = {}
                print(f"\n{DISPLAY_NAMES[m1_name]} vs {DISPLAY_NAMES[m2_name]}:")
                for p in key_params:
                    if p in posteriors[m1_name].columns and p in posteriors[m2_name].columns:
                        val = js_divergence_nats(posteriors[m1_name][p], posteriors[m2_name][p])
                        js_results[pair][p] = val
                        print(f"  {p:<22}: {val:.5f} nats")

    summary_path = os.path.join(args.outdir, f"{args.mode}_comparison_summary.json")
    with open(summary_path, "w") as f:
        json.dump({"benchmarks": benchmarks, "js_divergence_nats": js_results}, f, indent=2)
    print(f"\nSaved summary: {summary_path}")

    if posteriors:
        q_col = "q_sur" if args.q_gt_one else "mass_ratio"
        q_lbl = r"$q = m_1/m_2$" if args.q_gt_one else r"$q = m_2/m_1$"
        corner_params = ["chirp_mass", q_col, "luminosity_distance", "chi_eff", "chi_p"]
        corner_labels = [
            r"$\mathcal{M}_c\,[M_\odot]$",
            q_lbl,
            r"$d_L\,[\mathrm{Mpc}]$",
            r"$\chi_{\mathrm{eff}}$",
            r"$\chi_p$",
        ]
        truths = [inj_truths[p] for p in corner_params] if inj_truths else None

        # Build publication-style metadata & reference parameter card
        meta_rows = []
        ref_header = ""
        ref_rows = []
        ref_bench = next((benchmarks[m] for m in MODELS if m in benchmarks), None)
        event_name = args.event
        sxs_name = None
        inj_modes_str = None
        if ref_bench:
            dmeta = ref_bench.get("data_meta", {})
            if dmeta.get("sxs_name"):
                sxs_name = dmeta["sxs_name"]
                inj_modes_str = dmeta.get("injection_modes", "(2,2)-only")
                meta_rows.append(("Signal", f"{sxs_name} ({inj_modes_str})"))
                meta_rows.append(("Templates", r"$(2,2)$-only"))
            elif dmeta.get("event_name"):
                event_name = event_name or dmeta["event_name"]
                meta_rows.append(("Event", f"{event_name} (real strain)"))
                meta_rows.append(("Templates", r"$(2,2)$-only"))
            if "network_snr" in dmeta:
                ifos_str = "+".join(dmeta.get("optimal_snrs", {}).keys())
                meta_rows.append(("Network SNR", f"{dmeta['network_snr']:.1f} ({ifos_str})"))
            if ref_bench.get("sampler"):
                meta_rows.append(("Sampler", str(ref_bench["sampler"])))

        if event_name is None and args.mode == "real":
            base = os.path.basename(os.path.normpath(args.outdir))
            if base in GWOSC_REFERENCE:
                event_name = base
        gwosc_ref = GWOSC_REFERENCE.get(event_name) if args.mode == "real" else None

        if gwosc_ref is not None:
            ref_header = "GWOSC Catalog Reference (median, 90% CI)"
            mc_m, mc_l, mc_h = gwosc_ref["chirp_mass"]
            q_m, q_l, q_h = gwosc_ref[q_col]
            dl_m, dl_l, dl_h = gwosc_ref["luminosity_distance"]
            xe_m, xe_l, xe_h = gwosc_ref["chi_eff"]
            xp_m, xp_l, xp_h = gwosc_ref["chi_p"]
            ref_rows = [
                (r"$\mathcal{M}_c$",       rf"${mc_m:.1f}^{{+{mc_h:.1f}}}_{{-{mc_l:.1f}}}\,M_\odot$"),
                (q_lbl,                    rf"${q_m:.2f}^{{+{q_h:.2f}}}_{{-{q_l:.2f}}}$"),
                (r"$d_L$",                 rf"${dl_m:.0f}^{{+{dl_h:.0f}}}_{{-{dl_l:.0f}}}\,\mathrm{{Mpc}}$"),
                (r"$\chi_{\mathrm{eff}}$", rf"${xe_m:+.2f}^{{+{xe_h:.2f}}}_{{-{xe_l:.2f}}}$"),
                (r"$\chi_p$",              rf"${xp_m:.2f}^{{+{xp_h:.2f}}}_{{-{xp_l:.2f}}}$"),
            ]
        elif inj_truths:
            ref_header = "Injected SXS NR Ground Truth"
            if "total_mass" in inj_truths:
                ref_rows.append((r"$M_{\mathrm{det}}$", rf"${inj_truths['total_mass']:.1f}\,M_\odot$"))
            ref_rows.append((r"$\mathcal{M}_c$", rf"${inj_truths['chirp_mass']:.2f}\,M_\odot$"))
            ref_rows.append((q_lbl, rf"${inj_truths[q_col]:.3f}$"))
            ref_rows.append((r"$d_L$", rf"${inj_truths['luminosity_distance']:.0f}\,\mathrm{{Mpc}}$"))
            if "theta_jn" in inj_truths:
                ref_rows.append((r"$\theta_{JN}$", rf"${np.degrees(inj_truths['theta_jn']):.1f}^\circ$"))
            ref_rows.append((r"$\chi_{\mathrm{eff}}$", rf"${inj_truths['chi_eff']:+.3f}$"))
            ref_rows.append((r"$\chi_p$", rf"${inj_truths['chi_p']:.3f}$"))

        truth_lbl = f"Injected NR truth ({inj_modes_str})" if inj_modes_str else "Injected NR truth"
        if args.mode == "real" and event_name:
            plot_title = f"{event_name}: Posterior Comparison"
        elif sxs_name:
            plot_title = f"{sxs_name}: Posterior Comparison"
        else:
            plot_title = f"Posterior Comparison ({args.mode})"
        plot_overlaid_corner(
            posteriors,
            corner_params,
            corner_labels,
            truths,
            os.path.join(args.outdir, f"{args.mode}_corner_summary.png"),
            plot_title,
            meta_rows=meta_rows,
            ref_header=ref_header,
            ref_rows=ref_rows,
            gwosc_ref=gwosc_ref,
            truth_label=truth_lbl,
        )

    plot_timing_bar(benchmarks, os.path.join(args.outdir, f"{args.mode}_timing_benchmark.png"))


if __name__ == "__main__":
    main()
