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
COLORS = {
    "nrsur7dq4": "#1F77B4",
    "nrsur7dq4v2": "#E67E22",
    "finetuned_sxs": "#27AE60",
}
DISPLAY_NAMES = {
    "nrsur7dq4": "NRSur7dq4",
    "nrsur7dq4v2": "NRSur7dq4v2",
    "finetuned_sxs": "Finetuned SXS",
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


def plot_overlaid_corner(posteriors, params, labels, truths, out_path, title):
    fig = None
    handles = []
    for m in MODELS:
        if m not in posteriors:
            continue
        df = posteriors[m]
        if not all(p in df.columns for p in params):
            continue
        data = df[params].to_numpy(dtype=np.float64)
        fig = corner.corner(
            data,
            fig=fig,
            labels=labels,
            truths=truths,
            truth_color="#111111",
            color=COLORS[m],
            smooth=1.0,
            bins=30,
            levels=(0.5, 0.9),
            plot_datapoints=False,
            plot_density=False,
            fill_contours=True,
            hist_kwargs={"density": True, "linewidth": 1.6},
            contour_kwargs={"linewidths": 1.4},
        )
        handles.append(plt.Line2D([0], [0], color=COLORS[m], lw=2.2, label=DISPLAY_NAMES[m]))

    if fig is not None:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
        fig.legend(handles=handles, loc="upper right", frameon=True, fontsize=10)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved corner plot: {out_path}")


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
    args = parser.parse_args()

    posteriors = {}
    benchmarks = {}
    inj_truths = None

    for m in MODELS:
        label = f"{args.mode}_{m}"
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
        intrinsic_params = ["chirp_mass", "q_sur", "chi_eff", "chi_p"]
        intrinsic_labels = [r"$\mathcal{M}_c\,[M_\odot]$", r"$q = m_1/m_2$", r"$\chi_{\mathrm{eff}}$", r"$\chi_p$"]
        truths_int = [inj_truths[p] for p in intrinsic_params] if inj_truths else None
        plot_overlaid_corner(
            posteriors, intrinsic_params, intrinsic_labels, truths_int,
            os.path.join(args.outdir, f"{args.mode}_corner_intrinsic.png"),
            f"Intrinsic Posterior Comparison ({args.mode})",
        )

        extrinsic_params = ["luminosity_distance", "theta_jn", "geocent_time"]
        extrinsic_labels = [r"$d_L\,[\mathrm{Mpc}]$", r"$\theta_{JN}$", r"$t_c\,[\mathrm{s}]$"]
        if any(
            all(p in posteriors[m].columns and np.std(posteriors[m][p]) > 1e-9 for p in extrinsic_params)
            for m in present_p
        ):
            truths_ext = [inj_truths[p] for p in extrinsic_params] if inj_truths else None
            plot_overlaid_corner(
                posteriors, extrinsic_params, extrinsic_labels, truths_ext,
                os.path.join(args.outdir, f"{args.mode}_corner_extrinsic.png"),
                f"Extrinsic Posterior Comparison ({args.mode})",
            )

    plot_timing_bar(benchmarks, os.path.join(args.outdir, f"{args.mode}_timing_benchmark.png"))


if __name__ == "__main__":
    main()
