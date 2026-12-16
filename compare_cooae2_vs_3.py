#!/usr/bin/env python3
"""Head-to-head diagnostic comparison of cooAE_l2modes_2 vs cooAE_l2modes_3 on NRSur7dq4v2."""

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cooae_cmp")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)
from diagnose_cooae2 import MODE_NAMES, SVD_BENCHMARK

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.size"] = 9.5
plt.rcParams["axes.titlesize"] = 10.5
plt.rcParams["axes.labelsize"] = 9.5

C2 = "#ea580c"  # orange for cooAE_l2modes_2
C3 = "#2563eb"  # blue for cooAE_l2modes_3
CSVD = "#16a34a"


def main():
    d2 = dict(np.load(os.path.join(REPO_ROOT, "runs/COOAE2/cooAE_l2modes_2_diagnostics.npz"), allow_pickle=False))
    d3 = dict(np.load(os.path.join(REPO_ROOT, "runs/COOAE3/cooAE_l2modes_3_diagnostics.npz"), allow_pickle=False))
    with open(os.path.join(REPO_ROOT, "runs/COOAE2/cooAE_l2modes_2_summary.json")) as f:
        s2 = json.load(f)
    with open(os.path.join(REPO_ROOT, "runs/COOAE3/cooAE_l2modes_3_summary.json")) as f:
        s3 = json.load(f)
    h2 = pd.read_csv(os.path.join(REPO_ROOT, "runs/COOAE2/cooAE_l2modes_2_history.csv"))
    h3 = pd.read_csv(os.path.join(REPO_ROOT, "runs/cooAE_l2modes_3_history.csv"))

    assert np.array_equal(d2["idx_test"], d3["idx_test"]), "Test indices differ!"

    out_dir = os.path.join(REPO_ROOT, "runs/COOAE3")
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, "cooAE_2_vs_3_comparison.pdf")
    json_path = os.path.join(out_dir, "cooAE_2_vs_3_comparison.json")

    mm2 = np.clip(d2["inert_mm_exact"], 1e-16, 1.0)
    mm3 = np.clip(d3["inert_mm_exact"], 1e-16, 1.0)
    ratio = mm2 / mm3

    tp = d3["test_params"]
    q_arr = tp[:, 0]
    chi1 = tp[:, 1:4]
    chi2 = tp[:, 4:7]
    chi_eff = (q_arr * chi1[:, 2] + chi2[:, 2]) / (1.0 + q_arr)
    chi_p = np.maximum(
        np.linalg.norm(chi1[:, :2], axis=1),
        ((3.0 + 4.0 / q_arr) / (4.0 + 3.0 * q_arr)) * np.linalg.norm(chi2[:, :2], axis=1),
    )
    sin_beta = d3["sin_beta_max"]
    times = d3["times"]

    cmp_summary = {
        "n_test": int(len(mm3)),
        "pairwise_improvement": {
            "pct_samples_m3_better": float(np.mean(mm3 < mm2) * 100.0),
            "median_ratio_m2_over_m3": float(np.median(ratio)),
            "p10_ratio_m2_over_m3": float(np.percentile(ratio, 10)),
            "p90_ratio_m2_over_m3": float(np.percentile(ratio, 90)),
            "min_ratio_m2_over_m3": float(np.min(ratio)),
            "max_ratio_m2_over_m3": float(np.max(ratio)),
            "median_mm_gain_factor": float(np.median(mm2) / np.median(mm3)),
            "p95_mm_gain_factor": float(np.percentile(mm2, 95) / np.percentile(mm3, 95)),
            "p99_mm_gain_factor": float(np.percentile(mm2, 99) / np.percentile(mm3, 99)),
            "max_mm_gain_factor": float(np.max(mm2) / np.max(mm3)),
        },
        "m2_inertial_mm": s2["inertial_22_mismatch"],
        "m3_inertial_mm": s3["inertial_22_mismatch"],
        "per_mode_comparison": {
            MODE_NAMES[m]: {
                "m2_coorb_mm_med": float(np.median(d2["mode_mm"][:, m])),
                "m3_coorb_mm_med": float(np.median(d3["mode_mm"][:, m])),
                "coorb_mm_gain": float(np.median(d2["mode_mm"][:, m]) / np.median(d3["mode_mm"][:, m])),
                "m2_rel_l2_med": float(np.median(d2["mode_rel_l2"][:, m])),
                "m3_rel_l2_med": float(np.median(d3["mode_rel_l2"][:, m])),
                "rel_l2_gain": float(np.median(d2["mode_rel_l2"][:, m]) / np.median(d3["mode_rel_l2"][:, m])),
                "m2_scale_bias_pct_med": float(np.median(np.abs(d2["mode_scale"][:, m])) * 100.0),
                "m3_scale_bias_pct_med": float(np.median(np.abs(d3["mode_scale"][:, m])) * 100.0),
                "m2_injected_inert_mm_med": float(np.median(d2["inject_one_mm"][:, m])),
                "m3_injected_inert_mm_med": float(np.median(d3["inject_one_mm"][:, m])),
                "m2_oracle_inert_mm_med": float(np.median(d2["oracle_one_mm"][:, m])),
                "m3_oracle_inert_mm_med": float(np.median(d3["oracle_one_mm"][:, m])),
            }
            for m in range(5)
        },
        "scale_vs_shape": {
            "m2": s2["scale_vs_shape_ablation_n1024"],
            "m3": s3["scale_vs_shape_ablation_n1024"],
        },
        "latent_spectrum": {
            "m2": {k: v for k, v in s2["irmae_latent_spectrum"].items() if k != "pca_truncation_curve"},
            "m3": {k: v for k, v in s3["irmae_latent_spectrum"].items() if k != "pca_truncation_curve"},
        },
        "temporal_profile": {
            "m2": s2["temporal_error_profile"],
            "m3": s3["temporal_error_profile"],
        },
    }
    with open(json_path, "w") as jf:
        json.dump(cmp_summary, jf, indent=2)

    with PdfPages(pdf_path) as pdf:
        # PAGE 1: Training Curves & Convergence
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
        fig.suptitle(
            "cooAE_l2modes_2 (1300/3000 ep, precond=15) vs cooAE_l2modes_3 (1800/2000 ep, precond=30) — Training",
            fontsize=12.2, fontweight="bold",
        )
        ep2 = np.arange(1, len(h2) + 1)
        ep3 = np.arange(1, len(h3) + 1)

        ax = axes[0, 0]
        ax.plot(ep2, pd.Series(h2["val_loss"]).rolling(15, min_periods=1).median(), color=C2, lw=1.8, label=f"m2 val_loss (best={h2['val_loss'].min():.2f})")
        ax.plot(ep3, pd.Series(h3["val_loss"]).rolling(15, min_periods=1).median(), color=C3, lw=1.8, label=f"m3 val_loss (best={h3['val_loss'].min():.2f})")
        ax.set_title("A. Validation Total Loss (15-ep rolling median)")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Total Loss")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8.5)

        ax = axes[0, 1]
        ax.semilogy(ep2, pd.Series(h2["val_mm"]).rolling(15, min_periods=1).median(), color=C2, lw=1.8, label=f"m2 val_mm (best={h2['val_mm'].min():.2e})")
        ax.semilogy(ep3, pd.Series(h3["val_mm"]).rolling(15, min_periods=1).median(), color=C3, lw=1.8, label=f"m3 val_mm (best={h3['val_mm'].min():.2e})")
        ax.set_title("B. Weighted Co-orbital Validation Mismatch & LR")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Weighted Val Mismatch")
        ax.grid(True, which="both", alpha=0.3)
        ax_lr = ax.twinx()
        ax_lr.plot(ep2, h2["lr"], color=C2, ls="--", lw=1.1, alpha=0.65, label="m2 LR")
        ax_lr.plot(ep3, h3["lr"], color=C3, ls="--", lw=1.1, alpha=0.65, label="m3 LR")
        ax_lr.set_ylabel("Learning Rate")
        l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax_lr.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper right")

        ax = axes[1, 0]
        ax.semilogy(ep2, pd.Series(h2["val_l1_2"]).rolling(15, min_periods=1).median(), color=C2, lw=1.8, label="m2 (2,0) L1")
        ax.semilogy(ep3, pd.Series(h3["val_l1_2"]).rolling(15, min_periods=1).median(), color=C3, lw=1.8, label="m3 (2,0) L1")
        ax.semilogy(ep2, pd.Series(h2["val_l1"]).rolling(15, min_periods=1).median(), color=C2, ls="--", lw=1.3, label="m2 weighted L1")
        ax.semilogy(ep3, pd.Series(h3["val_l1"]).rolling(15, min_periods=1).median(), color=C3, ls="--", lw=1.3, label="m3 weighted L1")
        ax.set_title("C. Why m3 Wins: (2,0) Mode L1 Collapse Completely Eliminated")
        ax.set_xlabel("Epoch"); ax.set_ylabel("SmoothL1 Error")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8.2)

        ax = axes[1, 1]
        ax.semilogy(ep2, pd.Series(h2["val_mm_4"]).rolling(15, min_periods=1).median(), color=C2, lw=1.8, label="m2 (2,+2) MM")
        ax.semilogy(ep3, pd.Series(h3["val_mm_4"]).rolling(15, min_periods=1).median(), color=C3, lw=1.8, label="m3 (2,+2) MM")
        ax.semilogy(ep2, pd.Series(h2["val_mm_3"]).rolling(15, min_periods=1).median(), color=C2, ls="--", lw=1.3, label="m2 (2,+1) MM")
        ax.semilogy(ep3, pd.Series(h3["val_mm_3"]).rolling(15, min_periods=1).median(), color=C3, ls="--", lw=1.3, label="m3 (2,+1) MM")
        ax.set_title("D. Dominant Mode Val Mismatch: (2,+2) and (2,+1)")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Mode Co-orbital Mismatch")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8.2)

        plt.tight_layout(rect=[0, 0, 1, 0.95]); pdf.savefig(fig); plt.close(fig)

        # PAGE 2: Test Inertial (2,2) Mismatch & Pairwise Gain
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
        fig.suptitle(
            f"Test Inertial (2,2) Mismatch (N={len(mm3):,}): "
            f"m2 Med={np.median(mm2):.2e} (P99={np.percentile(mm2,99):.2e}) vs "
            f"m3 Med={np.median(mm3):.2e} (P99={np.percentile(mm3,99):.2e}) — "
            f"{np.median(mm2)/np.median(mm3):.1f}x Med / {np.percentile(mm2,99)/np.percentile(mm3,99):.1f}x P99 Gain",
            fontsize=11.5, fontweight="bold",
        )

        ax = axes[0]
        bins = np.linspace(-8.8, -3.8, 60)
        ax.hist(np.log10(mm2), bins=bins, density=True, color=C2, alpha=0.55, edgecolor="white", lw=0.3, label=f"m2 (med={np.median(mm2):.2e})")
        ax.hist(np.log10(mm3), bins=bins, density=True, color=C3, alpha=0.65, edgecolor="white", lw=0.3, label=f"m3 (med={np.median(mm3):.2e})")
        ax.axvline(np.log10(np.median(mm2)), color=C2, ls="--", lw=1.5)
        ax.axvline(np.log10(np.median(mm3)), color=C3, ls="--", lw=1.5)
        ax.set_title("A. log10 Inertial (2,2) Mismatch Density")
        ax.set_xlabel("log10(Inertial (2,2) Mismatch)"); ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8.2)

        ax = axes[1]
        for arr, lbl, col, ls in [
            (mm2, f"m2 All (med={np.median(mm2):.2e})", C2, "-"),
            (mm2[q_arr > 3.5], f"m2 q>3.5 (med={np.median(mm2[q_arr>3.5]):.2e})", C2, "--"),
            (mm3, f"m3 All (med={np.median(mm3):.2e})", C3, "-"),
            (mm3[q_arr > 3.5], f"m3 q>3.5 (med={np.median(mm3[q_arr>3.5]):.2e})", C3, "--"),
            (mm3[chi_p >= 0.55], f"m3 chi_p>=0.55 (med={np.median(mm3[chi_p>=0.55]):.2e})", "#7c3aed", ":"),
        ]:
            s_a = np.sort(arr)
            ax.semilogx(s_a, np.linspace(0, 1, len(s_a)), color=col, ls=ls, lw=1.7, label=lbl)
        ax.set_title("B. Empirical CDF Across Mass Ratio & Precession")
        ax.set_xlabel("Inertial (2,2) Mismatch"); ax.set_ylabel("CDF")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.6, loc="lower right")

        ax = axes[2]
        sc = ax.scatter(mm2, mm3, c=sin_beta, cmap="viridis", s=3, alpha=0.35, rasterized=True)
        lims = [min(mm3.min(), mm2.min()) * 0.5, max(mm2.max(), mm3.max()) * 2.0]
        ax.plot(lims, lims, "k--", lw=1.0, label="Parity (1x)")
        ax.plot(lims, [l / 10 for l in lims], color="#64748b", ls=":", lw=1.0, label="10x better")
        ax.plot(lims, [l / 100 for l in lims], color="#dc2626", ls=":", lw=1.0, label="100x better")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lims); ax.set_ylim(lims)
        cb = plt.colorbar(sc, ax=ax, pad=0.02); cb.set_label("sin(beta)_max")
        ax.set_title(f"C. Pairwise: m3 Wins on {np.mean(mm3<mm2)*100:.2f}% (med {np.median(ratio):.1f}x)")
        ax.set_xlabel("m2 Inertial Mismatch"); ax.set_ylabel("m3 Inertial Mismatch")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.6, loc="upper left")

        plt.tight_layout(rect=[0, 0, 1, 0.91]); pdf.savefig(fig); plt.close(fig)

        # PAGE 3: Per-Mode Attribution, Scale-vs-Shape & IRMAE Latent vs SVD
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0))
        fig.suptitle("Per-Mode Reconstruction, Scale-vs-Shape Ablation & IRMAE Latent Frontier vs Linear SVD", fontsize=12, fontweight="bold")
        xp = np.arange(5); w = 0.34

        ax = axes[0]
        ax.bar(xp - w / 2, np.median(d2["mode_rel_l2"], axis=0), width=w, color=C2, alpha=0.85, label="m2 Rel L2 (Med)")
        ax.bar(xp + w / 2, np.median(d3["mode_rel_l2"], axis=0), width=w, color=C3, alpha=0.85, label="m3 Rel L2 (Med)")
        ax.plot(xp - w / 2, np.median(np.abs(d2["mode_scale"]), axis=0), "s--", color="#9a3412", ms=5, label="m2 |Scale bias| (Med)")
        ax.plot(xp + w / 2, np.median(np.abs(d3["mode_scale"]), axis=0), "o-", color="#1e3a8a", ms=5, label="m3 |Scale bias| (Med)")
        ax.set_yscale("log"); ax.set_xticks(xp); ax.set_xticklabels(MODE_NAMES)
        ax.set_title("A. Co-orbital Mode Rel L2 & Scale Bias")
        ax.set_ylabel("Relative L2 / | ||p||/||t|| - 1 |"); ax.grid(True, which="both", axis="y", alpha=0.3); ax.legend(fontsize=7.6)

        ax = axes[1]
        for arr, lbl, col, ls in [
            (d2["ab_base_mm"], f"m2 Raw (med={np.median(d2['ab_base_mm']):.2e})", C2, "-"),
            (d2["mm_norm_corr"], f"m2 +Exact Norm (med={np.median(d2['mm_norm_corr']):.2e})", C2, "--"),
            (d3["ab_base_mm"], f"m3 Raw (med={np.median(d3['ab_base_mm']):.2e})", C3, "-"),
            (d3["mm_norm_corr"], f"m3 +Exact Norm (med={np.median(d3['mm_norm_corr']):.2e})", C3, "--"),
        ]:
            sa = np.sort(np.clip(arr, 1e-16, 1.0))
            ax.semilogx(sa, np.linspace(0, 1, len(sa)), color=col, ls=ls, lw=1.7, label=lbl)
        ax.set_title("B. Scale-vs-Shape Ablation (N=1,024)")
        ax.set_xlabel("Inertial (2,2) Mismatch"); ax.set_ylabel("CDF")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.5, loc="upper left")

        ax = axes[2]
        ax.semilogy(d2["pca_ranks"], d2["pca_med_mm"], "s--", color=C2, lw=1.5, ms=4, label="m2 PCA-k (Med)")
        ax.semilogy(d3["pca_ranks"], d3["pca_med_mm"], "o-", color=C3, lw=1.8, ms=4.5, label="m3 PCA-k (Med)")
        ax.semilogy(d3["pca_ranks"], d3["pca_p99_mm"], "o:", color="#60a5fa", lw=1.3, ms=3.5, label="m3 PCA-k (P99)")
        ax.semilogy(SVD_BENCHMARK["k"], SVD_BENCHMARK["med_mm"], "^-", color=CSVD, lw=1.6, ms=4.5, label="Linear 10-ch SVD (Med)")
        ax.semilogy(SVD_BENCHMARK["k"], SVD_BENCHMARK["p99_mm"], "v--", color="#86efac", mec="#15803d", lw=1.2, ms=3.5, label="Linear 10-ch SVD (P99)")
        ax.set_ylim(1e-10, 2e-3); ax.set_xlim(0, 480)
        ax.set_title("C. Latent Compression vs Linear SVD Frontier")
        ax.set_xlabel("Active Dimension k"); ax.set_ylabel("Inertial (2,2) Mismatch")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.4, loc="lower left")

        plt.tight_layout(rect=[0, 0, 1, 0.92]); pdf.savefig(fig); plt.close(fig)

        # PAGE 4: Temporal Error & Physical Parameter Scaling
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
        fig.suptitle("Temporal Residual Localization & 7D Physical Parameter Scaling (m2 vs m3)", fontsize=12.2, fontweight="bold")

        ax = axes[0, 0]
        ax.semilogy(times, d3["inert_rms_sig_t"], color="#0f172a", lw=1.2, ls="--", label="Inertial |h_{2,2}| RMS")
        ax.semilogy(times, d2["inert_rms_err_t"], color=C2, lw=1.6, label="m2 Inertial |dh_{2,2}| RMS")
        ax.semilogy(times, d3["inert_rms_err_t"], color=C3, lw=1.6, label="m3 Inertial |dh_{2,2}| RMS")
        ax.set_title("A. Full Inspiral-to-Ringdown Inertial RMS Residual")
        ax.set_xlabel("Time t [M]"); ax.set_ylabel("RMS Amplitude / Error")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8.2)

        ax = axes[0, 1]
        zm = times >= -150.0
        ax.semilogy(times[zm], d2["inert_phase_rms_t"][zm], color=C2, lw=1.6, label="m2 Phase RMS [rad]")
        ax.semilogy(times[zm], d3["inert_phase_rms_t"][zm], color=C3, lw=1.6, label="m3 Phase RMS [rad]")
        ax.semilogy(times[zm], d2["inert_amp_rel_rms_t"][zm], color=C2, ls="--", lw=1.4, label="m2 Rel Amp |dA|/A RMS")
        ax.semilogy(times[zm], d3["inert_amp_rel_rms_t"][zm], color=C3, ls="--", lw=1.4, label="m3 Rel Amp |dA|/A RMS")
        ax.axvline(0.0, color="#64748b", ls=":", lw=1.1)
        ax.set_title("B. Merger & Ringdown Phase and Amplitude Error [-150, +98] M")
        ax.set_xlabel("Time t [M]"); ax.set_ylabel("RMS Error")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8.0)

        for ax, xval, xl, ttl in [
            (axes[1, 0], q_arr, "Mass Ratio q", "C. Inertial Mismatch vs Mass Ratio q"),
            (axes[1, 1], sin_beta, "Max Coprecessing Tilt sin(beta)_max", "D. Inertial Mismatch vs Precession Tilt sin(beta)_max"),
        ]:
            bins_x = np.linspace(xval.min(), xval.max(), 13)
            xc, m2_50, m2_99, m3_50, m3_99 = [], [], [], [], []
            for b0, b1 in zip(bins_x[:-1], bins_x[1:]):
                msk = (xval >= b0) & (xval <= b1)
                if np.sum(msk) >= 15:
                    xc.append(0.5 * (b0 + b1))
                    m2_50.append(np.median(mm2[msk])); m2_99.append(np.percentile(mm2[msk], 99))
                    m3_50.append(np.median(mm3[msk])); m3_99.append(np.percentile(mm3[msk], 99))
            ax.semilogy(xc, m2_50, "s-", color=C2, lw=1.7, ms=4, label="m2 Median")
            ax.semilogy(xc, m2_99, "s--", color=C2, lw=1.2, ms=3.5, alpha=0.75, label="m2 P99")
            ax.semilogy(xc, m3_50, "o-", color=C3, lw=1.8, ms=4.5, label="m3 Median")
            ax.semilogy(xc, m3_99, "o--", color=C3, lw=1.3, ms=3.5, alpha=0.8, label="m3 P99")
            ax.set_title(ttl); ax.set_xlabel(xl); ax.set_ylabel("Inertial (2,2) Mismatch")
            ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8.0)

        plt.tight_layout(rect=[0, 0, 1, 0.95]); pdf.savefig(fig); plt.close(fig)

    print(f"Saved comparison PDF:  {pdf_path}")
    print(f"Saved comparison JSON: {json_path}")
    print(f"Pairwise m3 better than m2 on {cmp_summary['pairwise_improvement']['pct_samples_m3_better']:.2f}% of {len(mm3):,} waveforms")
    print(f"Median gain: {cmp_summary['pairwise_improvement']['median_mm_gain_factor']:.2f}x | P99 gain: {cmp_summary['pairwise_improvement']['p99_mm_gain_factor']:.2f}x | Max gain: {cmp_summary['pairwise_improvement']['max_mm_gain_factor']:.2f}x")


if __name__ == "__main__":
    main()
