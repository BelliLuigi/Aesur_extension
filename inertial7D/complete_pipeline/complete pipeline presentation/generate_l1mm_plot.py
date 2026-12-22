#!/usr/bin/env python3
"""
Plot the exact L1MM phase loss decomposed into its two terms:
    L(dphi) = log(MM_phase(dphi) + eps) + lambda * SL1_beta(dphi)
with the repository hyperparameters from utils_inertial7d.py:
    lambda = 10.0, beta = 1e-5, eps = 1e-11
(assuming a uniform phase error dphi across energy-weighted samples, sum w_t = 1).

Left panel:  Loss value vs |dphi| [rad]
Right panel: Gradient magnitude |dL / ddphi| vs |dphi| [rad] (shows which term drives training)

Usage:
    .venv/bin/python "inertial7D/complete_pipeline/complete pipeline presentation/generate_l1mm_plot.py"
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, "figs")
OUT_PDF = os.path.join(FIG_DIR, "l1mm_loss_decomposition.pdf")
OUT_PNG = os.path.join(FIG_DIR, "l1mm_loss_decomposition.png")

LAM = 10.0
BETA = 1e-5
EPS = 1e-11

# Okabe-Ito palette consistent with the rest of the presentation
C_MM = "#0072B2"
C_L1 = "#D55E00"
C_TOT = "#1A1D21"


def smooth_l1(x, beta):
    ax = np.abs(x)
    return np.where(ax < beta, 0.5 * x**2 / beta, ax - 0.5 * beta)


def smooth_l1_grad(x, beta):
    ax = np.abs(x)
    return np.where(ax < beta, ax / beta, 1.0)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    dphi = np.geomspace(1e-7, np.pi, 2000)

    mm = 2.0 * np.sin(0.5 * dphi) ** 2
    loss_mm = np.log(mm + EPS)
    loss_l1 = LAM * smooth_l1(dphi, BETA)
    loss_tot = loss_mm + loss_l1

    grad_mm = np.abs(np.sin(dphi)) / (mm + EPS)
    grad_l1 = LAM * smooth_l1_grad(dphi, BETA)
    grad_tot = np.abs(np.sin(dphi) / (mm + EPS) + LAM * smooth_l1_grad(dphi, BETA))

    # Crossover where |d(log_mm)/dphi| == |d(lam*SL1)/dphi|
    idx_cross = int(np.argmin(np.abs(grad_mm - grad_l1)))
    dphi_cross = float(dphi[idx_cross])
    dphi_eps = float(np.sqrt(2.0 * EPS))
    print(f"Gradient crossover at |dphi| = {dphi_cross:.4f} rad (|grad| = {grad_l1[idx_cross]:.2f})")
    print(f"log-MM gradient peak at |dphi| ~ sqrt(2*eps) = {dphi_eps:.2e} rad (max = {grad_mm.max():.2e})")

    rc_style = {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.85,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "axes.labelsize": 11.2,
        "axes.titlesize": 11.6,
    }

    with plt.rc_context(rc_style):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.72), dpi=220)
        fig.patch.set_facecolor("white")

        # --- Left panel: Loss value ---
        ax1.plot(dphi, loss_mm, color=C_MM, lw=2.1, label=r"$\log(\mathcal{M}_\phi + \epsilon)$")
        ax1.plot(dphi, loss_l1, color=C_L1, lw=2.1, label=r"$\lambda\,\mathrm{SL1}_\beta(\Delta\phi)$")
        ax1.plot(dphi, loss_tot, color=C_TOT, lw=1.7, ls="--", label=r"Total $\mathcal{L}$")

        ax1.axvline(dphi_cross, color="#68707A", ls=":", lw=1.1, zorder=0)
        ax1.axhline(0.0, color="#B0B6BF", ls="-", lw=0.7, zorder=0)
        ax1.text(
            dphi_cross * 0.85, 29.5, rf"$\approx {dphi_cross:.2f}\ \mathrm{{rad}}$",
            ha="right", va="top", fontsize=8.8, color="#4A515A",
        )
        ax1.set_xscale("log")
        ax1.set_xlim(1e-7, np.pi)
        ax1.set_ylim(-28.0, 34.0)
        ax1.set_xlabel(r"Phase error $|\Delta\phi|$ [rad]")
        ax1.set_ylabel("Loss value")
        ax1.set_title(r"Loss Value ($\lambda=10,\ \beta=10^{-5},\ \epsilon=10^{-11}$)", pad=6)
        ax1.grid(color="#D5DBE3", lw=0.55, alpha=0.7)
        ax1.tick_params(which="both", top=True, right=True, length=3.5)
        ax1.legend(loc="center left", frameon=True, facecolor="white", edgecolor="#C8CDD5", fontsize=9.3)

        # --- Right panel: Gradient magnitude (which term drives updates) ---
        ax2.axvspan(1e-7, dphi_cross, color=C_MM, alpha=0.06, zorder=0)
        ax2.axvspan(dphi_cross, np.pi, color=C_L1, alpha=0.06, zorder=0)

        ax2.plot(dphi, grad_mm, color=C_MM, lw=2.1, label=r"$|\partial_{\Delta\phi}\log(\mathcal{M}_\phi + \epsilon)|$")
        ax2.plot(dphi, grad_l1, color=C_L1, lw=2.1, label=r"$|\partial_{\Delta\phi}(\lambda\,\mathrm{SL1}_\beta)|$")
        ax2.plot(dphi, grad_tot, color=C_TOT, lw=1.5, ls="--", label=r"$|\partial_{\Delta\phi}\mathcal{L}|$")

        ax2.axvline(dphi_cross, color="#68707A", ls=":", lw=1.1, zorder=1)
        ax2.axvline(BETA, color=C_L1, ls="--", lw=0.9, alpha=0.6, zorder=1)
        ax2.axvline(dphi_eps, color=C_MM, ls="--", lw=0.9, alpha=0.6, zorder=1)
        ax2.scatter([dphi_cross], [grad_l1[idx_cross]], color=C_TOT, s=36, zorder=5, edgecolor="white", linewidth=0.8)

        ax2.annotate(
            rf"Crossover" "\n" rf"$|\Delta\phi| \approx {dphi_cross:.2f}$ rad",
            xy=(dphi_cross, grad_l1[idx_cross]),
            xytext=(0.75, 0.35),
            arrowprops=dict(arrowstyle="->", color="#4A515A", lw=0.9),
            fontsize=8.5, color="#22262B", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C8CDD5", lw=0.7),
        )
        ax2.text(
            BETA * 1.38, 2.5e-2, r"$\beta = 10^{-5}$",
            color=C_L1, fontsize=8.1, rotation=90, va="bottom", ha="left",
        )
        ax2.text(
            dphi_eps * 0.72, 2.5e-2, r"$\sqrt{2\epsilon}$",
            color=C_MM, fontsize=8.1, rotation=90, va="bottom", ha="right",
        )
        ax2.text(
            3e-4, 4.5e5, "log-MM dominates\n(fine precision)",
            color=C_MM, fontsize=8.8, fontweight="bold", ha="center", va="top",
        )
        ax2.text(
            1.0, 4.5e5, "SL1 dominates\n(coarse + $\\pi$-wrap)",
            color=C_L1, fontsize=8.8, fontweight="bold", ha="center", va="top",
        )

        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlim(1e-7, np.pi)
        ax2.set_ylim(1e-2, 8e5)
        ax2.set_xlabel(r"Phase error $|\Delta\phi|$ [rad]")
        ax2.set_ylabel(r"Gradient magnitude $|\partial \mathcal{L} / \partial \Delta\phi|$")
        ax2.set_title("Gradient Magnitude (What Drives Optimization)", pad=6)
        ax2.grid(color="#D5DBE3", lw=0.55, alpha=0.7, which="major")
        ax2.tick_params(which="both", top=True, right=True, length=3.5)
        ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 0.02), frameon=True, facecolor="white", edgecolor="#C8CDD5", fontsize=8.5)

        fig.subplots_adjust(left=0.068, right=0.985, bottom=0.135, top=0.915, wspace=0.22)
        fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.05, facecolor="white")
        fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight", pad_inches=0.05, facecolor="white")
        plt.close(fig)
        print(f"Saved: {OUT_PDF} (and {OUT_PNG})")


if __name__ == "__main__":
    main()
