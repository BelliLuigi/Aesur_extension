"""Plot 5-group 2D scatter plots of effective aligned spin (chi_eff) vs effective
precessing spin (chi_p), colored by mass ratio q, one panel per >1e-3 trajectory group:
  1. Green:  NRSur >1e-3 -> FT <=1e-3 (recovered)
  2. Blue:   NRSur >1e-3 -> improved, still >1e-3
  3. Red:    NRSur >1e-3 -> worsened in FT
  4. Orange: Entered >1e-3 at IRMAE pre-FT
  5. Purple: Entered >1e-3 only at FT

Light gray dots in each panel show all 95 SXS_prec test waveforms for context.

Outputs:
  - runs/track_gt1e-3_chieff_chip_groups.png
  - runs/track_gt1e-3_chieff_chip_groups.pdf
"""

import os
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)


def compute_chi_eff_and_chi_p(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (q, chi_eff, chi_p) from params shape (N, 7)."""
    q = params[:, 0]
    chi1 = params[:, 1:4]
    chi2 = params[:, 4:7]

    chi_eff = (q * chi1[:, 2] + chi2[:, 2]) / (1.0 + q)
    chi1_perp = np.hypot(chi1[:, 0], chi1[:, 1])
    chi2_perp = np.hypot(chi2[:, 0], chi2[:, 1])
    b_factor = (4.0 + 3.0 * q) / (q * (4.0 * q + 3.0))
    chi_p = np.maximum(chi1_perp, b_factor * chi2_perp)
    return q, chi_eff, chi_p


def main():
    npz_path = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_mismatches.npz")
    d = np.load(npz_path, allow_pickle=True)
    params = d["params"]
    m_nrsur = d["nrsur_joint_mm"]
    m_base = d["base_joint_mm"]
    m_ft = d["ft_joint_mm"]
    thresh = 1e-3

    q, chi_eff, chi_p = compute_chi_eff_and_chi_p(params)

    gt1 = m_nrsur > thresh
    gt2 = m_base > thresh
    gt3 = m_ft > thresh
    tracked_idx = np.where(gt1 | gt2 | gt3)[0]

    categories = {}
    for i in tracked_idx:
        if gt1[i] and not gt3[i]:
            categories[i] = "nrsur_fixed"
        elif gt1[i] and m_ft[i] < m_nrsur[i]:
            categories[i] = "nrsur_improved"
        elif gt1[i]:
            categories[i] = "nrsur_worsened"
        elif gt2[i]:
            categories[i] = "entered_irmae"
        else:
            categories[i] = "entered_ft_only"

    groups = [
        ("nrsur_fixed",     "NRSur >1e-3 → FT ≤1e-3 (recovered)",  "#2ca02c"),
        ("nrsur_improved",  "NRSur >1e-3 → improved, still >1e-3", "#1f77b4"),
        ("nrsur_worsened",  "NRSur >1e-3 → worsened in FT",        "#d62728"),
        ("entered_irmae",   "Entered >1e-3 at IRMAE pre-FT",       "#ff7f0e"),
        ("entered_ft_only", "Entered >1e-3 only at FT",            "#9467bd"),
    ]

    norm = Normalize(vmin=1.0, vmax=4.0)
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(
        2, 3, figsize=(15.5, 9.2),
        gridspec_kw={"wspace": 0.16, "hspace": 0.28, "top": 0.87},
    )

    theta = np.linspace(0, np.pi, 200)
    env_x = 0.8 * np.cos(theta)
    env_y = 0.8 * np.sin(theta)

    for k, (cat, title, title_color) in enumerate(groups):
        row, col = divmod(k, 3)
        ax = axes[row, col]
        idxs = [i for i in tracked_idx if categories[i] == cat]

        # Faint envelope and zero aligned-spin line
        ax.plot(env_x, env_y, color="#cccccc", linestyle="--", linewidth=0.9, zorder=0)
        ax.axvline(0.0, color="#bbbbbb", linestyle=":", linewidth=0.9, zorder=0)

        # All 95 test samples in light gray for context
        ax.scatter(
            chi_eff, chi_p, color="#e0e3e8", s=26, edgecolors="none", zorder=1,
        )

        # Group samples colored by mass ratio q
        ax.scatter(
            chi_eff[idxs], chi_p[idxs],
            c=q[idxs], cmap=cmap, norm=norm,
            s=80, edgecolors="#111111", linewidths=0.8, zorder=3,
        )

        ax.set_xlim(-0.85, 0.85)
        ax.set_ylim(-0.04, 0.86)
        ax.set_xlabel(r"Effective aligned spin $\chi_{\mathrm{eff}}$", fontsize=10.5)
        ax.set_ylabel(r"Effective precessing spin $\chi_p$", fontsize=10.5)
        ax.set_title(f"{title}\n(n = {len(idxs)})", fontsize=10.8, fontweight="bold", color=title_color, pad=6)
        ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)

    # 6th slot: clean summary box
    ax_info = axes[1, 2]
    ax_info.axis("off")
    summary_lines = ["Group Summary (47 tracked waveforms)\n"]
    for cat, title, _ in groups:
        idxs = [i for i in tracked_idx if categories[i] == cat]
        summary_lines.append(
            f"• {title} (n={len(idxs)})\n"
            f"    q med {np.median(q[idxs]):.2f}  |  "
            f"χ_eff med {np.median(chi_eff[idxs]):+.2f}  |  "
            f"χ_p med {np.median(chi_p[idxs]):.2f}"
        )
    ax_info.text(
        0.02, 0.94, "\n\n".join(summary_lines),
        va="top", ha="left", fontsize=9.1,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f8fa", edgecolor="#cccccc"),
    )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.925, 0.12, 0.018, 0.74])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(r"Mass ratio $q = m_1 / m_2$", fontsize=11.5, fontweight="bold")

    fig.suptitle(
        r"Aligned Spin ($\chi_{\mathrm{eff}}$) vs Precessing Spin ($\chi_p$) by Trajectory Group (colored by $q$)"
        "\nLight gray dots: all 95 SXS_prec test waveforms  |  Dashed arc: χ_eff² + χ_p² = 0.8²",
        fontsize=13.0, fontweight="bold", y=0.965,
    )

    out_png = os.path.join(REPO_ROOT, "runs/track_gt1e-3_chieff_chip_groups.png")
    out_pdf = os.path.join(REPO_ROOT, "runs/track_gt1e-3_chieff_chip_groups.pdf")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved:\n  {out_png}\n  {out_pdf}")


if __name__ == "__main__":
    main()
