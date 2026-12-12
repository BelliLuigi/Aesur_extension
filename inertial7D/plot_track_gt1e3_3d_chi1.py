"""Plot 5-group 3D scatter plots of primary spin vector (chi_1x, chi_1y, chi_1z)
colored by mass ratio q, one panel per >1e-3 trajectory group:
  1. Green:  NRSur >1e-3 -> FT <=1e-3 (recovered)
  2. Blue:   NRSur >1e-3 -> improved, still >1e-3
  3. Red:    NRSur >1e-3 -> worsened in FT
  4. Orange: Entered >1e-3 at IRMAE pre-FT
  5. Purple: Entered >1e-3 only at FT

Outputs:
  - runs/track_gt1e-3_chi1_3d_groups.png
  - runs/track_gt1e-3_chi1_3d_groups.pdf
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


def draw_reference_sphere(ax, radius: float = 0.8):
    """Draw light equatorial/meridian circles of radius `radius` and origin axes for 3D depth."""
    theta = np.linspace(0, 2 * np.pi, 120)
    c, s = radius * np.cos(theta), radius * np.sin(theta)
    z0 = np.zeros_like(theta)
    kw = dict(color="#bbbbbb", linewidth=0.7, alpha=0.55, linestyle="--")
    ax.plot(c, s, z0, **kw)   # xy equator
    ax.plot(c, z0, s, **kw)   # xz meridian
    ax.plot(z0, c, s, **kw)   # yz meridian

    # Faint axes through origin
    akw = dict(color="#888888", linewidth=0.6, alpha=0.45)
    ax.plot([-radius, radius], [0, 0], [0, 0], **akw)
    ax.plot([0, 0], [-radius, radius], [0, 0], **akw)
    ax.plot([0, 0], [0, 0], [-radius, radius], **akw)


def main():
    npz_path = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_mismatches.npz")
    d = np.load(npz_path, allow_pickle=True)
    params = d["params"]
    m_nrsur = d["nrsur_joint_mm"]
    m_base = d["base_joint_mm"]
    m_ft = d["ft_joint_mm"]
    thresh = 1e-3

    q = params[:, 0]
    chi1 = params[:, 1:4]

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
    cmap = plt.get_cmap("rainbow")

    fig = plt.figure(figsize=(16.5, 10.2))
    gs = fig.add_gridspec(2, 3, top=0.87, wspace=0.14, hspace=0.22)

    for k, (cat, title, title_color) in enumerate(groups):
        row, col = divmod(k, 3)
        ax = fig.add_subplot(gs[row, col], projection="3d")
        idxs = [i for i in tracked_idx if categories[i] == cat]

        draw_reference_sphere(ax, radius=0.8)

        # Draw faint drop-lines to z = -0.85 floor for readability
        for i in idxs:
            ax.plot(
                [chi1[i, 0], chi1[i, 0]],
                [chi1[i, 1], chi1[i, 1]],
                [-0.85, chi1[i, 2]],
                color="#999999", linewidth=0.5, alpha=0.35,
            )

        ax.scatter(
            chi1[idxs, 0], chi1[idxs, 1], chi1[idxs, 2],
            c=q[idxs], cmap=cmap, norm=norm,
            s=75, edgecolors="#111111", linewidths=0.7, depthshade=False,
        )

        ax.set_xlim(-0.85, 0.85)
        ax.set_ylim(-0.85, 0.85)
        ax.set_zlim(-0.85, 0.85)
        ax.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
        ax.set_yticks([-0.8, -0.4, 0.0, 0.4, 0.8])
        ax.set_zticks([-0.8, -0.4, 0.0, 0.4, 0.8])
        ax.tick_params(labelsize=8.0)
        ax.set_xlabel(r"$\chi_{1x}$", fontsize=10.5, labelpad=4)
        ax.set_ylabel(r"$\chi_{1y}$", fontsize=10.5, labelpad=4)
        ax.set_zlabel(r"$\chi_{1z}$", fontsize=10.5, labelpad=4)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=22, azim=38)
        ax.set_title(f"{title}\n(n = {len(idxs)})", fontsize=10.8, fontweight="bold", color=title_color, pad=6)

    # 6th slot: clean summary + colorbar
    ax_info = fig.add_subplot(gs[1, 2])
    ax_info.axis("off")

    summary_lines = ["Group Summary (47 tracked waveforms)\n"]
    for cat, title, _ in groups:
        idxs = [i for i in tracked_idx if categories[i] == cat]
        q_g = q[idxs]
        c1_g = np.linalg.norm(chi1[idxs], axis=1)
        summary_lines.append(
            f"• {title} (n={len(idxs)})\n"
            f"    q ∈ [{q_g.min():.2f}, {q_g.max():.2f}] (med {np.median(q_g):.2f}),  "
            f"|χ₁| med {np.median(c1_g):.2f}"
        )
    ax_info.text(
        0.02, 0.92, "\n\n".join(summary_lines),
        va="top", ha="left", fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f8fa", edgecolor="#cccccc"),
    )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.925, 0.14, 0.018, 0.72])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(r"Mass ratio $q = m_1 / m_2$", fontsize=11.5, fontweight="bold")

    fig.suptitle(
        r"Primary Spin $\vec{\chi}_1 = (\chi_{1x}, \chi_{1y}, \chi_{1z})$ by Trajectory Group (colored by $q$)"
        "\nDashed circles show the |χ₁| = 0.8 domain boundary",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    out_png = os.path.join(REPO_ROOT, "runs/track_gt1e-3_chi1_3d_groups.png")
    out_pdf = os.path.join(REPO_ROOT, "runs/track_gt1e-3_chi1_3d_groups.pdf")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved:\n  {out_png}\n  {out_pdf}")


if __name__ == "__main__":
    main()
