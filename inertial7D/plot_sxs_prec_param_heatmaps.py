"""Plot 3x3 parameter-space mismatch scatter maps on the SXS_prec holdout test set (N=95):
  Rows:
    1. NRSur7dq4v2
    2. IRMAE Mappers (pre-FT)
    3. 2irmae_sxs_finetune
  Columns:
    1. (q, |chi_1|)  — mass ratio vs primary spin magnitude
    2. (q, |chi_2|)  — mass ratio vs secondary spin magnitude
    3. (q, chi_p)    — mass ratio vs effective precessing spin (Schmidt+ 2015)

Uses a shared LogNorm rainbow colormap across all 9 panels and highlights all
samples with mismatch > 5e-3 as bold-bordered squares.

Outputs:
  - runs/compare_sxs_prec_test_param_heatmaps.png
  - runs/compare_sxs_prec_test_param_heatmaps.pdf
"""

import os
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)


def compute_spin_features(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (q, |chi1|, |chi2|, chi_p) from params shape (N, 7)."""
    q = params[:, 0]
    chi1 = params[:, 1:4]
    chi2 = params[:, 4:7]

    chi1_mag = np.linalg.norm(chi1, axis=1)
    chi2_mag = np.linalg.norm(chi2, axis=1)

    chi1_perp = np.hypot(chi1[:, 0], chi1[:, 1])
    chi2_perp = np.hypot(chi2[:, 0], chi2[:, 1])
    # Schmidt, Ohme, Hannam (2015) effective precessing spin with q = m1/m2 >= 1
    b_factor = (4.0 + 3.0 * q) / (q * (4.0 * q + 3.0))
    chi_p = np.maximum(chi1_perp, b_factor * chi2_perp)
    return q, chi1_mag, chi2_mag, chi_p


def binned_median_2d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (grid_median, grid_count) with shape (len(y_edges)-1, len(x_edges)-1)."""
    nx = len(x_edges) - 1
    ny = len(y_edges) - 1
    grid_med = np.full((ny, nx), np.nan, dtype=np.float64)
    grid_cnt = np.zeros((ny, nx), dtype=np.int64)

    ix = np.clip(np.digitize(x, x_edges) - 1, 0, nx - 1)
    iy = np.clip(np.digitize(y, y_edges) - 1, 0, ny - 1)

    for j in range(ny):
        for i in range(nx):
            mask = (ix == i) & (iy == j)
            cnt = int(mask.sum())
            if cnt > 0:
                grid_cnt[j, i] = cnt
                grid_med[j, i] = float(np.median(z[mask]))
    return grid_med, grid_cnt


def main():
    npz_path = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_mismatches.npz")
    d = np.load(npz_path, allow_pickle=True)
    params = d["params"]
    names = d["names"]
    q, chi1_mag, chi2_mag, chi_p = compute_spin_features(params)
    n_test = len(q)

    models = [
        ("NRSur7dq4v2", d["nrsur_joint_mm"]),
        ("IRMAE Mappers (pre-FT)", d["base_joint_mm"]),
        ("2irmae_sxs_finetune", d["ft_joint_mm"]),
    ]

    y_specs = [
        (chi1_mag, r"Primary spin $|\vec{\chi}_1|$"),
        (chi2_mag, r"Secondary spin $|\vec{\chi}_2|$"),
        (chi_p, r"Effective precessing spin $\chi_p$"),
    ]

    # Shared log color scale across all 9 panels for direct visual comparison
    all_mm = np.concatenate([m for _, m in models])
    vmin = max(float(np.percentile(all_mm, 1)), 1e-6)
    vmax = float(np.max(all_mm))
    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("rainbow")
    thresh = 5e-3

    fig, axes = plt.subplots(
        3, 3, figsize=(14.0, 11.8), sharex=True, sharey=True,
        gridspec_kw={"wspace": 0.10, "hspace": 0.14},
    )

    for r, (model_name, mm) in enumerate(models):
        high_mask = mm > thresh
        low_mask = ~high_mask
        n_high = int(high_mask.sum())
        for c, (y_vals, y_label) in enumerate(y_specs):
            ax = axes[r, c]

            # Samples with mismatch <= 5e-3 (circles)
            ax.scatter(
                q[low_mask], y_vals[low_mask], c=mm[low_mask], cmap=cmap, norm=norm,
                marker="o", s=44, edgecolors="#444444", linewidths=0.5, alpha=0.88, zorder=2,
            )

            # Highlight all samples with mismatch > 5e-3 (squares with thin black border)
            ax.scatter(
                q[high_mask], y_vals[high_mask], c=mm[high_mask], cmap=cmap, norm=norm,
                marker="s", s=85, edgecolors="#000000", linewidths=0.7, zorder=4,
            )

            if r == 0:
                ax.set_title(y_label, fontsize=12.0, fontweight="bold", pad=8)
            if c == 0:
                ax.set_ylabel(
                    f"{model_name}\n(med={np.median(mm):.2e}, >5e-3: {n_high}/{n_test})",
                    fontsize=10.2, fontweight="bold",
                )
            if r == 2:
                ax.set_xlabel(r"Mass ratio $q = m_1 / m_2$", fontsize=11.0)

            ax.set_xlim(0.92, 4.08)
            ax.set_ylim(-0.03, 0.86)
            ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(
        sm, ax=axes, orientation="vertical", fraction=0.025, pad=0.02, aspect=35,
    )
    cbar.set_label("Joint Waveform Mismatch  (1 - Overlap)", fontsize=11.5, fontweight="bold")
    cbar.ax.axhline(thresh, color="#000000", linewidth=2.2)

    fig.suptitle(
        f"SXS_prec Holdout Test Set (N = {n_test}) — Mismatch Across Parameter Space\n"
        "Circles: mismatch ≤ 5e-3  |  Squares: mismatch > 5e-3",
        fontsize=13.0, fontweight="bold", y=0.965,
    )

    out_png = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_param_heatmaps.png")
    out_pdf = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_param_heatmaps.pdf")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmaps to:\n  {out_png}\n  {out_pdf}")

    # Print top-5 worst waveforms per model
    for model_name, mm in models:
        print(f"\nTop 5 worst mismatches — {model_name}:")
        order = np.argsort(mm)[::-1][:5]
        for idx in order:
            print(
                f"  {names[idx]:<12s} | mm={mm[idx]:.3e} | "
                f"q={q[idx]:.2f}, |chi1|={chi1_mag[idx]:.3f}, |chi2|={chi2_mag[idx]:.3f}, chi_p={chi_p[idx]:.3f}"
            )


if __name__ == "__main__":
    main()
