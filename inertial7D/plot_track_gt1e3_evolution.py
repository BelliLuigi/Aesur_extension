"""Track the mismatch evolution of all SXS_prec holdout test waveforms that exceed
1e-3 at ANY stage:
  Stage 1: NRSur7dq4v2
  Stage 2: IRMAE Mappers (pre-FT)
  Stage 3: 2irmae_sxs_finetune

Includes waveforms that start <= 1e-3 in NRSur7dq4v2 and enter > 1e-3 at Stage 2 or Stage 3.

Outputs:
  - runs/track_gt1e-3_evolution.png
  - runs/track_gt1e-3_evolution.pdf
  - runs/track_gt1e-3_evolution.csv
"""

import csv
import os
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)


def main():
    npz_path = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_mismatches.npz")
    d = np.load(npz_path, allow_pickle=True)
    names = d["names"]
    params = d["params"]
    m_nrsur = d["nrsur_joint_mm"]
    m_base = d["base_joint_mm"]
    m_ft = d["ft_joint_mm"]
    thresh = 1e-3

    gt1 = m_nrsur > thresh
    gt2 = m_base > thresh
    gt3 = m_ft > thresh
    tracked_mask = gt1 | gt2 | gt3
    tracked_idx = np.where(tracked_mask)[0]

    # Classify each tracked waveform into 5 mutually exclusive trajectory groups
    categories = {}
    for i in tracked_idx:
        if gt1[i] and not gt3[i]:
            cat = "nrsur_fixed"          # Started >1e-3, FT brought <=1e-3
        elif gt1[i] and m_ft[i] < m_nrsur[i]:
            cat = "nrsur_improved"       # Started >1e-3, FT improved but still >1e-3
        elif gt1[i]:
            cat = "nrsur_worsened"       # Started >1e-3, FT worsened
        elif gt2[i]:
            cat = "entered_irmae"        # Started <=1e-3, entered >1e-3 at IRMAE pre-FT
        else:
            cat = "entered_ft_only"      # Started <=1e-3, entered >1e-3 only at FT
        categories[i] = cat

    cat_order = [
        "nrsur_fixed",
        "nrsur_improved",
        "nrsur_worsened",
        "entered_irmae",
        "entered_ft_only",
    ]
    cat_meta = {
        "nrsur_fixed":     ("NRSur >1e-3 → FT ≤1e-3 (recovered)",       "#2ca02c", "-",  1.6, 0.78),
        "nrsur_improved":  ("NRSur >1e-3 → improved, still >1e-3",      "#1f77b4", "-",  1.5, 0.72),
        "nrsur_worsened":  ("NRSur >1e-3 → worsened in FT",             "#d62728", "-",  2.0, 0.90),
        "entered_irmae":   ("Entered >1e-3 at IRMAE pre-FT",            "#ff7f0e", "-",  2.0, 0.92),
        "entered_ft_only": ("Entered >1e-3 only at FT",                 "#9467bd", "-",  2.0, 0.92),
    }

    # Save CSV sorted by NRSur mismatch descending
    csv_path = os.path.join(REPO_ROOT, "runs/track_gt1e-3_evolution.csv")
    sorted_tracked = tracked_idx[np.argsort(m_nrsur[tracked_idx])[::-1]]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "name", "category", "q", "chi1_mag", "chi2_mag",
            "nrsur_mm", "irmae_base_mm", "ft_mm", "ratio_ft_over_nrsur",
        ])
        for i in sorted_tracked:
            c1 = float(np.linalg.norm(params[i, 1:4]))
            c2 = float(np.linalg.norm(params[i, 4:7]))
            w.writerow([
                str(names[i]), categories[i], f"{params[i, 0]:.4f}", f"{c1:.4f}", f"{c2:.4f}",
                f"{m_nrsur[i]:.6e}", f"{m_base[i]:.6e}", f"{m_ft[i]:.6e}", f"{m_ft[i] / m_nrsur[i]:.4f}",
            ])
    print(f"Saved CSV ({len(sorted_tracked)} waveforms): {csv_path}")

    # Build 2-panel trajectory figure:
    #   Left:  Green + Blue (NRSur >1e-3 that improved in FT)
    #   Right: Red + Orange + Purple (worsened or entered >1e-3)
    fig, (ax_imp, ax_reg) = plt.subplots(
        1, 2, figsize=(15.5, 6.8), sharey=True, gridspec_kw={"wspace": 0.16},
    )

    xs = np.array([0, 1, 2], dtype=float)
    stage_labels = [
        f"NRSur7dq4v2\n(>1e-3: {int(gt1.sum())}/95)",
        f"IRMAE Mappers (pre-FT)\n(>1e-3: {int(gt2.sum())}/95)",
        f"2irmae_sxs_finetune\n(>1e-3: {int(gt3.sum())}/95)",
    ]

    panels = [
        (ax_imp, ["nrsur_fixed", "nrsur_improved"], "Improved in Fine-Tuning (n = 33)"),
        (ax_reg, ["nrsur_worsened", "entered_irmae", "entered_ft_only"], "Worsened or Entered >1e-3 (n = 14)"),
    ]

    for ax, cats, title in panels:
        ax.axhline(thresh, color="#111111", linestyle="--", linewidth=1.6, zorder=1)
        for cat in cats:
            label, color, ls, lw, alpha = cat_meta[cat]
            idxs = [i for i in tracked_idx if categories[i] == cat]
            for k, i in enumerate(idxs):
                ys = [m_nrsur[i], m_base[i], m_ft[i]]
                ax.plot(
                    xs, ys, color=color, linestyle=ls, linewidth=lw, alpha=alpha,
                    marker="o", markersize=4.8,
                    label=f"{label} (n={len(idxs)})" if k == 0 else None,
                    zorder=3,
                )

        ax.set_yscale("log")
        ax.set_xlim(-0.22, 2.22)
        ax.set_ylim(1.5e-5, 8.0e-2)
        ax.set_xticks(xs)
        ax.set_xticklabels(stage_labels, fontsize=10.2, fontweight="bold")
        ax.set_title(title, fontsize=12.0, fontweight="bold", pad=8)
        ax.grid(True, which="both", axis="y", alpha=0.25)
        ax.legend(loc="lower left", fontsize=9.0, framealpha=0.94)

    ax_imp.set_ylabel("Joint Waveform Mismatch  (1 - Overlap)", fontsize=11.5)
    fig.suptitle(
        f"Mismatch Evolution of All {len(tracked_idx)} Tracked Waveforms (>1e-3 in at least one stage)",
        fontsize=13.0, fontweight="bold", y=0.98,
    )

    out_png = os.path.join(REPO_ROOT, "runs/track_gt1e-3_evolution.png")
    out_pdf = os.path.join(REPO_ROOT, "runs/track_gt1e-3_evolution.pdf")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plots:\n  {out_png}\n  {out_pdf}")


if __name__ == "__main__":
    main()
