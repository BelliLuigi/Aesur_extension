#!/usr/bin/env python3
"""
Generate a 2-panel slide figure matching Panels A and C of
runs/full_orbital_eval/full_orbital_mismatch_and_ablation.{png,pdf}:
  - Left  (A): Full pipeline reconstruction inertial (2,2) mismatch (N=10,240)
  - Right (B): Isolated single-model error (other 2 ingredients set to GT)

Saves PDF and PNG into figs/full_orbital_mismatch_2panel.{pdf,png}.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
DATA_NPZ = os.path.join(REPO_ROOT, "runs", "full_orbital_eval", "full_orbital_eval_data.npz")
OUT_DIR = os.path.join(SCRIPT_DIR, "figs")
OUT_STEM = "full_orbital_mismatch_2panel"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    d = np.load(DATA_NPZ)
    n_test = len(d["idx_test"])
    mm_full_raw = d["full"]
    mm_only_coo = d["only_coo"]
    mm_only_q = d["only_q"]
    mm_only_orb = d["only_orb"]

    floor = 1e-10
    mx = max(float(np.max(a)) for a in (mm_full_raw, mm_only_coo, mm_only_q, mm_only_orb))
    xmax = max(float(10.0 ** np.ceil(np.log10(max(mx, 1e-4)))), 1e-4)
    bins = np.logspace(np.log10(floor), np.log10(xmax), 85)

    c_full = "#111827"
    c_coo = "#ea580c"
    c_q = "#16a34a"
    c_orb = "#2563eb"

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Full pipeline histogram
    ax = axes[0]
    med_f = float(np.median(mm_full_raw))
    p95_f = float(np.percentile(mm_full_raw, 95))
    p99_f = float(np.percentile(mm_full_raw, 99))
    max_f = float(np.max(mm_full_raw))
    ax.hist(np.clip(mm_full_raw, floor, xmax), bins=bins, color="#1f2937", alpha=0.78, edgecolor="white", lw=0.35)
    ax.axvline(med_f, color="#059669", ls="--", lw=1.6, label=f"Median: {med_f:.2e}")
    ax.axvline(p95_f, color="#d97706", ls="--", lw=1.4, label=f"P95: {p95_f:.2e}")
    ax.axvline(p99_f, color="#dc2626", ls="--", lw=1.6, label=f"P99: {p99_f:.2e}")
    ax.axvline(max_f, color="#6b7280", ls=":", lw=1.2, label=f"Max: {max_f:.2e}")
    ax.set_xscale("log")
    ax.set_xlim(1e-9, xmax)
    ax.set_xlabel("Inertial (2,2) Mismatch", fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.set_title(
        f"A. Full Pipeline Reconstruction (N={n_test:,})\nCOOAE_3 + quat_cooae + orbphase_irmae",
        fontweight="bold",
    )
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True, loc="upper left")

    # Panel B: Isolated single-model error (other 2 ingredients set to GT)
    ax = axes[1]
    iso_specs = [
        (mm_full_raw, "Full (all 3 pred)", c_full, 2.0, "--"),
        (mm_only_coo, "Only COOAE_3 pred", c_coo, 1.8, "-"),
        (mm_only_q, "Only quat_cooae pred", c_q, 1.8, "-"),
        (mm_only_orb, "Only orbphase_irmae pred", c_orb, 1.8, "-"),
    ]
    for arr, label, col, lw, ls in iso_specs:
        med = float(np.median(arr))
        p99 = float(np.percentile(arr, 99))
        ax.hist(
            np.clip(arr, floor, xmax),
            bins=bins,
            histtype="step",
            color=col,
            lw=lw,
            ls=ls,
            label=f"{label} (med {med:.2e}, p99 {p99:.2e})",
        )
        ax.axvline(max(med, floor), color=col, ls=":", lw=1.0, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(1e-10, xmax)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.34)
    ax.set_xlabel("Inertial (2,2) Mismatch", fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.set_title(
        "B. Isolated Single-Model Error\n(Other 2 ingredients set to GT)",
        fontweight="bold",
    )
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=8.1, frameon=True, loc="upper left")

    fig.suptitle(
        "Orbital (Inertial 2,2) Reconstruction Mismatch — NRSur7dq4v2 Test Set",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    png_path = os.path.join(OUT_DIR, f"{OUT_STEM}.png")
    pdf_path = os.path.join(OUT_DIR, f"{OUT_STEM}.pdf")
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
