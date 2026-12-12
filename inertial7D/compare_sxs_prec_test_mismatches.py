"""Compare SXS_prec holdout test-set (N=95) mismatch distributions for:
  1. NRSur7dq4v2 (gwsurrogate, f_low=0, ellMax=2)
  2. Pre-finetune IRMAE mappers:
     mapper_amp_irmae_amp_mapper_best.pt + mapper_phase_irmae_phase_mapper_best.pt
  3. SXS-finetuned IRMAE mappers:
     2irmae_sxs_finetune_amp_best.pt + 2irmae_sxs_finetune_phase_best.pt

Outputs:
  - runs/compare_sxs_prec_test_counts.png
  - runs/compare_sxs_prec_test_counts.pdf
  - runs/compare_sxs_prec_test_mismatches.npz
"""

import os
import sys
import numpy as np
import h5py
import torch
import gwsurrogate

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from utils_mlp import TasosOverlapTorch, wave_to_phase
from finetune_sxs import (
    load_sxs_dataset,
    load_resfull_checkpoint,
    build_resfull_from_ckpt,
    predict_resfull,
    compute_mismatches,
    compute_stats,
    format_stats_table,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sxs_path = os.path.join(REPO_ROOT, "datasets/sxs_dataset_prec.h5")
    base_amp_ckpt = os.path.join(REPO_ROOT, "model_weights/mapper_amp_irmae_amp_mapper_best.pt")
    base_ph_ckpt = os.path.join(REPO_ROOT, "model_weights/mapper_phase_irmae_phase_mapper_best.pt")
    ft_amp_ckpt = os.path.join(REPO_ROOT, "model_weights/2irmae_sxs_finetune_amp_best.pt")
    ft_ph_ckpt = os.path.join(REPO_ROOT, "model_weights/2irmae_sxs_finetune_phase_best.pt")
    ref_npz_path = os.path.join(REPO_ROOT, "runs/2irmae_sxs_finetune_mismatches.npz")

    # 1. Load SXS dataset and holdout test indices
    data = load_sxs_dataset(sxs_path, apply_filter=True)
    with h5py.File(sxs_path, "r") as f:
        times = f["Times"][:].astype(np.float64)

    ft_amp_raw = torch.load(ft_amp_ckpt, map_location="cpu", weights_only=False)
    te_idx = np.asarray(ft_amp_raw["test_indices"], dtype=np.int64)
    n_test = len(te_idx)
    print(f"Using SXS_prec holdout test split: N_test = {n_test} (of {data['n_samples']})")

    params_te = data["params_np"][te_idx]
    names_te = data["names"][te_idx]
    ampl_te = data["ampl_t"][te_idx]
    phase_te = data["phase_t"][te_idx]
    h_true_te = data["h_true"][te_idx]

    # 2. Evaluate NRSur7dq4v2 on test waveforms
    print("\nEvaluating NRSur7dq4v2 on test set...")
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4v2")
    nrsur_waves = np.empty((n_test, len(times)), dtype=np.complex128)
    for k in range(n_test):
        q = float(params_te[k, 0])
        chi1 = params_te[k, 1:4]
        chi2 = params_te[k, 4:7]
        _, h_dict, _ = sur(q, chi1, chi2, times=times, f_low=0, ellMax=2)
        nrsur_waves[k] = h_dict[(2, 2)].astype(np.complex128)

    h_nrsur_te = torch.from_numpy(nrsur_waves).to(torch.complex128)
    # Match finetune_sxs.py initial-phase convention: arg(h(t_0)) = 0
    h_nrsur_te = h_nrsur_te * torch.exp(-1j * torch.angle(h_nrsur_te[:, :1]))
    nrsur_amp_te = torch.abs(h_nrsur_te).to(torch.float64)
    nrsur_ph_te = torch.from_numpy(wave_to_phase(nrsur_waves).astype(np.float64))

    nrsur_mm = compute_mismatches(
        nrsur_amp_te, nrsur_ph_te, ampl_te, phase_te, h_true_te,
        batch_size=128, overlap_eps=1e-12, device=device,
    )

    # Helper to evaluate (amp_ckpt, phase_ckpt) pair
    def eval_pair(amp_path: str, ph_path: str, label: str) -> dict[str, np.ndarray]:
        amp_ckpt = load_resfull_checkpoint(amp_path, "irmae", "amplitude")
        ph_ckpt = load_resfull_checkpoint(ph_path, "irmae", "phase")
        amp_model, amp_dtype = build_resfull_from_ckpt(amp_ckpt, device, trainable_decoder=False)
        ph_model, ph_dtype = build_resfull_from_ckpt(ph_ckpt, device, trainable_decoder=False)

        x_amp = torch.from_numpy((params_te - np.asarray(amp_ckpt["p_mu"], dtype=np.float64)) / np.asarray(amp_ckpt["p_sd"], dtype=np.float64)).to(torch.float64)
        x_ph = torch.from_numpy((params_te - np.asarray(ph_ckpt["p_mu"], dtype=np.float64)) / np.asarray(ph_ckpt["p_sd"], dtype=np.float64)).to(torch.float64)

        pred_amp = predict_resfull(amp_model, x_amp, 128, device, amp_dtype)
        pred_ph_raw = predict_resfull(ph_model, x_ph, 128, device, ph_dtype)
        mu_ph_t = torch.from_numpy(np.asarray(ph_ckpt["mu_ph"], dtype=np.float64))
        sd_ph_t = torch.from_numpy(np.asarray(ph_ckpt["sd_ph"], dtype=np.float64))
        pred_ph = pred_ph_raw * sd_ph_t.view(1, -1) + mu_ph_t.view(1, -1)
        pred_ph = torch.cat([torch.zeros_like(pred_ph[:, :1]), pred_ph[:, 1:]], dim=-1)

        mm = compute_mismatches(
            pred_amp, pred_ph, ampl_te, phase_te, h_true_te,
            batch_size=128, overlap_eps=1e-12, device=device,
        )
        print(f"Evaluated {label}.")
        return mm

    base_mm = eval_pair(base_amp_ckpt, base_ph_ckpt, "Pre-finetune IRMAE Mappers")
    ft_mm = eval_pair(ft_amp_ckpt, ft_ph_ckpt, "2irmae_sxs_finetune")

    # Cross-check against saved runs/2irmae_sxs_finetune_mismatches.npz
    if os.path.exists(ref_npz_path):
        ref = np.load(ref_npz_path, allow_pickle=True)
        diff_base = float(np.max(np.abs(base_mm["joint"] - ref["test_baseline_joint_mm"])))
        diff_ft = float(np.max(np.abs(ft_mm["joint"] - ref["test_ft_joint_mm"])))
        print(f"Verification vs saved npz: max|base diff|={diff_base:.3e}, max|ft diff|={diff_ft:.3e}")

    # 3. Print stats table
    st_nrsur = compute_stats(nrsur_mm["joint"])
    st_base = compute_stats(base_mm["joint"])
    st_ft = compute_stats(ft_mm["joint"])

    print(f"\n=== SXS_prec Holdout Test Set Joint Mismatch Comparison (N = {n_test}) ===")
    print(format_stats_table([
        ("NRSur7dq4v2", st_nrsur),
        ("IRMAE Base", st_base),
        ("2IRMAE SXS-FT", st_ft),
    ]))

    # 4. Save NPZ
    out_npz = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_mismatches.npz")
    np.savez(
        out_npz,
        test_indices=te_idx,
        names=names_te,
        params=params_te,
        nrsur_joint_mm=nrsur_mm["joint"],
        nrsur_amp_mm=nrsur_mm["amp"],
        nrsur_phase_mm=nrsur_mm["phase"],
        base_joint_mm=base_mm["joint"],
        base_amp_mm=base_mm["amp"],
        base_phase_mm=base_mm["phase"],
        ft_joint_mm=ft_mm["joint"],
        ft_amp_mm=ft_mm["amp"],
        ft_phase_mm=ft_mm["phase"],
    )
    print(f"\nSaved mismatches to: {out_npz}")

    # 5. Plot count histograms with summary statistics
    eps_floor = 1e-8
    all_mm = np.concatenate([nrsur_mm["joint"], base_mm["joint"], ft_mm["joint"]])
    log_min = np.floor(np.log10(np.maximum(all_mm.min(), eps_floor)) * 2.0) / 2.0 - 0.1
    log_max = np.ceil(np.log10(np.maximum(all_mm.max(), eps_floor)) * 2.0) / 2.0 + 0.1
    bins = np.logspace(log_min, log_max, 30)

    series = [
        (
            "NRSur7dq4v2",
            nrsur_mm["joint"],
            st_nrsur,
            "#1f77b4",
            "-",
        ),
        (
            "IRMAE Mappers (pre-FT)",
            base_mm["joint"],
            st_base,
            "#ff7f0e",
            "--",
        ),
        (
            "2irmae_sxs_finetune",
            ft_mm["joint"],
            st_ft,
            "#2ca02c",
            "-.",
        ),
    ]

    fig, (ax_hist, ax_tbl) = plt.subplots(
        2, 1, figsize=(10.5, 7.6), gridspec_kw={"height_ratios": [3.4, 1.15]},
    )

    max_count = 0
    for label, vals, st, color, ls in series:
        clipped = np.clip(vals, 10 ** log_min, None)
        counts, _, _ = ax_hist.hist(
            clipped, bins=bins, density=False, histtype="stepfilled",
            alpha=0.20, color=color,
        )
        max_count = max(max_count, int(counts.max()))
        ax_hist.hist(
            clipped, bins=bins, density=False, histtype="step",
            linewidth=2.0, color=color, linestyle=ls,
            label=(
                f"{label}  "
                f"(med={st['Median']:.2e}, mean={st['Mean']:.2e}, "
                f"p95={st['p95']:.2e}, max={st['Max']:.2e})"
            ),
        )
        ax_hist.axvline(st["Median"], color=color, linestyle=":", linewidth=1.8, alpha=0.9)

    ax_hist.set_xscale("log")
    ax_hist.set_ylim(0, max_count * 1.35)
    ax_hist.set_xlabel("Waveform Mismatch  (1 - Overlap)", fontsize=11.5)
    ax_hist.set_ylabel("Count (number of waveforms)", fontsize=11.5)
    ax_hist.set_title(
        f"SXS_prec Holdout Test Set Mismatch Distribution (N = {n_test}) — Counts\n"
        "Dotted vertical lines mark each model's median",
        fontsize=12.5, fontweight="bold",
    )
    ax_hist.grid(True, which="both", alpha=0.25)
    ax_hist.legend(loc="upper left", fontsize=9.2, framealpha=0.92)

    # Bottom summary statistics table
    ax_tbl.axis("off")
    col_labels = ["Model", "Min", "Median", "Mean", "p90", "p95", "p99", "Max", "< 1e-4", "< 1e-3", "< 1e-2"]
    cell_text = []
    for label, _, st, _, _ in series:
        cell_text.append([
            label,
            f"{st['Min']:.2e}",
            f"{st['Median']:.2e}",
            f"{st['Mean']:.2e}",
            f"{st['p90']:.2e}",
            f"{st['p95']:.2e}",
            f"{st['p99']:.2e}",
            f"{st['Max']:.2e}",
            f"{st['< 1e-4']:.1f}%",
            f"{st['< 1e-3']:.1f}%",
            f"{st['< 1e-2']:.1f}%",
        ])

    col_widths = [0.22] + [0.078] * 10
    tbl = ax_tbl.table(
        cellText=cell_text,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0)
    tbl.scale(1.0, 1.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#e9eef5")
            cell.set_text_props(weight="bold")
        elif c == 0:
            cell.set_text_props(weight="bold", color=series[r - 1][3])

    plt.tight_layout()
    out_png = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_counts.png")
    out_pdf = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_counts.pdf")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plots to:\n  {out_png}\n  {out_pdf}")


if __name__ == "__main__":
    main()
