"""Compare SXS_prec holdout test-set (N=95) mismatch distributions with:
  - Smooth Planck tapering (500 M fade-in at start, 20 M fade-out at end)
  - White-noise overlap optimized over time shift (Delta t) and phase shift (Delta phi)

Models:
  1. NRSur7dq4v2 (gwsurrogate, f_low=0, ellMax=2)
  2. IRMAE Mappers (pre-FT): mapper_amp_irmae_amp_mapper_best.pt + mapper_phase_irmae_phase_mapper_best.pt
  3. 2irmae_sxs_finetune:    2irmae_sxs_finetune_amp_best.pt + 2irmae_sxs_finetune_phase_best.pt

Outputs:
  - runs/compare_sxs_prec_test_counts_18bins_aligned.png
  - runs/compare_sxs_prec_test_counts_18bins_aligned.pdf
  - runs/compare_sxs_prec_test_mismatches_aligned.npz
"""

import os
import sys
import h5py
import numpy as np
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

from finetune_sxs import (
    load_sxs_dataset,
    load_resfull_checkpoint,
    build_resfull_from_ckpt,
    predict_resfull,
    compute_stats,
    format_stats_table,
)


def planck_taper_window(times: np.ndarray, t_start_width: float = 500.0, t_end_width: float = 20.0) -> np.ndarray:
    """Smooth Planck window (McKechan+ 2010): 0->1 over start width, 1->0 over end width."""
    w = np.ones_like(times, dtype=np.float64)
    t0, t1 = float(times[0]), float(times[-1])

    # Start fade-in: [t0, t0 + t_start_width]
    t_a = t0 + t_start_width
    m_start = (times > t0) & (times < t_a)
    w[times <= t0] = 0.0
    if np.any(m_start):
        ts = times[m_start]
        z = t_start_width / (ts - t0) + t_start_width / (ts - t_a)
        w[m_start] = 1.0 / (np.exp(np.clip(z, -700.0, 700.0)) + 1.0)

    # End fade-out: [t1 - t_end_width, t1]
    t_b = t1 - t_end_width
    m_end = (times > t_b) & (times < t1)
    w[times >= t1] = 0.0
    if np.any(m_end):
        te = times[m_end]
        z = -t_end_width / (te - t_b) - t_end_width / (te - t1)
        w[m_end] = 1.0 / (np.exp(np.clip(z, -700.0, 700.0)) + 1.0)

    return w


def aligned_tapered_mismatch(h1: np.ndarray, h2: np.ndarray, window: np.ndarray, n_pad: int = 16384) -> np.ndarray:
    """Compute white-noise mismatch optimized over continuous Delta t and Delta phi.

    h1, h2: complex128 arrays of shape (N, L)
    window: float64 array of shape (L,)
    """
    n_wf, L = h1.shape
    w1 = h1 * window[None, :]
    w2 = h2 * window[None, :]

    # Zero-pad to n_pad for circular-free linear correlation & high lag resolution
    f1 = np.fft.fft(w1, n=n_pad, axis=-1)
    f2 = np.fft.fft(w2, n=n_pad, axis=-1)

    norm1 = np.sqrt(np.sum(np.abs(f1) ** 2, axis=-1))
    norm2 = np.sqrt(np.sum(np.abs(f2) ** 2, axis=-1))
    denom = np.maximum(norm1 * norm2, 1e-30)

    # Complex cross-correlation via IFFT; |corr| analytically maximizes over Delta phi
    corr = np.abs(np.fft.ifft(f1 * np.conj(f2), axis=-1)) * n_pad / denom[:, None]

    # Sub-sample quadratic interpolation around discrete peak for continuous Delta t
    peak_idx = np.argmax(corr, axis=-1)
    best_overlap = np.empty(n_wf, dtype=np.float64)
    for i in range(n_wf):
        k = int(peak_idx[i])
        y0 = corr[i, (k - 1) % n_pad]
        y1 = corr[i, k]
        y2 = corr[i, (k + 1) % n_pad]
        denom_q = (y0 - 2.0 * y1 + y2)
        if denom_q < -1e-18:
            delta = 0.5 * (y0 - y2) / denom_q
            delta = np.clip(delta, -0.5, 0.5)
            y_peak = y1 - 0.25 * (y0 - y2) * delta
        else:
            y_peak = y1
        best_overlap[i] = min(max(y_peak, 0.0), 1.0)

    return np.clip(1.0 - best_overlap, 0.0, 1.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sxs_path = os.path.join(REPO_ROOT, "datasets/sxs_dataset_prec.h5")
    base_amp_ckpt = os.path.join(REPO_ROOT, "model_weights/mapper_amp_irmae_amp_mapper_best.pt")
    base_ph_ckpt = os.path.join(REPO_ROOT, "model_weights/mapper_phase_irmae_phase_mapper_best.pt")
    ft_amp_ckpt = os.path.join(REPO_ROOT, "model_weights/2irmae_sxs_finetune_amp_best.pt")
    ft_ph_ckpt = os.path.join(REPO_ROOT, "model_weights/2irmae_sxs_finetune_phase_best.pt")

    data = load_sxs_dataset(sxs_path, apply_filter=True)
    with h5py.File(sxs_path, "r") as f:
        times = f["Times"][:].astype(np.float64)

    ft_amp_raw = torch.load(ft_amp_ckpt, map_location="cpu", weights_only=False)
    te_idx = np.asarray(ft_amp_raw["test_indices"], dtype=np.int64)
    n_test = len(te_idx)

    params_te = data["params_np"][te_idx]
    names_te = data["names"][te_idx]
    h_true_te = data["h_true"][te_idx].numpy().astype(np.complex128)

    window = planck_taper_window(times, t_start_width=500.0, t_end_width=20.0)

    # 1. NRSur7dq4v2
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4v2")
    h_nrsur_te = np.empty((n_test, len(times)), dtype=np.complex128)
    for k in range(n_test):
        q = float(params_te[k, 0])
        chi1 = params_te[k, 1:4]
        chi2 = params_te[k, 4:7]
        _, h_dict, _ = sur(q, chi1, chi2, times=times, f_low=0, ellMax=2)
        h_nrsur_te[k] = h_dict[(2, 2)].astype(np.complex128)

    # 2. Helper for IRMAE mappers
    def predict_complex(amp_path: str, ph_path: str) -> np.ndarray:
        amp_ckpt = load_resfull_checkpoint(amp_path, "irmae", "amplitude")
        ph_ckpt = load_resfull_checkpoint(ph_path, "irmae", "phase")
        amp_model, amp_dtype = build_resfull_from_ckpt(amp_ckpt, device, trainable_decoder=False)
        ph_model, ph_dtype = build_resfull_from_ckpt(ph_ckpt, device, trainable_decoder=False)

        x_amp = torch.from_numpy((params_te - np.asarray(amp_ckpt["p_mu"], dtype=np.float64)) / np.asarray(amp_ckpt["p_sd"], dtype=np.float64)).to(torch.float64)
        x_ph = torch.from_numpy((params_te - np.asarray(ph_ckpt["p_mu"], dtype=np.float64)) / np.asarray(ph_ckpt["p_sd"], dtype=np.float64)).to(torch.float64)

        pred_amp = torch.clamp(predict_resfull(amp_model, x_amp, 128, device, amp_dtype), min=0.0).numpy()
        pred_ph_raw = predict_resfull(ph_model, x_ph, 128, device, ph_dtype)
        mu_ph_t = torch.from_numpy(np.asarray(ph_ckpt["mu_ph"], dtype=np.float64))
        sd_ph_t = torch.from_numpy(np.asarray(ph_ckpt["sd_ph"], dtype=np.float64))
        pred_ph = pred_ph_raw * sd_ph_t.view(1, -1) + mu_ph_t.view(1, -1)
        pred_ph = torch.cat([torch.zeros_like(pred_ph[:, :1]), pred_ph[:, 1:]], dim=-1).numpy()
        return (pred_amp * np.exp(-1j * pred_ph)).astype(np.complex128)

    h_base_te = predict_complex(base_amp_ckpt, base_ph_ckpt)
    h_ft_te = predict_complex(ft_amp_ckpt, ft_ph_ckpt)

    # Compute Planck-tapered, (Delta t, Delta phi)-optimized mismatches
    nrsur_mm = aligned_tapered_mismatch(h_true_te, h_nrsur_te, window)
    base_mm = aligned_tapered_mismatch(h_true_te, h_base_te, window)
    ft_mm = aligned_tapered_mismatch(h_true_te, h_ft_te, window)

    st_nrsur = compute_stats(nrsur_mm)
    st_base = compute_stats(base_mm)
    st_ft = compute_stats(ft_mm)

    print(f"\n=== SXS_prec Test Set — Planck-Tapered + (Δt, Δφ)-Aligned Mismatch (N = {n_test}) ===")
    print(format_stats_table([
        ("NRSur7dq4v2", st_nrsur),
        ("IRMAE Base", st_base),
        ("2IRMAE SXS-FT", st_ft),
    ]))

    out_npz = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_mismatches_aligned.npz")
    np.savez(
        out_npz,
        test_indices=te_idx,
        names=names_te,
        params=params_te,
        nrsur_aligned_mm=nrsur_mm,
        base_aligned_mm=base_mm,
        ft_aligned_mm=ft_mm,
    )

    # Plot 18-bin count histogram matching compare_sxs_prec_test_counts_18bins.png
    eps_floor = 1e-8
    all_mm = np.concatenate([nrsur_mm, base_mm, ft_mm])
    log_min = np.floor(np.log10(np.maximum(all_mm.min(), eps_floor)) * 2.0) / 2.0 - 0.1
    log_max = np.ceil(np.log10(np.maximum(all_mm.max(), eps_floor)) * 2.0) / 2.0 + 0.1
    n_bins = 18
    bins = np.logspace(log_min, log_max, n_bins + 1)

    series = [
        ("NRSur7dq4v2",            nrsur_mm, st_nrsur, "#1f77b4", "-"),
        ("IRMAE Mappers (pre-FT)", base_mm,  st_base,  "#ff7f0e", "--"),
        ("2irmae_sxs_finetune",    ft_mm,    st_ft,    "#2ca02c", "-."),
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
            linewidth=2.2, color=color, linestyle=ls,
            label=(
                f"{label}  "
                f"(med={st['Median']:.2e}, mean={st['Mean']:.2e}, "
                f"p95={st['p95']:.2e}, max={st['Max']:.2e})"
            ),
        )
        ax_hist.axvline(st["Median"], color=color, linestyle=":", linewidth=1.8, alpha=0.9)

    ax_hist.set_xscale("log")
    ax_hist.set_ylim(0, max_count * 1.35)
    ax_hist.set_xlabel(r"Aligned & Tapered Waveform Mismatch  ($1 - \max_{\Delta t, \Delta\phi}\mathcal{O}$)", fontsize=11.5)
    ax_hist.set_ylabel("Count (number of waveforms)", fontsize=11.5)
    ax_hist.set_title(
        f"SXS_prec Holdout Test Set (N = {n_test}) — Planck-Tapered + (Δt, Δφ)-Aligned Mismatch (18 log bins)\n"
        "500 M fade-in, 20 M fade-out  |  Dotted vertical lines mark each model's median",
        fontsize=12.0, fontweight="bold",
    )
    ax_hist.grid(True, which="both", alpha=0.25)
    ax_hist.legend(loc="upper left", fontsize=9.2, framealpha=0.92)

    ax_tbl.axis("off")
    col_labels = ["Model", "Min", "Median", "Mean", "p90", "p95", "p99", "Max", "< 1e-4", "< 1e-3", "< 1e-2"]
    cell_text = [
        [
            label,
            f"{st['Min']:.2e}", f"{st['Median']:.2e}", f"{st['Mean']:.2e}",
            f"{st['p90']:.2e}", f"{st['p95']:.2e}", f"{st['p99']:.2e}",
            f"{st['Max']:.2e}", f"{st['< 1e-4']:.1f}%", f"{st['< 1e-3']:.1f}%", f"{st['< 1e-2']:.1f}%",
        ]
        for label, _, st, _, _ in series
    ]
    col_widths = [0.22] + [0.078] * 10
    tbl = ax_tbl.table(
        cellText=cell_text, colLabels=col_labels, colWidths=col_widths,
        loc="center", cellLoc="center",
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
    out_png = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_counts_18bins_aligned.png")
    out_pdf = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_counts_18bins_aligned.pdf")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved:\n  {out_png}\n  {out_pdf}\n  {out_npz}")


if __name__ == "__main__":
    main()
