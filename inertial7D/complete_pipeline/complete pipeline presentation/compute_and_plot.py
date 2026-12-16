#!/usr/bin/env python3
"""Compute exact joint test mismatches for Stages 1 & 2, verify against saved NPZs,
and generate Jacquenetta-styled count histogram plots for all 3 pipeline stages."""

import os
import sys
import h5py
import numpy as np
import torch
from torch.utils.data import random_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

REPO_ROOT = "/home/wiz/Aesur_ext"
PIPELINE_DIR = os.path.join(REPO_ROOT, "inertial7D", "complete_pipeline")
OUT_DIR = os.path.join(PIPELINE_DIR, "complete pipeline presentation")
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, PIPELINE_DIR)
from models_mlp import LinearMatrices, NarrowDecoder, NarrowEncoder, ResFull, irmae
from utils_inertial7d import TasosOverlapTorch, wave_to_phase

# Jacquenetta theme palette
JQ_DARK = "#121212"
JQ_GRAY = "#757575"
JQ_BLUE = "#4A90E2"
JQ_BLUE_DARK = "#2B6CB0"
JQ_ORANGE = "#E67E22"
JQ_GREEN = "#27AE60"
JQ_RED = "#C0392B"
JQ_LIGHT = "#F4F6F8"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
    "axes.edgecolor": JQ_DARK,
    "axes.linewidth": 0.9,
    "axes.labelcolor": JQ_DARK,
    "xtick.color": JQ_DARK,
    "ytick.color": JQ_DARK,
    "text.color": JQ_DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#D9D9D9",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
})


def compute_joint_stage1_and_stage2():
    cache_path = os.path.join(OUT_DIR, "computed_test_mismatches.npz")
    if os.path.exists(cache_path):
        print(f"Loading cached mismatches from {cache_path}")
        return dict(np.load(cache_path, allow_pickle=True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on device={device} (float64)...")
    torch.set_default_dtype(torch.float64)

    # Load NRSur7dq4v2 split indices (exact seed=42 80/10/10)
    h5_path = os.path.join(REPO_ROOT, "datasets", "NRSur7dq4v2_dataset.hdf")
    with h5py.File(h5_path, "r") as f:
        n_base, sample_len = f["Waveforms"].shape
        gen = torch.Generator().manual_seed(42)
        tr_sub, va_sub, te_sub = random_split(np.arange(n_base), [0.8, 0.1, 0.1], generator=gen)
        h5_train = np.array(tr_sub.indices)
        h5_val = np.array(va_sub.indices)
        h5_test = np.array(te_sub.indices)

        params_all = f["Parameters"][:].astype(np.float64)
        q_all = params_all[:, 0]
        q_mask = (q_all >= 1.0) & (q_all <= 3.5)
        h5_train_qr = h5_train[q_mask[h5_train]]
        h5_val_qr = h5_val[q_mask[h5_val]]
        h5_test_qr = h5_test[q_mask[h5_test]]

        print(f"NRSur full: train={len(h5_train)}, val={len(h5_val)}, test={len(h5_test)}")
        print(f"NRSur QR [1,3.5]: train={len(h5_train_qr)}, val={len(h5_val_qr)}, test={len(h5_test_qr)}")

        # Load test waveforms in sorted order for fast HDF5 reading, then restore order
        sort_order = np.argsort(h5_test)
        inv_order = np.argsort(sort_order)
        wf_test_sorted = f["Waveforms"][h5_test[sort_order]]
        wf_test = wf_test_sorted[inv_order]
        params_test = params_all[h5_test]

    amp_test = np.abs(wf_test).astype(np.float64)
    ph_test = wave_to_phase(wf_test).astype(np.float64)

    # --- Stage 1: Unrestricted IRMAE (N=10,240) ---
    ck_s1_amp = torch.load(
        os.path.join(REPO_ROOT, "model_weights", "irmAE_amp_l1mm_definitive_amp_irmae_best.pt"),
        map_location=device, weights_only=False,
    )
    ck_s1_ph = torch.load(
        os.path.join(REPO_ROOT, "model_weights", "irmAE_phase_l1mm_definitive_phase_irmae_best.pt"),
        map_location=device, weights_only=False,
    )
    norm_s1_ph = np.load(os.path.join(REPO_ROOT, ck_s1_ph["norm_path"]))
    mu_ph = norm_s1_ph["mu_ph"].astype(np.float64)
    sd_ph = norm_s1_ph["sd_ph"].astype(np.float64)

    ae_amp = irmae(
        NarrowEncoder(sample_len, int(ck_s1_amp["latent_dim"]), n=int(ck_s1_amp["ae_neurons"])),
        LinearMatrices(int(ck_s1_amp["latent_dim"]), int(ck_s1_amp["lm_layers"])),
        NarrowDecoder(sample_len, int(ck_s1_amp["latent_dim"]), n=int(ck_s1_amp["ae_neurons"])),
    ).to(device=device, dtype=torch.float64)
    ae_amp.load_state_dict(ck_s1_amp["ae_amp"])
    ae_amp.eval()

    ae_ph = irmae(
        NarrowEncoder(sample_len, int(ck_s1_ph["latent_dim"]), n=int(ck_s1_ph["ae_neurons"])),
        LinearMatrices(int(ck_s1_ph["latent_dim"]), int(ck_s1_ph["lm_layers"])),
        NarrowDecoder(sample_len, int(ck_s1_ph["latent_dim"]), n=int(ck_s1_ph["ae_neurons"])),
    ).to(device=device, dtype=torch.float64)
    ae_ph.load_state_dict(ck_s1_ph["ae_phase"])
    ae_ph.eval()

    ph_test_norm = (ph_test - mu_ph[None, :]) / sd_ph[None, :]
    mu_ph_t = torch.from_numpy(mu_ph).to(device=device, dtype=torch.float64).view(1, -1)
    sd_ph_t = torch.from_numpy(sd_ph).to(device=device, dtype=torch.float64).view(1, -1)

    bs = 1024
    s1_amp_mm, s1_ph_mm, s1_joint_mm = [], [], []
    with torch.no_grad():
        for s in range(0, len(amp_test), bs):
            a_true = torch.from_numpy(amp_test[s:s+bs]).to(device)
            p_true = torch.from_numpy(ph_test[s:s+bs]).to(device)
            pn_in = torch.from_numpy(ph_test_norm[s:s+bs]).to(device)

            a_pred = ae_amp(a_true)
            p_pred = ae_ph(pn_in) * sd_ph_t + mu_ph_t
            p_pred = torch.cat([torch.zeros_like(p_pred[:, :1]), p_pred[:, 1:]], dim=-1)

            h_true = a_true * torch.exp(-1j * p_true)
            h_a = a_pred * torch.exp(-1j * p_true)
            h_p = a_true * torch.exp(-1j * p_pred)
            h_j = a_pred * torch.exp(-1j * p_pred)

            s1_amp_mm.append((1.0 - TasosOverlapTorch(h_true, h_a, eps=1e-30)).cpu().numpy())
            s1_ph_mm.append((1.0 - TasosOverlapTorch(h_true, h_p, eps=1e-30)).cpu().numpy())
            s1_joint_mm.append((1.0 - TasosOverlapTorch(h_true, h_j, eps=1e-30)).cpu().numpy())

    s1_amp_mm = np.concatenate(s1_amp_mm)
    s1_ph_mm = np.concatenate(s1_ph_mm)
    s1_joint_mm = np.concatenate(s1_joint_mm)

    # Cross-check against saved Stage 1 NPZs
    ref_s1_amp = np.load(os.path.join(REPO_ROOT, "runs", "irmAE_amp_l1mm_definitive_amp_mismatches.npz"))["test_amp_mm"]
    ref_s1_ph = np.load(os.path.join(REPO_ROOT, "runs", "irmAE_phase_l1mm_definitive_phase_mismatches.npz"))["test_phase_mm"]
    print(f"Stage 1 amp max|diff| vs saved NPZ:   {np.max(np.abs(s1_amp_mm - ref_s1_amp)):.3e}")
    print(f"Stage 1 phase max|diff| vs saved NPZ: {np.max(np.abs(s1_ph_mm - ref_s1_ph)):.3e}")

    # --- Stage 2: Mapper QR_pr (N=8,572, q in [1.0, 3.5]) ---
    # Notice: h5_test_qr is simply h5_test[q_test_mask] in the exact same order!
    q_test_mask = (params_test[:, 0] >= 1.0) & (params_test[:, 0] <= 3.5)
    assert np.array_equal(h5_test[q_test_mask], h5_test_qr)
    amp_test_qr = amp_test[q_test_mask]
    ph_test_qr = ph_test[q_test_mask]
    params_test_qr = params_test[q_test_mask]

    def eval_stage2(amp_ckpt_name, ph_ckpt_name):
        ck_a = torch.load(os.path.join(REPO_ROOT, "model_weights", amp_ckpt_name), map_location=device, weights_only=False)
        ck_p = torch.load(os.path.join(REPO_ROOT, "model_weights", ph_ckpt_name), map_location=device, weights_only=False)

        m_a = ResFull(
            NarrowDecoder(sample_len, int(ck_a["latent_dim"]), n=int(ck_a["ae_neurons"])),
            labels=int(ck_a["labels"]), latent_dim=int(ck_a["latent_dim"]),
            width=int(ck_a["mapper_width"]), num_layers=int(ck_a["mapper_layers"]),
        ).to(device=device, dtype=torch.float64)
        m_a.load_state_dict(ck_a["model"])
        m_a.eval()

        m_p = ResFull(
            NarrowDecoder(sample_len, int(ck_p["latent_dim"]), n=int(ck_p["ae_neurons"])),
            labels=int(ck_p["labels"]), latent_dim=int(ck_p["latent_dim"]),
            width=int(ck_p["mapper_width"]), num_layers=int(ck_p["mapper_layers"]),
        ).to(device=device, dtype=torch.float64)
        m_p.load_state_dict(ck_p["model"])
        m_p.eval()

        p_norm_a = (params_test_qr - ck_a["p_mu"]) / ck_a["p_sd"]
        p_norm_p = (params_test_qr - ck_p["p_mu"]) / ck_p["p_sd"]
        mu_p_t = torch.from_numpy(ck_p["mu_ph"]).to(device=device, dtype=torch.float64).view(1, -1)
        sd_p_t = torch.from_numpy(ck_p["sd_ph"]).to(device=device, dtype=torch.float64).view(1, -1)

        a_mms, p_mms, j_mms = [], [], []
        with torch.no_grad():
            for s in range(0, len(amp_test_qr), bs):
                xa = torch.from_numpy(p_norm_a[s:s+bs]).to(device)
                xp = torch.from_numpy(p_norm_p[s:s+bs]).to(device)
                a_true = torch.from_numpy(amp_test_qr[s:s+bs]).to(device)
                p_true = torch.from_numpy(ph_test_qr[s:s+bs]).to(device)

                a_pred = m_a(xa)
                p_pred = m_p(xp) * sd_p_t + mu_p_t
                p_pred = torch.cat([torch.zeros_like(p_pred[:, :1]), p_pred[:, 1:]], dim=-1)

                h_true = a_true * torch.exp(-1j * p_true)
                h_a = a_pred * torch.exp(-1j * p_true)
                h_p = a_true * torch.exp(-1j * p_pred)
                h_j = a_pred * torch.exp(-1j * p_pred)

                a_mms.append((1.0 - TasosOverlapTorch(h_true, h_a, eps=1e-30)).cpu().numpy())
                p_mms.append((1.0 - TasosOverlapTorch(h_true, h_p, eps=1e-30)).cpu().numpy())
                j_mms.append((1.0 - TasosOverlapTorch(h_true, h_j, eps=1e-30)).cpu().numpy())
        return np.concatenate(a_mms), np.concatenate(p_mms), np.concatenate(j_mms)

    s2a_amp_mm, s2a_ph_mm, s2a_joint_mm = eval_stage2(
        "mapper_amp_l1mm_definitive_QR_pr_amp_mapper_frozen_best.pt",
        "mapper_phase_l1mm_definitive_QR_pr_phase_mapper_frozen_best.pt",
    )
    s2b_amp_mm, s2b_ph_mm, s2b_joint_mm = eval_stage2(
        "mapper_amp_l1mm_definitive_QR_pr_amp_mapper_best.pt",
        "mapper_phase_l1mm_definitive_QR_pr_phase_mapper_best.pt",
    )

    ref_s2_amp = np.load(os.path.join(REPO_ROOT, "runs", "mapper_amp_l1mm_definitive_QR_pr_amp_mapper_mismatches.npz"))
    ref_s2_ph = np.load(os.path.join(REPO_ROOT, "runs", "mapper_phase_l1mm_definitive_QR_pr_phase_mapper_mismatches.npz"))
    print(f"Stage 2b amp max|diff| vs saved NPZ:   {np.max(np.abs(s2b_amp_mm - ref_s2_amp['s2b_unfrozen_test_amp_mm'])):.3e}")
    print(f"Stage 2b phase max|diff| vs saved NPZ: {np.max(np.abs(s2b_ph_mm - ref_s2_ph['s2b_unfrozen_test_phase_mm'])):.3e}")

    res = {
        "s1_amp_mm": s1_amp_mm,
        "s1_phase_mm": s1_ph_mm,
        "s1_joint_mm": s1_joint_mm,
        "s1_q_test": params_test[:, 0],
        "s2a_amp_mm": s2a_amp_mm,
        "s2a_phase_mm": s2a_ph_mm,
        "s2a_joint_mm": s2a_joint_mm,
        "s2b_amp_mm": s2b_amp_mm,
        "s2b_phase_mm": s2b_ph_mm,
        "s2b_joint_mm": s2b_joint_mm,
        "s1_qr_joint_mm": s1_joint_mm[q_test_mask],
        "n_train_full": len(h5_train),
        "n_val_full": len(h5_val),
        "n_test_full": len(h5_test),
        "n_train_qr": len(h5_train_qr),
        "n_val_qr": len(h5_val_qr),
        "n_test_qr": len(h5_test_qr),
    }
    np.savez(cache_path, **res)
    print(f"Saved cached mismatches to {cache_path}")
    return res


def stats_str(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return (
        f"N={len(arr):,} | med={np.median(arr):.2e} | p90={np.percentile(arr, 90):.2e} | "
        f"p99={np.percentile(arr, 99):.2e} | max={np.max(arr):.2e} | "
        f">1e-3: {(arr > 1e-3).sum()} ({100*(arr > 1e-3).mean():.2f}%) | "
        f">1e-2: {(arr > 1e-2).sum()}"
    )


def fmt_sci(v):
    exp = int(np.floor(np.log10(max(v, 1e-30))))
    mant = v / (10.0 ** exp)
    return rf"{mant:.2f}\times 10^{{{exp}}}"


def style_logx_axis(ax, xmin_exp, xmax_exp):
    ax.set_xscale("log")
    ax.set_xlim(10.0 ** xmin_exp, 10.0 ** xmax_exp)
    ticks = [10.0 ** e for e in range(xmin_exp, xmax_exp + 1)]
    ax.set_xticks(ticks)
    ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(True, which="major", axis="both", alpha=0.65)
    ax.tick_params(axis="both", labelsize=10.5)


def plot_stage1(res):
    amp = np.clip(res["s1_amp_mm"], 1e-11, 1.0)
    ph = np.clip(res["s1_phase_mm"], 1e-11, 1.0)
    jt = np.clip(res["s1_joint_mm"], 1e-11, 1.0)

    bins = np.logspace(-10, 0, 56)

    fig, ax = plt.subplots(figsize=(10.2, 4.35), dpi=220)
    ax.hist(amp, bins=bins, histtype="stepfilled", alpha=0.22, color=JQ_GREEN, edgecolor="none")
    ax.hist(amp, bins=bins, histtype="step", lw=1.8, color=JQ_GREEN,
            label=rf"Amplitude-only (med $= {fmt_sci(np.median(amp))}$)")

    ax.hist(ph, bins=bins, histtype="step", lw=1.8, ls="--", color=JQ_ORANGE,
            label=rf"Phase-only (med $= {fmt_sci(np.median(ph))}$)")

    ax.hist(jt, bins=bins, histtype="stepfilled", alpha=0.32, color=JQ_BLUE, edgecolor="none")
    ax.hist(jt, bins=bins, histtype="step", lw=2.2, color=JQ_BLUE_DARK,
            label=rf"Joint $h(t)$ (med $= {fmt_sci(np.median(jt))}$, p90 $= {fmt_sci(np.percentile(jt, 90))}$)")

    # Median vertical markers
    ax.axvline(np.median(amp), color=JQ_GREEN, ls=":", lw=1.3, alpha=0.9)
    ax.axvline(np.median(jt), color=JQ_BLUE_DARK, ls=":", lw=1.5, alpha=0.95)

    ax.set_yscale("log")
    ax.set_ylim(0.7, 45000)
    style_logx_axis(ax, -10, 0)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(y):,}" if y >= 1 else ""))

    ax.set_xlabel(r"Test-set mismatch $\mathcal{M} = 1 - \mathcal{O}(h_{\mathrm{true}}, h_{\mathrm{pred}})$", fontsize=11.5, labelpad=6)
    ax.set_ylabel("Waveform count (log scale)", fontsize=11.5, labelpad=6)
    ax.set_title(r"Stage 1 (IRMAE L1MM, unrestricted $q \in [1, 4]$) — NRSur7dq4 Test Set ($N = 10{,}240$)", fontsize=12.0, fontweight="bold", pad=10)

    # Compact annotation box for joint stats
    info = (
        f"Joint test stats (N = {len(jt):,})\n"
        f"Median:   {np.median(jt):.2e}\n"
        f"90th pct: {np.percentile(jt, 90):.2e}\n"
        f"99th pct: {np.percentile(jt, 99):.2e}\n"
        f"Max:      {np.max(jt):.2e}"
    )
    ax.text(
        0.015, 0.96, info, transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=JQ_LIGHT, edgecolor=JQ_GRAY, lw=0.8),
        family="monospace",
    )

    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"stage1_mismatch_counts.{ext}"), bbox_inches="tight")
    plt.close(fig)


def plot_stage2(res):
    amp = np.clip(res["s2b_amp_mm"], 1e-11, 1.0)
    ph = np.clip(res["s2b_phase_mm"], 1e-11, 1.0)
    jt = np.clip(res["s2b_joint_mm"], 1e-11, 1.0)
    jt_2a = np.clip(res["s2a_joint_mm"], 1e-11, 1.0)

    bins = np.logspace(-10, -2, 52)

    fig, ax = plt.subplots(figsize=(10.2, 4.35), dpi=220)
    ax.hist(amp, bins=bins, histtype="stepfilled", alpha=0.20, color=JQ_GREEN, edgecolor="none")
    ax.hist(amp, bins=bins, histtype="step", lw=1.7, color=JQ_GREEN,
            label=rf"2b Amplitude-only (med $= {fmt_sci(np.median(amp))}$)")

    ax.hist(ph, bins=bins, histtype="step", lw=1.7, ls="--", color=JQ_ORANGE,
            label=rf"2b Phase-only (med $= {fmt_sci(np.median(ph))}$)")

    ax.hist(jt_2a, bins=bins, histtype="step", lw=1.5, ls=":", color=JQ_GRAY,
            label=rf"2a Frozen Joint (med $= {fmt_sci(np.median(jt_2a))}$)")

    ax.hist(jt, bins=bins, histtype="stepfilled", alpha=0.34, color=JQ_BLUE, edgecolor="none")
    ax.hist(jt, bins=bins, histtype="step", lw=2.2, color=JQ_BLUE_DARK,
            label=rf"2b Unfrozen Joint (med $= {fmt_sci(np.median(jt))}$, max $= {fmt_sci(np.max(jt))}$)")

    ax.axvline(np.median(jt), color=JQ_BLUE_DARK, ls=":", lw=1.5, alpha=0.95)

    style_logx_axis(ax, -10, -2)
    ax.set_ylim(0, 1580)
    ax.set_ylabel("Waveform count", fontsize=11.5, labelpad=6)
    ax.set_xlabel(r"Test-set mismatch $\mathcal{M} = 1 - \mathcal{O}(h_{\mathrm{true}}, h_{\mathrm{pred}})$", fontsize=11.5, labelpad=6)
    ax.set_title(r"Stage 2 (Mapper QR_pr, $q \in [1, 3.5]$, SVD-pruned) — NRSur7dq4 Test Set ($N = 8{,}572$)", fontsize=12.0, fontweight="bold", pad=10)

    info = (
        f"2b Joint stats (N = {len(jt):,})\n"
        f"Median:   {np.median(jt):.2e}\n"
        f"90th pct: {np.percentile(jt, 90):.2e}\n"
        f"99th pct: {np.percentile(jt, 99):.2e}\n"
        f"Max:      {np.max(jt):.2e}"
    )
    ax.text(
        0.015, 0.96, info, transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=JQ_LIGHT, edgecolor=JQ_GRAY, lw=0.8),
        family="monospace",
    )

    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"stage2_mismatch_counts.{ext}"), bbox_inches="tight")
    plt.close(fig)


def plot_stage3():
    d = np.load(os.path.join(REPO_ROOT, "runs", "finetune_l1mm_definitive_QR_pr_ep1000_mismatches.npz"), allow_pickle=True)
    base_jt = np.clip(d["test_baseline_joint_mm"], 1e-8, 1.0)
    ft_jt = np.clip(d["test_ft_joint_mm"], 1e-8, 1.0)
    ft_amp = np.clip(d["test_ft_amp_mm"], 1e-8, 1.0)
    ft_ph = np.clip(d["test_ft_phase_mm"], 1e-8, 1.0)

    bins = np.logspace(-7, -1, 25)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.35), dpi=220, sharey=False)

    # Left panel: Zero-shot Stage 2 vs Fine-tuned Stage 3 (Joint mismatch counts)
    bins_l = np.logspace(-5.5, -1.2, 20)
    ax1.hist(base_jt, bins=bins_l, histtype="stepfilled", alpha=0.22, color=JQ_GRAY, edgecolor="none")
    ax1.hist(base_jt, bins=bins_l, histtype="step", lw=1.9, ls="--", color=JQ_GRAY,
             label=rf"Zero-shot Stage 2 (med $= {fmt_sci(np.median(base_jt))}$)")

    ax1.hist(ft_jt, bins=bins_l, histtype="stepfilled", alpha=0.38, color=JQ_BLUE, edgecolor="none")
    ax1.hist(ft_jt, bins=bins_l, histtype="step", lw=2.2, color=JQ_BLUE_DARK,
             label=rf"Fine-tuned ep1000 (med $= {fmt_sci(np.median(ft_jt))}$)")

    ax1.axvline(np.median(base_jt), color=JQ_GRAY, ls=":", lw=1.4)
    ax1.axvline(np.median(ft_jt), color=JQ_BLUE_DARK, ls=":", lw=1.6)

    style_logx_axis(ax1, -6, -1)
    ax1.set_ylim(0, 19.5)
    ax1.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax1.set_xlabel(r"Joint mismatch $\mathcal{M}$", fontsize=11, labelpad=5)
    ax1.set_ylabel("Waveform count", fontsize=11, labelpad=5)
    ax1.set_title(r"Zero-shot vs Fine-tuned ($N = 86$)", fontsize=11.3, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.4)

    # Right panel: Fine-tuned branch decomposition (Amp vs Phase vs Joint)
    bins_r = np.logspace(-7, -1.5, 24)
    ax2.hist(ft_amp, bins=bins_r, histtype="stepfilled", alpha=0.24, color=JQ_GREEN, edgecolor="none")
    ax2.hist(ft_amp, bins=bins_r, histtype="step", lw=1.8, color=JQ_GREEN,
             label=rf"Amplitude (med $= {fmt_sci(np.median(ft_amp))}$)")

    ax2.hist(ft_ph, bins=bins_r, histtype="step", lw=1.8, ls="--", color=JQ_ORANGE,
             label=rf"Phase (med $= {fmt_sci(np.median(ft_ph))}$)")

    ax2.hist(ft_jt, bins=bins_r, histtype="stepfilled", alpha=0.30, color=JQ_BLUE, edgecolor="none")
    ax2.hist(ft_jt, bins=bins_r, histtype="step", lw=2.1, color=JQ_BLUE_DARK,
             label=rf"Joint (med $= {fmt_sci(np.median(ft_jt))}$)")

    style_logx_axis(ax2, -7, -1)
    ax2.set_ylim(0, 18.5)
    ax2.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax2.set_xlabel(r"Test-set mismatch $\mathcal{M}$", fontsize=11, labelpad=5)
    ax2.set_ylabel("Waveform count", fontsize=11, labelpad=5)
    ax2.set_title(r"Stage 3 Branch Breakdown ($N = 86$)", fontsize=11.3, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.5)

    fig.suptitle(r"Stage 3 (SXS Fine-Tuning ep1000, $q \in [1, 3.5]$) — Untouched SXS Holdout Test Set ($N = 86$)",
                 fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"stage3_mismatch_counts.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res = compute_joint_stage1_and_stage2()
    print("\n=== SUMMARY STATISTICS ===")
    print("Stage 1 Amp:       ", stats_str(res["s1_amp_mm"]))
    print("Stage 1 Phase:     ", stats_str(res["s1_phase_mm"]))
    print("Stage 1 Joint:     ", stats_str(res["s1_joint_mm"]))
    print("Stage 1 Joint (QR):", stats_str(res["s1_qr_joint_mm"]))
    print("Stage 2a Joint:    ", stats_str(res["s2a_joint_mm"]))
    print("Stage 2b Amp:      ", stats_str(res["s2b_amp_mm"]))
    print("Stage 2b Phase:    ", stats_str(res["s2b_phase_mm"]))
    print("Stage 2b Joint:    ", stats_str(res["s2b_joint_mm"]))

    d3 = np.load(os.path.join(REPO_ROOT, "runs", "finetune_l1mm_definitive_QR_pr_ep1000_mismatches.npz"), allow_pickle=True)
    print("Stage 3 Zero-shot: ", stats_str(d3["test_baseline_joint_mm"]))
    print("Stage 3 FT Joint:  ", stats_str(d3["test_ft_joint_mm"]))
    print("Stage 3 FT Amp:    ", stats_str(d3["test_ft_amp_mm"]))
    print("Stage 3 FT Phase:  ", stats_str(d3["test_ft_phase_mm"]))

    plot_stage1(res)
    plot_stage2(res)
    plot_stage3()
    print(f"\nPlots saved in {FIG_DIR}")
