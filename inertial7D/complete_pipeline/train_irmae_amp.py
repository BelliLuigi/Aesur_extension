#!/usr/bin/env python3
"""
Amplitude-Only Narrow IRMAE Stage 1 Autoencoder (float64).

Key design choices grounded in IRMAE_Full_Diagnostic.ipynb:
  1. Architecture: Narrow IRMAE with wide bottleneck (default: n=192, z=128, lm_layers=4).
     Controlled comparison showed z=24 -> 128 improved amplitude mismatch 4x-7.7x; IRMAE's
     stacked linear matrices can still prune genuinely unused directions while avoiding the
     z=32 starvation seen earlier.
  2. Representation: Raw physical amplitude A(t) = |h(t)| (already well-scaled ~0.08-0.49
     across inspiral/merger; avoids amplifying zero-energy ringdown tail and stays directly
     compatible with existing Stage 2/3 scripts).
  3. Loss: RelativeAmplitudeRMSLoss = mean_i sqrt(sum(dA^2) / sum(A^2) + rms_eps).
     - Empirically beat both L1Loss (2x median, 5x-6x tail) and LogRelativeAmplitudeMSELoss
       (3x-4x tail) in controlled Narrow IRMAE CPU tests.
     - Matches exact L2 time-weighting (cuts Merger mismatch share from 55% -> 35%) and
       1/||A||_2 scaling without abandoning hard high-q waveforms.
  4. Optimization: Single SOAP optimizer (default wd=0.0 since amplitude does not overfit),
     50-epoch linear LR warmup + CosineAnnealingLR + gradient clipping (max_norm=1.0).

Intended Log-Mismatch + SmoothL1 Training Run:
  python inertial7D/complete_pipeline/train_irmae_amp.py \\
    --title irmae_amp_l4_mml1 \\
    --loss l1mm \\
    --l1_weight 10.0 --l1_mode weighted --l1_beta 1e-5 --log_eps 1e-11 \\
    --latent_dim 128 --ae_neurons 192 --lm_layers 4 \\
    --batch_size 512 --epochs 3000 --lr 1e-3 --min_lr 1e-7 --weight_decay 0.0
"""

import argparse
import math
import os
import time
from datetime import datetime

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import pytorch_optimizer as opt_add
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from models_mlp import LinearMatrices, NarrowDecoder, NarrowEncoder, irmae
from utils_inertial7d import (
    PRECONDITION_FREQ,
    SOAP_EPS,
    L1LogAmplitudeMismatchLoss,
    RelativeAmplitudeRMSLoss,
    TasosOverlapTorch,
    compile_model,
    configure_precision,
    wave_to_phase,
)

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def parse_args():
    p = argparse.ArgumentParser(
        description="Amplitude-Only Narrow IRMAE Stage 1 (z=128, n=192, RelativeAmplitudeRMSLoss, SOAP, f64)"
    )
    p.add_argument("--title", type=str, default=None, help="Run prefix for checkpoints and plots")
    p.add_argument("--dataset", type=str, default="datasets/NRSur7dq4v2_dataset.hdf")
    p.add_argument("--max_samples", type=int, default=None, help="Optional cap on loaded samples")
    p.add_argument("--q_min", type=float, default=None, help="Optional minimum mass ratio q filter")
    p.add_argument("--q_max", type=float, default=None, help="Optional maximum mass ratio q filter")

    # Narrow IRMAE architecture
    p.add_argument("--latent_dim", type=int, default=128, help="Latent bottleneck dimension (default: 128)")
    p.add_argument("--ae_neurons", type=int, default=192, help="NarrowEncoder/NarrowDecoder width unit n (default: 192)")
    p.add_argument("--lm_layers", type=int, default=4, help="Number of bias-free IRMAE linear matrices (default: 4)")

    # Optimization (single SOAP)
    p.add_argument("--batch_size", type=int, default=512, help="Training batch size (default: 512)")
    p.add_argument("--val_batch_size", type=int, default=2048, help="Validation/test batch size (default: 2048)")
    p.add_argument("--epochs", type=int, default=3000, help="Total training epochs (default: 3000)")
    p.add_argument("--warmup_epochs", type=int, default=50, help="Linear LR warmup epochs (default: 50)")
    p.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate (default: 1e-3)")
    p.add_argument("--min_lr", type=float, default=1e-7, help="Cosine final learning rate (default: 1e-7)")
    p.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay on encoder/decoder (default: 0.0; amplitude does not overfit)")
    p.add_argument("--grad_clip", type=float, default=1.0, help="Global gradient norm clip; <=0 disables (default: 1.0)")

    # Loss & numerical floors
    p.add_argument("--loss", type=str, default="rel_rms", choices=["rel_rms", "l1mm"],
                   help="Loss function: 'rel_rms' (default) or 'l1mm' (log amplitude mismatch + SmoothL1)")
    p.add_argument("--rms_eps", type=float, default=1e-12, help="Floor eps inside sqrt(rel_amp_mse + eps) (default: 1e-12)")
    p.add_argument("--l1_weight", type=float, default=10.0, help="Weight on SmoothL1 term when --loss=l1mm (default: 10.0)")
    p.add_argument("--l1_mode", type=str, default="weighted", choices=["weighted", "unweighted"],
                   help="Time weighting for L1 term when --loss=l1mm: 'weighted' (A^2/||A||^2, default) or 'unweighted'")
    p.add_argument("--l1_beta", type=float, default=1e-5, help="SmoothL1 beta when --loss=l1mm; 0.0 = exact L1 (default: 1e-5)")
    p.add_argument("--log_eps", type=float, default=1e-11, help="Floor eps inside log(MM_amp + eps) when --loss=l1mm (default: 1e-11)")
    p.add_argument("--overlap_eps", type=float, default=1e-30, help="eps for TasosOverlapTorch evaluation (default: 1e-30)")
    p.add_argument("--no_compile", action="store_true", help="Disable torch.compile")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Dataset Loader (Raw Amplitude, Exact 80/10/10 seed=42 Split)
# ---------------------------------------------------------------------------
def load_amp_dataset(
    filepath: str,
    max_samples: int | None,
    seed: int = 42,
    q_min: float | None = None,
    q_max: float | None = None,
):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at '{filepath}'")

    print(f"Loading '{filepath}' (raw amplitude)...")
    with h5py.File(filepath, "r") as f:
        wf_ds = f["Waveforms"]
        params_ds = f["Parameters"]
        total_avail, sample_len = wf_ds.shape
        n_base = min(total_avail, max_samples) if max_samples else total_avail
        n_labels = params_ds.shape[1]

        # Identical 80/10/10 split (seed=42) on full base dataset BEFORE filtering (prevents leakage across q ranges)
        gen = torch.Generator().manual_seed(seed)
        tr_sub, va_sub, te_sub = random_split(np.arange(n_base), [0.8, 0.1, 0.1], generator=gen)
        h5_train = np.array(tr_sub.indices)
        h5_val = np.array(va_sub.indices)
        h5_test = np.array(te_sub.indices)

        if q_min is not None or q_max is not None:
            q_vals = params_ds[:n_base, 0]
            q_mask = np.ones(n_base, dtype=bool)
            if q_min is not None:
                q_mask &= q_vals >= q_min
            if q_max is not None:
                q_mask &= q_vals <= q_max
            h5_train = h5_train[q_mask[h5_train]]
            h5_val = h5_val[q_mask[h5_val]]
            h5_test = h5_test[q_mask[h5_test]]
            if len(h5_train) == 0 or len(h5_val) == 0 or len(h5_test) == 0:
                raise RuntimeError(
                    f"Empty split in '{filepath}' after q filter [{q_min}, {q_max}]: "
                    f"train={len(h5_train)}, val={len(h5_val)}, test={len(h5_test)}."
                )
            valid_idx = np.nonzero(q_mask)[0]
            train_idx = np.searchsorted(valid_idx, h5_train)
            val_idx = np.searchsorted(valid_idx, h5_val)
            test_idx = np.searchsorted(valid_idx, h5_test)
            n_samples = len(valid_idx)
            print(f"Applied post-split q filter [{q_min if q_min is not None else '-inf'}, {q_max if q_max is not None else '+inf'}]: {n_samples:,}/{n_base:,} waveforms.")
        else:
            n_samples = n_base
            valid_idx = np.arange(n_base)
            train_idx, val_idx, test_idx = h5_train, h5_val, h5_test

        ampl_np = np.empty((n_samples, sample_len), dtype=np.float64)

        chunk_size = 10000
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            if q_min is not None or q_max is not None:
                w_chunk = wf_ds[valid_idx[start:end]]
            else:
                w_chunk = wf_ds[start:end]
            ampl_np[start:end] = np.abs(w_chunk).astype(np.float64)

    print(f"Loaded {n_samples:,} waveforms (len={sample_len}, labels={n_labels}).")
    print(f"Splits: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}")

    # Exact complex ground-truth waveforms & true unwrapped phase on test split + train eval subset
    rng = np.random.RandomState(42)
    tr_chk_idx = train_idx[rng.choice(len(train_idx), size=min(2048, len(train_idx)), replace=False)]

    def load_complex_and_phase(indices):
        h5_idx = valid_idx[indices]
        order = np.argsort(h5_idx)
        inv = np.argsort(order)
        with h5py.File(filepath, "r") as f:
            w_np = f["Waveforms"][h5_idx[order]][inv]
        h_t = torch.from_numpy(w_np).to(torch.complex128)
        h_t = h_t * torch.exp(-1j * torch.angle(h_t[:, :1]))
        ph_t = torch.from_numpy(wave_to_phase(w_np).astype(np.float64))
        return h_t, ph_t

    h_test_true, ph_test_true = load_complex_and_phase(test_idx)
    h_tr_chk, ph_tr_chk = load_complex_and_phase(tr_chk_idx)

    return {
        "sample_len": sample_len,
        "n_labels": n_labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "tr_chk_idx": tr_chk_idx,
        "ampl_t": torch.from_numpy(ampl_np),
        "h_test_true": h_test_true,
        "ph_test_true": ph_test_true,
        "h_tr_chk": h_tr_chk,
        "ph_tr_chk": ph_tr_chk,
    }


# ---------------------------------------------------------------------------
# LR Schedule: Linear Warmup -> Cosine Annealing
# ---------------------------------------------------------------------------
def lr_at_step(step: int, warmup_steps: int, total_steps: int, peak_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    prog = min(max((step - warmup_steps) / denom, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


# ---------------------------------------------------------------------------
# Evaluation & Diagnostic PDF Report
# ---------------------------------------------------------------------------
def evaluate_amp_model(
    model: irmae,
    amp_true_t: torch.Tensor,
    ph_true_t: torch.Tensor,
    h_true_t: torch.Tensor,
    batch_size: int,
    device: torch.device,
    overlap_eps: float,
) -> dict:
    model.eval()
    lat_fn = nn.Sequential(model.e, model.lm).eval()
    mms, amp_errs, mm_dens_list, zs = [], [], [], []

    with torch.no_grad():
        for s in range(0, len(amp_true_t), batch_size):
            at = amp_true_t[s:s + batch_size].to(device)
            pt = ph_true_t[s:s + batch_size].to(device)
            ht = h_true_t[s:s + batch_size].to(device)

            pred_amp = torch.clamp(model(at), min=0.0)
            hp = torch.polar(pred_amp, -pt)

            ov = TasosOverlapTorch(ht, hp, eps=overlap_eps)
            mms.append(torch.clamp(1.0 - ov, min=0.0).cpu().numpy())

            dA = pred_amp - at
            amp_errs.append(dA.abs().cpu().numpy().astype(np.float32))
            e_tot = at.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-30)
            mm_dens_list.append((0.5 * dA.pow(2) / e_tot).cpu().numpy().astype(np.float32))
            zs.append(lat_fn(at).cpu().numpy())

    mm = np.concatenate(mms).astype(np.float64)
    amp_err = np.concatenate(amp_errs, axis=0)
    mm_dens = np.concatenate(mm_dens_list, axis=0)
    z = np.concatenate(zs, axis=0).astype(np.float64)

    # Energy-weighted mismatch share by physical region
    tot = np.maximum(mm_dens.sum(axis=1), 1e-30)
    zones = [(0, 1000), (1000, 1850), (1850, 2020), (2020, mm_dens.shape[1])]
    zone_shares = [float((mm_dens[:, a:b].sum(axis=1) / tot).mean() * 100.0) for a, b in zones]

    # Effective rank + W_eff singular values
    zc = z - z.mean(axis=0, keepdims=True)
    s_z = np.linalg.svd(zc, compute_uv=False)
    ev = (s_z ** 2) / max(float((s_z ** 2).sum()), 1e-30)
    ev_pos = ev[ev > 1e-15]
    eff_rank = float(np.exp(-np.sum(ev_pos * np.log(ev_pos)))) if len(ev_pos) else 0.0

    W_eff = torch.eye(z.shape[1], dtype=torch.float64)
    for lay in model.lm.layers:
        W_eff = lay.weight.detach().cpu().double() @ W_eff
    s_w = torch.linalg.svdvals(W_eff).numpy()

    return {
        "mm": mm,
        "amp_med": np.median(amp_err, axis=0),
        "amp_p95": np.percentile(amp_err, 95, axis=0),
        "zone_shares": zone_shares,
        "z": z,
        "z_stds": z.std(axis=0),
        "s_cov_norm": (s_z ** 2) / max(float(s_z[0] ** 2), 1e-30),
        "eff_rank": eff_rank,
        "s_w_norm": s_w / max(float(s_w[0]), 1e-30),
    }


def save_amp_report_pdf(pdf_path: str, diag_test: dict, mm_train: np.ndarray, tr_hist, va_hist, lr_hist, title: str, loss_type: str = "rel_rms"):
    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
    mm_te = diag_test["mm"]

    with PdfPages(pdf_path) as pdf:
        # Page 1: Amplitude-Only Mismatch Histogram (Train vs Test + 1e-7 Target)
        all_v = np.concatenate([np.maximum(mm_te, 1e-13), np.maximum(mm_train, 1e-13)])
        lo = min(np.floor(np.log10(all_v.min())) - 0.3, -9.5)
        hi = max(np.ceil(np.log10(all_v.max())) + 0.3, -4.0)
        bins = np.logspace(lo, hi, 70)

        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        ax.hist(np.maximum(mm_train, 1e-13), bins=bins, density=True, histtype="step", lw=1.8, color="#2ca02c",
                label=f"Train subset (med={np.median(mm_train):.2e}, p95={np.percentile(mm_train,95):.2e})")
        ax.hist(np.maximum(mm_te, 1e-13), bins=bins, density=True, alpha=0.55, color="#1f77b4", edgecolor="#172b4d",
                label=f"Test set (med={np.median(mm_te):.2e}, p95={np.percentile(mm_te,95):.2e})")
        ax.axvline(np.median(mm_te), color="#d62728", lw=2.0, label=f"Test Median: {np.median(mm_te):.2e}")
        ax.axvline(1e-7, color="black", ls="--", lw=1.8, label="Target: 1e-7")
        ax.set_xscale("log")
        ax.set_xlabel("Amplitude-Only Waveform Mismatch (Pred Amp + True Phase)", fontweight="bold")
        ax.set_ylabel("Density", fontweight="bold")
        ax.set_title(f"Amplitude-Only Narrow IRMAE Mismatch — {title}", fontweight="bold")
        stats_txt = (
            f"Test N:   {len(mm_te)}\n"
            f"Median:   {np.median(mm_te):.2e}\n"
            f"p95:      {np.percentile(mm_te, 95):.2e}\n"
            f"p99:      {np.percentile(mm_te, 99):.2e}\n"
            f"Max:      {np.max(mm_te):.2e}\n"
            f"< 1e-7:   {np.mean(mm_te < 1e-7)*100:.1f}%\n"
            f"< 1e-8:   {np.mean(mm_te < 1e-8)*100:.1f}%"
        )
        ax.text(0.03, 0.95, stats_txt, transform=ax.transAxes, va="top", fontsize=9, fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.4", edgecolor="#1f77b4", facecolor="#f4f7fb", alpha=0.92))
        ax.grid(True, which="both", ls="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.5)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 2: Time-Resolved Amplitude Error & Mismatch Share by Stage
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        t = np.arange(len(diag_test["amp_med"]))
        axes[0].semilogy(t, np.maximum(diag_test["amp_med"], 1e-12), color="#1f77b4", lw=1.8, label="Median |dA|")
        axes[0].semilogy(t, np.maximum(diag_test["amp_p95"], 1e-12), color="#d62728", lw=1.2, ls="--", label="p95 |dA|")
        axes[0].axvline(1850, color="gray", ls=":", lw=1.0); axes[0].axvline(2020, color="gray", ls=":", lw=1.0)
        axes[0].set_xlabel("Time Sample Index"); axes[0].set_ylabel("|A_pred - A_true|")
        axes[0].set_title("Amplitude Error Over Time", fontweight="bold")
        axes[0].grid(True, which="both", ls="--", alpha=0.3); axes[0].legend(fontsize=8)

        z_lbls = ["Early Inspiral\n[0:1000)", "Late Inspiral\n[1000:1850)", "Merger\n[1850:2020)", "Ringdown\n[2020:2048)"]
        bars = axes[1].bar(z_lbls, diag_test["zone_shares"], color="#2ca02c", alpha=0.85)
        for b, v in zip(bars, diag_test["zone_shares"]):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
        axes[1].set_ylim(0, max(diag_test["zone_shares"]) + 12)
        axes[1].set_ylabel("% of Actual Amplitude Mismatch")
        axes[1].set_title("Amplitude Mismatch Share by Stage", fontweight="bold")
        axes[1].grid(True, axis="y", ls="--", alpha=0.3)
        fig.suptitle(f"Where Is the Amplitude Error? — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 3: IRMAE Latent Space Health (Std, Covariance Spectrum, W_eff Singular Values)
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
        dims = np.arange(len(diag_test["z_stds"]))
        axes[0].semilogy(dims, np.maximum(diag_test["z_stds"], 1e-12), marker="o", ms=2.5, color="#1f77b4")
        axes[0].axhline(1e-3, color="red", ls="--", lw=1.0)
        axes[0].set_title(f"Latent Std per Dim (dead={(diag_test['z_stds']<1e-3).sum()})", fontweight="bold")
        axes[0].set_xlabel("Latent Dim"); axes[0].set_ylabel("Std across Test Set")
        axes[0].grid(True, which="both", ls="--", alpha=0.3)

        sv_idx = np.arange(1, len(diag_test["s_cov_norm"]) + 1)
        axes[1].semilogy(sv_idx, np.maximum(diag_test["s_cov_norm"], 1e-14), marker="o", ms=2.5, color="#1f77b4")
        axes[1].set_title(f"Latent Covariance Spectrum (eff_rank={diag_test['eff_rank']:.2f})", fontweight="bold")
        axes[1].set_xlabel("Singular Value Index"); axes[1].set_ylabel("s_i^2 / s_0^2")
        axes[1].grid(True, which="both", ls="--", alpha=0.3)

        axes[2].semilogy(sv_idx, np.maximum(diag_test["s_w_norm"], 1e-14), marker="s", ms=2.5, color="#d62728")
        axes[2].set_title("IRMAE Linear Stack W_eff Singular Values", fontweight="bold")
        axes[2].set_xlabel("Singular Value Index"); axes[2].set_ylabel("s_i(W_eff) / s_0(W_eff)")
        axes[2].grid(True, which="both", ls="--", alpha=0.3)
        fig.suptitle(f"IRMAE Latent Space Diagnostics — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 4: Training Curves
        ep = np.arange(1, len(tr_hist) + 1)
        tr_arr, va_arr = np.asarray(tr_hist, dtype=np.float64), np.asarray(va_hist, dtype=np.float64)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        if loss_type == "l1mm":
            axes[0].plot(ep, tr_arr, color="#1f77b4", lw=1.4, label="Train L1+LogMM")
            axes[0].plot(ep, va_arr, color="#d62728", lw=1.4, label="Val L1+LogMM")
            axes[0].set_ylabel("L1LogAmplitudeMismatchLoss")
        else:
            axes[0].semilogy(ep, tr_arr, color="#1f77b4", lw=1.4, label="Train RelRMS")
            axes[0].semilogy(ep, va_arr, color="#d62728", lw=1.4, label="Val RelRMS")
            axes[0].set_ylabel("RelativeAmplitudeRMSLoss")
        ax_lr = axes[0].twinx()
        ax_lr.semilogy(ep, lr_hist, color="black", ls="--", lw=1.0, alpha=0.7, label="LR")
        axes[0].set_xlabel("Epoch")
        axes[0].set_title("Training Loss & LR Schedule", fontweight="bold")
        axes[0].grid(True, which="both", ls="--", alpha=0.3)
        lns = axes[0].get_lines() + ax_lr.get_lines()
        axes[0].legend(lns, [l.get_label() for l in lns], loc="upper right", fontsize=8)

        if loss_type == "l1mm":
            axes[1].plot(ep, va_arr - tr_arr, color="#9467bd", lw=1.4, label="Val - Train Gap")
            axes[1].axhline(0.0, color="black", ls="--", lw=1.2)
            axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val - Train Loss")
            axes[1].set_title("Generalization Gap (L1+LogMM)", fontweight="bold")
            axes[1].grid(True, ls="--", alpha=0.3); axes[1].legend(fontsize=8)
        else:
            axes[1].semilogy(ep, 0.5 * tr_arr ** 2, color="#1f77b4", lw=1.4, label="Train ≈ 0.5 * RelRMS^2")
            axes[1].semilogy(ep, 0.5 * va_arr ** 2, color="#d62728", lw=1.4, label="Val ≈ 0.5 * RelRMS^2")
            axes[1].axhline(1e-7, color="black", ls="--", lw=1.4, label="Target: 1e-7")
            axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("0.5 * RelRMS^2 ≈ Amp Mismatch")
            axes[1].set_title("Implied Amplitude Mismatch & Overfitting Gap", fontweight="bold")
            axes[1].grid(True, which="both", ls="--", alpha=0.3); axes[1].legend(fontsize=8)
        fig.suptitle(f"Training Curves — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------
# Main Training Pipeline
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    configure_precision()

    dtype = torch.float64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(device)
        print(f"GPU: {prop.name} ({prop.major}.{prop.minor}) | VRAM: {prop.total_memory / (1024**3):.1f} GB")
    else:
        print("Device: CPU")

    title = args.title or f"IRMAE_Amp_z{args.latent_dim}_n{args.ae_neurons}_l{args.lm_layers}_{datetime.now().strftime('%Y%m%d_%H%M')}"
    os.makedirs("model_weights", exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    data = load_amp_dataset(args.dataset, args.max_samples, q_min=args.q_min, q_max=args.q_max)
    sample_len = data["sample_len"]
    train_idx, val_idx, test_idx = data["train_idx"], data["val_idx"], data["test_idx"]
    tr_chk_idx = data["tr_chk_idx"]
    ampl_t = data["ampl_t"]

    # Build Narrow IRMAE Amplitude Autoencoder (z=128, n=192, lm_layers=4 by default)
    ae_amp = irmae(
        NarrowEncoder(sample_len, args.latent_dim, n=args.ae_neurons),
        LinearMatrices(args.latent_dim, args.lm_layers),
        NarrowDecoder(sample_len, args.latent_dim, n=args.ae_neurons),
    ).to(device=device, dtype=dtype)

    n_total_params = sum(p.numel() for p in ae_amp.parameters())
    n_lm_params = sum(p.numel() for p in ae_amp.lm.parameters())
    print(f"Model: Narrow IRMAE Amp (n={args.ae_neurons}, z={args.latent_dim}, lm_layers={args.lm_layers}) | "
          f"total={n_total_params:,} params (lm={n_lm_params:,})")

    if args.loss == "l1mm":
        loss_fn = L1LogAmplitudeMismatchLoss(
            l1_weight=args.l1_weight,
            l1_mode=args.l1_mode,
            l1_beta=args.l1_beta,
            log_eps=args.log_eps,
        ).to(device=device)
        loss_name = "L1LogAmplitudeMismatchLoss"
        print(f"Loss: {loss_name} (l1_weight={args.l1_weight}, l1_mode={args.l1_mode}, l1_beta={args.l1_beta}, log_eps={args.log_eps})")
    else:
        loss_fn = RelativeAmplitudeRMSLoss(rms_eps=args.rms_eps).to(device=device)
        loss_name = "RelativeAmplitudeRMSLoss"
        print(f"Loss: {loss_name} (rms_eps={args.rms_eps})")

    pin = torch.cuda.is_available()
    tr_loader = DataLoader(
        TensorDataset(ampl_t[train_idx]),
        batch_size=args.batch_size, shuffle=True, pin_memory=pin,
    )
    va_loader = DataLoader(
        TensorDataset(ampl_t[val_idx]),
        batch_size=args.val_batch_size, shuffle=False, pin_memory=pin,
    )

    exec_model = ae_amp if args.no_compile else compile_model(ae_amp, "Narrow_IRMAE_Amp")

    # Single SOAP optimizer
    param_groups = [
        {"params": list(ae_amp.e.parameters()) + list(ae_amp.d.parameters()), "weight_decay": args.weight_decay},
        {"params": list(ae_amp.lm.parameters()), "weight_decay": 0.0},
    ]
    optimizer = opt_add.SOAP(
        param_groups, lr=args.lr, betas=(0.95, 0.95), shampoo_beta=0.99,
        weight_decay=args.weight_decay, precondition_frequency=PRECONDITION_FREQ,
        merge_dims=False, eps=SOAP_EPS,
    )
    print(f"Optimizer: SOAP (enc/dec wd={args.weight_decay:.1e}, lm wd=0.0)")

    steps_per_ep = len(tr_loader)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = args.warmup_epochs * steps_per_ep
    log_every = max(1, args.epochs // 30)

    best_val = float("inf")
    best_state = None
    tr_hist, va_hist, lr_hist = [], [], []
    global_step = 0

    print(f"\n--- Training Amplitude Narrow IRMAE | epochs={args.epochs} (warmup={args.warmup_epochs}) | "
          f"B={args.batch_size} | lr={args.lr:.1e}->{args.min_lr:.1e} | grad_clip={args.grad_clip} ---")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        exec_model.train(True)
        tr_sum = 0.0
        for (amp_b,) in tr_loader:
            cur_lr = lr_at_step(global_step, warmup_steps, total_steps, args.lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)

            amp_b = amp_b.to(device, non_blocking=True)

            loss = loss_fn(exec_model(amp_b), amp_b)
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(ae_amp.parameters(), args.grad_clip)
            optimizer.step()

            tr_sum += float(loss.item()) * len(amp_b)
            global_step += 1

        tr_loss = tr_sum / len(tr_loader.dataset)

        exec_model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for (amp_b,) in va_loader:
                amp_b = amp_b.to(device, non_blocking=True)
                va_sum += float(loss_fn(exec_model(amp_b), amp_b).item()) * len(amp_b)
        va_loss = va_sum / len(va_loader.dataset)

        tr_hist.append(tr_loss)
        va_hist.append(va_loss)
        lr_hist.append(cur_lr)

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in ae_amp.state_dict().items()}

        if epoch == 1 or epoch % log_every == 0 or epoch == args.epochs:
            gap_ratio = va_loss / max(tr_loss, 1e-30)
            print(
                f"  Epoch {epoch:4d}/{args.epochs} | train={tr_loss:.4e} (≈MM {0.5*tr_loss**2:.2e}) | "
                f"val={va_loss:.4e} (≈MM {0.5*va_loss**2:.2e}) | gap={gap_ratio:.2f}x | lr={cur_lr:.2e}"
            )

    print(f"--- Finished in {time.time() - t0:.1f}s (best val={best_val:.4e}, ≈MM {0.5*best_val**2:.2e}) ---")

    if best_state is not None:
        ae_amp.load_state_dict(best_state)

    # Full test evaluation + 2048-sample train evaluation
    diag_test = evaluate_amp_model(
        ae_amp,
        ampl_t[test_idx], data["ph_test_true"], data["h_test_true"],
        args.val_batch_size, device, args.overlap_eps,
    )
    diag_tr_chk = evaluate_amp_model(
        ae_amp,
        ampl_t[tr_chk_idx], data["ph_tr_chk"], data["h_tr_chk"],
        args.val_batch_size, device, args.overlap_eps,
    )

    mm_te = diag_test["mm"]
    mm_tr = diag_tr_chk["mm"]
    print(
        f"\n[Test Eval] Amp-Only Mismatch | med={np.median(mm_te):.3e} | mean={np.mean(mm_te):.3e} | "
        f"p95={np.percentile(mm_te, 95):.3e} | p99={np.percentile(mm_te, 99):.3e} | max={np.max(mm_te):.3e} | "
        f"<1e-6={np.mean(mm_te<1e-6)*100:.1f}% | <1e-7={np.mean(mm_te<1e-7)*100:.1f}% | <1e-8={np.mean(mm_te<1e-8)*100:.1f}%"
    )
    print(
        f"[Overfit Check] Train med={np.median(mm_tr):.3e} vs Test med={np.median(mm_te):.3e} ({np.median(mm_te)/max(np.median(mm_tr),1e-30):.2f}x) | "
        f"Train p95={np.percentile(mm_tr,95):.3e} vs Test p95={np.percentile(mm_te,95):.3e} ({np.percentile(mm_te,95)/max(np.percentile(mm_tr,95),1e-30):.2f}x)"
    )
    print(
        f"[IRMAE Latent] eff_rank={diag_test['eff_rank']:.2f} | "
        f"W_eff min/max sv={diag_test['s_w_norm'][-1]:.2e} | "
        f"Merger amp mismatch share={diag_test['zone_shares'][2]:.1f}%"
    )

    ckpt_path = f"model_weights/{title}_amp_irmae_best.pt"
    pdf_path = f"runs/{title}_amp_plots.pdf"
    npz_path = f"runs/{title}_amp_mismatches.npz"
    csv_path = f"runs/{title}_amp_metrics.csv"

    meta = {
        "title": title,
        "arch": "irmae_amp_raw",
        "target": "amplitude_raw",
        "dataset": args.dataset,
        "q_min": args.q_min,
        "q_max": args.q_max,
        "sample_len": sample_len,
        "labels": data["n_labels"],
        "latent_dim": args.latent_dim,
        "ae_neurons": args.ae_neurons,
        "lm_layers": args.lm_layers,
        "optimizer": "soap",
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "loss": loss_name,
        "loss_type": args.loss,
        "rms_eps": args.rms_eps,
        "l1_weight": args.l1_weight,
        "l1_mode": args.l1_mode,
        "l1_beta": args.l1_beta,
        "log_eps": args.log_eps,
        "f64": True,
    }
    torch.save({**meta, "ae_amp": ae_amp.state_dict()}, ckpt_path)
    np.savez_compressed(npz_path, test_amp_mm=mm_te, train_sub_amp_mm=mm_tr)
    pd.DataFrame({
        "epoch": np.arange(1, len(tr_hist) + 1),
        "train_loss": tr_hist,
        "val_loss": va_hist,
        "lr": lr_hist,
    }).to_csv(csv_path, index=False)
    save_amp_report_pdf(pdf_path, diag_test, mm_tr, tr_hist, va_hist, lr_hist, title, loss_type=args.loss)

    print("\nSaved Amplitude-Only IRMAE artifacts:")
    print(f"  - {ckpt_path}")
    print(f"  - {pdf_path}")
    print(f"  - {npz_path}")
    print(f"  - {csv_path}")


if __name__ == "__main__":
    main()
