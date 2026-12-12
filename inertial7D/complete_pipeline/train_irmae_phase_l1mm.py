#!/usr/bin/env python3
"""
Phase-Only Narrow IRMAE Stage 1 Autoencoder (l=4, float64) with
Energy-Weighted L1 + Exact Log Phase Mismatch Loss (using Ground-Truth Amplitude).

Exact counterpart to train_irmae_phase.py designed to test the L1 + log-mismatch
objective fairly while avoiding every avoidable numerical/optimization pitfall:
  1. Exact Phase-Only Mismatch (GT amplitude A_true, no FFT overhead or 1-ov cancellation):
       MM_phase_i = 2 * sum_t w_{i,t} * sin^2((phi_pred_{i,t} - phi_true_{i,t}) / 2)
     where w_{i,t} = A_{i,t}^2 / sum_s A_{i,s}^2.
     By Parseval's theorem (TasosOverlapTorch has flat PSD S_n=1 and no t0/phi0 shift),
     this is mathematically identical to 1 - TasosOverlapTorch(h_true, A_true * exp(-i phi_pred))
     down to ~1e-15 (verified at startup), while staying strictly >= 0 with full float64
     precision down to ~1e-30 (no catastrophic cancellation near overlap=1, no dead clamp).
  2. Energy-Weighted L1 + Log Mismatch:
       L = mean_i log(MM_phase_i + log_eps) + l1_weight * mean_i sum_t w_{i,t} * SmoothL1_beta(dphi_{i,t})
     - Shares the same physical energy weights w_{i,t} as mismatch (zero wasted bottleneck
       capacity on zero-energy ringdown samples; --l1_mode unweighted also available).
     - Natural self-switching crossover at RMS(dphi) ~ 2 / l1_weight:
       * Default l1_weight=10.0 -> crossover at RMS ~ 0.2 rad (MM ~ 2e-2):
         - Early epochs & extreme tail (> 2e-2): L1 dominates -> prevents 2*pi phase wrapping
           and rescues the ~195 amplitude-dip tail waveforms that pure log(MM) down-weights.
         - Bulk (< 1e-6): log(MM) gradient scales as 2/RMS (~4400*w_t at 1e-7) vs L1 (10*w_t),
           so log(MM) automatically dominates 440:1 with virtually zero bulk precision floor.
     - Tiny SmoothL1 beta=1e-5 rad removes kink chatter near 0 while staying exact L1 above
       1e-5 rad (well below the 1e-7 mismatch budget of ~3.2e-4 rad).
  3. Architecture & Optimization:
     - Narrow IRMAE (n=192, z=32, lm_layers=4), direct standardized unwrapped phase, float64,
       exact 80/10/10 split (seed=42), single SOAP optimizer (wd=1e-4 enc/dec, 0.0 on lm),
       50-epoch linear warmup + CosineAnnealingLR + grad_clip=1.0.

Intended Log-Mismatch + SmoothL1 Training Run (loss is always LogMM + SmoothL1 here):
  python inertial7D/complete_pipeline/train_irmae_phase_l1mm.py \\
    --title irmae_l4_ph_mml1 \\
    --l1_weight 10.0 --l1_mode weighted --l1_beta 1e-5 --log_eps 1e-11 \\
    --latent_dim 32 --ae_neurons 192 --lm_layers 4 \\
    --batch_size 512 --epochs 3000 --lr 1e-3 --min_lr 1e-7 --weight_decay 1e-4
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from models_mlp import LinearMatrices, NarrowDecoder, NarrowEncoder, irmae
from utils_inertial7d import (
    PRECONDITION_FREQ,
    SOAP_EPS,
    TasosOverlapTorch,
    compile_model,
    configure_precision,
    wave_to_phase,
)

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def parse_args():
    p = argparse.ArgumentParser(
        description="Phase-Only Narrow IRMAE (l=4) with L1 + Exact Log-Mismatch Loss (GT Amplitude, f64)"
    )
    p.add_argument("--title", type=str, default=None, help="Run prefix for checkpoints and plots")
    p.add_argument("--dataset", type=str, default="datasets/NRSur7dq4v2_dataset.hdf")
    p.add_argument("--max_samples", type=int, default=None, help="Optional cap on loaded samples")
    p.add_argument("--q_min", type=float, default=None, help="Optional minimum mass ratio q filter")
    p.add_argument("--q_max", type=float, default=None, help="Optional maximum mass ratio q filter")

    # Narrow IRMAE architecture
    p.add_argument("--latent_dim", type=int, default=32, help="Latent dimension (default: 32)")
    p.add_argument("--ae_neurons", type=int, default=192, help="NarrowEncoder/NarrowDecoder width unit n (default: 192)")
    p.add_argument("--lm_layers", type=int, default=4, help="Number of bias-free IRMAE linear matrices (default: 4)")

    # Loss hyperparameters (L1 + exact log phase mismatch)
    p.add_argument("--l1_weight", type=float, default=10.0,
                   help="Weight on L1 phase term (default: 10.0 -> tail/bulk crossover at MM~2e-2)")
    p.add_argument("--l1_end_weight", type=float, default=None,
                   help="Optional cosine-annealed final L1 weight (default: None = constant l1_weight)")
    p.add_argument("--l1_mode", type=str, default="weighted", choices=["weighted", "unweighted"],
                   help="Time weighting for L1 term: 'weighted' (A^2/||A||^2, default) or 'unweighted' (uniform over t)")
    p.add_argument("--l1_beta", type=float, default=1e-5,
                   help="SmoothL1 transition beta in rad; 0.0 = exact |dphi| (default: 1e-5)")
    p.add_argument("--log_eps", type=float, default=1e-11,
                   help="Floor eps inside log(MM_phase + eps) (default: 1e-11)")
    p.add_argument("--overlap_eps", type=float, default=1e-30,
                   help="eps for TasosOverlapTorch evaluation (default: 1e-30)")

    # Optimization & regularization (identical to train_irmae_phase.py)
    p.add_argument("--batch_size", type=int, default=512, help="Training batch size (default: 512)")
    p.add_argument("--val_batch_size", type=int, default=2048, help="Validation/test batch size (default: 2048)")
    p.add_argument("--epochs", type=int, default=3000, help="Total training epochs (default: 3000)")
    p.add_argument("--warmup_epochs", type=int, default=50, help="Linear LR warmup epochs (default: 50)")
    p.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate (default: 1e-3)")
    p.add_argument("--min_lr", type=float, default=1e-7, help="Cosine final learning rate (default: 1e-7)")
    p.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay on encoder/decoder (default: 1e-4)")
    p.add_argument("--grad_clip", type=float, default=1.0, help="Global gradient norm clip; <=0 disables (default: 1.0)")
    p.add_argument("--input_noise", type=float, default=0.0, help="Optional Gaussian jitter std on normalized phase input (default: 0.0)")
    p.add_argument("--no_compile", action="store_true", help="Disable torch.compile")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Hybrid Loss: Exact Log Phase Mismatch (GT Amplitude) + L1
# ---------------------------------------------------------------------------
class L1LogPhaseMismatchLoss(nn.Module):
    """Exact phase-only log-mismatch (using GT amplitude) + L1 phase error.

    Exact phase-only mismatch for h_true = A * exp(-i phi_true), h_pred = A * exp(-i phi_pred):
        MM_phase_i = 1 - sum_t w_{i,t} cos(dphi_{i,t})
                   = 2 * sum_t w_{i,t} sin^2(dphi_{i,t} / 2)
    where w_{i,t} = A_{i,t}^2 / sum_s A_{i,s}^2.

    Total loss:
        L = mean_i log(MM_phase_i + log_eps) + l1_weight * L1_term(dphi)
    """

    def __init__(
        self,
        mu_ph: torch.Tensor,
        sd_ph: torch.Tensor,
        l1_weight: float = 10.0,
        l1_mode: str = "weighted",
        l1_beta: float = 1e-5,
        log_eps: float = 1e-11,
    ):
        super().__init__()
        self.register_buffer("mu_ph", mu_ph.detach().to(torch.float64).view(1, -1))
        self.register_buffer("sd_ph", sd_ph.detach().to(torch.float64).view(1, -1))
        self.l1_weight = float(l1_weight)
        self.l1_mode = str(l1_mode)
        self.l1_beta = float(l1_beta)
        self.log_eps = float(log_eps)

    def denorm_phase(self, ph_norm: torch.Tensor) -> torch.Tensor:
        ph = ph_norm.to(torch.float64) * self.sd_ph + self.mu_ph
        # Pin t=0 identically to 0.0 rad (matches phase-zeroed waveforms)
        return torch.cat([torch.zeros_like(ph[:, :1]), ph[:, 1:]], dim=-1)

    def components(
        self,
        pred_norm: torch.Tensor,
        true_ph: torch.Tensor,
        w_energy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_ph = self.denorm_phase(pred_norm)
        dphi = pred_ph - true_ph.to(torch.float64)
        w = w_energy.to(torch.float64)

        # Exact phase-only waveform mismatch (Parseval-identical to 1 - TasosOverlapTorch)
        mm_exact = 2.0 * (w * torch.sin(0.5 * dphi).pow(2)).sum(dim=-1)
        log_mm = torch.log(mm_exact + self.log_eps).mean()

        # L1 (or SmoothL1 with tiny beta) on physical phase residuals (rad)
        if self.l1_beta > 0.0:
            elem_l1 = F.smooth_l1_loss(pred_ph, true_ph.to(torch.float64), beta=self.l1_beta, reduction="none")
        else:
            elem_l1 = dphi.abs()

        if self.l1_mode == "weighted":
            l1_term = (w * elem_l1).sum(dim=-1).mean()
        else:
            l1_term = elem_l1.mean()

        return log_mm, l1_term

    def forward(
        self,
        pred_norm: torch.Tensor,
        true_ph: torch.Tensor,
        w_energy: torch.Tensor,
        l1_weight: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_l1 = self.l1_weight if l1_weight is None else float(l1_weight)
        log_mm, l1_term = self.components(pred_norm, true_ph, w_energy)
        total = log_mm + w_l1 * l1_term
        return total, log_mm, l1_term


# ---------------------------------------------------------------------------
# Dataset Loader (Direct Unwrapped Phase, Exact 80/10/10 seed=42 Split)
# ---------------------------------------------------------------------------
def load_phase_dataset(
    filepath: str,
    max_samples: int | None,
    save_norm_path: str,
    seed: int = 42,
    q_min: float | None = None,
    q_max: float | None = None,
):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at '{filepath}'")

    print(f"Loading '{filepath}' (direct unwrapped phase)...")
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
            params_np = params_ds[valid_idx].astype(np.float64)
        else:
            n_samples = n_base
            valid_idx = np.arange(n_base)
            train_idx, val_idx, test_idx = h5_train, h5_val, h5_test
            params_np = params_ds[:n_samples].astype(np.float64)

        ampl_np = np.empty((n_samples, sample_len), dtype=np.float64)
        phase_np = np.empty((n_samples, sample_len), dtype=np.float64)

        chunk_size = 10000
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            if q_min is not None or q_max is not None:
                w = wf_ds[valid_idx[start:end]]
            else:
                w = wf_ds[start:end]
            ampl_np[start:end] = np.abs(w).astype(np.float64)
            phase_np[start:end] = wave_to_phase(w).astype(np.float64)

    print(f"Loaded {n_samples:,} waveforms (len={sample_len}, labels={n_labels}).")
    print(f"Splits: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}")

    # Train-only per-timestep phase standardization (t=0 has std=0 -> safe scale=1.0)
    mu_ph = np.zeros(sample_len, dtype=np.float64)
    sq_ph = np.zeros(sample_len, dtype=np.float64)
    for s in range(0, len(train_idx), 5000):
        blk = phase_np[train_idx[s:s + 5000]]
        mu_ph += blk.sum(axis=0)
        sq_ph += (blk ** 2).sum(axis=0)
    mu_ph /= len(train_idx)
    sd_ph_raw = np.sqrt(np.maximum(sq_ph / len(train_idx) - mu_ph ** 2, 0.0))
    sd_ph = np.where(sd_ph_raw < 1e-8, 1.0, sd_ph_raw)
    mu_ph[0] = 0.0
    sd_ph[0] = 1.0

    p_mu = params_np[train_idx].mean(axis=0, keepdims=True)
    p_sd = np.maximum(params_np[train_idx].std(axis=0, keepdims=True), 1e-8)

    os.makedirs(os.path.dirname(save_norm_path) or ".", exist_ok=True)
    np.savez(save_norm_path, mu_ph=mu_ph, sd_ph=sd_ph, p_mu=p_mu, p_sd=p_sd)
    print(f"Saved phase normalization params: {save_norm_path}")

    # Build normalized phase inputs and precomputed energy weights w_t = A_t^2 / sum(A^2)
    phase_norm_np = np.empty_like(phase_np)
    w_energy_np = np.empty_like(ampl_np)
    for s in range(0, n_samples, 5000):
        e = min(s + 5000, n_samples)
        pn = (phase_np[s:e] - mu_ph) / sd_ph
        pn[:, 0] = 0.0
        phase_norm_np[s:e] = pn
        a2 = ampl_np[s:e] ** 2
        w_energy_np[s:e] = a2 / np.maximum(a2.sum(axis=-1, keepdims=True), 1e-30)

    # Exact complex ground-truth waveforms on test split
    with h5py.File(filepath, "r") as f:
        wf_ds = f["Waveforms"]
        h5_test_idx = valid_idx[test_idx]
        order = np.argsort(h5_test_idx)
        inv_order = np.argsort(order)
        h_test_np = wf_ds[h5_test_idx[order]][inv_order]
        h_test_true = torch.from_numpy(h_test_np).to(torch.complex128)
        h_test_true = h_test_true * torch.exp(-1j * torch.angle(h_test_true[:, :1]))

    # Verify exact equivalence between 2*sum(w*sin^2(dphi/2)) and 1 - TasosOverlapTorch
    n_chk = min(256, len(test_idx))
    idx_chk = test_idx[:n_chk]
    amp_chk = torch.from_numpy(ampl_np[idx_chk])
    ph_chk = torch.from_numpy(phase_np[idx_chk])
    w_chk = torch.from_numpy(w_energy_np[idx_chk])
    rng_chk = torch.Generator().manual_seed(0)
    dphi_pert = 0.3 * torch.randn(ph_chk.shape, generator=rng_chk, dtype=torch.float64)
    dphi_pert[:, 0] = 0.0
    hp_pert = torch.polar(amp_chk, -(ph_chk + dphi_pert))
    mm_fft = 1.0 - TasosOverlapTorch(h_test_true[:n_chk], hp_pert, eps=1e-30)
    mm_trig = 2.0 * (w_chk * torch.sin(0.5 * dphi_pert).pow(2)).sum(dim=-1)
    max_diff = (mm_fft - mm_trig).abs().max().item()
    print(f"Verified exact trig mismatch vs FFT TasosOverlapTorch ({n_chk} waves): max |diff| = {max_diff:.3e}")

    return {
        "sample_len": sample_len,
        "n_labels": n_labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "ampl_t": torch.from_numpy(ampl_np),
        "phase_t": torch.from_numpy(phase_np),
        "phase_norm_t": torch.from_numpy(phase_norm_np),
        "w_energy_t": torch.from_numpy(w_energy_np),
        "h_test_true": h_test_true,
        "mu_ph": mu_ph,
        "sd_ph": sd_ph,
    }


# ---------------------------------------------------------------------------
# Schedules: LR (Warmup + Cosine) & Optional L1 Weight Cosine Schedule
# ---------------------------------------------------------------------------
def lr_at_step(step: int, warmup_steps: int, total_steps: int, peak_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    prog = min(max((step - warmup_steps) / denom, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def l1_weight_at_epoch(epoch: int, total_epochs: int, start_w: float, end_w: float | None) -> float:
    if end_w is None or total_epochs <= 1:
        return start_w
    prog = min(max((epoch - 1) / float(total_epochs - 1), 0.0), 1.0)
    return end_w + 0.5 * (start_w - end_w) * (1.0 + math.cos(math.pi * prog))


# ---------------------------------------------------------------------------
# Evaluation & Diagnostic PDF Report
# ---------------------------------------------------------------------------
def evaluate_phase_model(
    model: irmae,
    loss_fn: L1LogPhaseMismatchLoss,
    ph_norm_t: torch.Tensor,
    ph_true_t: torch.Tensor,
    ampl_t: torch.Tensor,
    h_true_t: torch.Tensor,
    batch_size: int,
    device: torch.device,
    overlap_eps: float,
) -> dict:
    model.eval()
    lat_fn = nn.Sequential(model.e, model.lm).eval()
    mms, ph_errs, mm_dens_list, zs = [], [], [], []

    with torch.no_grad():
        for s in range(0, len(ph_norm_t), batch_size):
            x = ph_norm_t[s:s + batch_size].to(device)
            pt = ph_true_t[s:s + batch_size].to(device)
            amp = ampl_t[s:s + batch_size].to(device)
            ht = h_true_t[s:s + batch_size].to(device)

            pred_norm = model(x)
            pred_ph = loss_fn.denorm_phase(pred_norm)
            hp = torch.polar(amp, -pred_ph)

            ov = TasosOverlapTorch(ht, hp, eps=overlap_eps)
            mms.append(torch.clamp(1.0 - ov, min=0.0).cpu().numpy())

            dph = pred_ph - pt
            ph_errs.append(dph.abs().cpu().numpy().astype(np.float32))
            w = amp.pow(2)
            w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            mm_dens_list.append((2.0 * w * torch.sin(0.5 * dph).pow(2)).cpu().numpy().astype(np.float32))
            zs.append(lat_fn(x).cpu().numpy())

    mm = np.concatenate(mms).astype(np.float64)
    ph_err = np.concatenate(ph_errs, axis=0)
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
        "ph_med": np.median(ph_err, axis=0),
        "ph_p95": np.percentile(ph_err, 95, axis=0),
        "zone_shares": zone_shares,
        "z": z,
        "z_stds": z.std(axis=0),
        "s_cov_norm": (s_z ** 2) / max(float(s_z[0] ** 2), 1e-30),
        "eff_rank": eff_rank,
        "s_w_norm": s_w / max(float(s_w[0]), 1e-30),
    }


def save_phase_report_pdf(
    pdf_path: str,
    diag_test: dict,
    mm_train: np.ndarray,
    tr_logmm,
    va_logmm,
    tr_l1,
    va_l1,
    lr_hist,
    title: str,
):
    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
    mm_te = diag_test["mm"]

    with PdfPages(pdf_path) as pdf:
        # Page 1: Phase-Only Mismatch Histogram (Train vs Test + 1e-7 Target)
        all_v = np.concatenate([np.maximum(mm_te, 1e-12), np.maximum(mm_train, 1e-12)])
        lo = min(np.floor(np.log10(all_v.min())) - 0.3, -8.5)
        hi = max(np.ceil(np.log10(all_v.max())) + 0.3, -2.0)
        bins = np.logspace(lo, hi, 70)

        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        ax.hist(np.maximum(mm_train, 1e-12), bins=bins, density=True, histtype="step", lw=1.8, color="#2ca02c",
                label=f"Train subset (med={np.median(mm_train):.2e}, p95={np.percentile(mm_train,95):.2e})")
        ax.hist(np.maximum(mm_te, 1e-12), bins=bins, density=True, alpha=0.55, color="#1f77b4", edgecolor="#172b4d",
                label=f"Test set (med={np.median(mm_te):.2e}, p95={np.percentile(mm_te,95):.2e})")
        ax.axvline(np.median(mm_te), color="#d62728", lw=2.0, label=f"Test Median: {np.median(mm_te):.2e}")
        ax.axvline(1e-7, color="black", ls="--", lw=1.8, label="Target: 1e-7")
        ax.set_xscale("log")
        ax.set_xlabel("Phase-Only Waveform Mismatch (True Amp + Pred Phase)", fontweight="bold")
        ax.set_ylabel("Density", fontweight="bold")
        ax.set_title(f"Phase-Only Narrow IRMAE (L1 + LogMM) — {title}", fontweight="bold")
        stats_txt = (
            f"Test N:   {len(mm_te)}\n"
            f"Median:   {np.median(mm_te):.2e}\n"
            f"p95:      {np.percentile(mm_te, 95):.2e}\n"
            f"p99:      {np.percentile(mm_te, 99):.2e}\n"
            f"Max:      {np.max(mm_te):.2e}\n"
            f"< 1e-6:   {np.mean(mm_te < 1e-6)*100:.1f}%\n"
            f"< 1e-7:   {np.mean(mm_te < 1e-7)*100:.1f}%"
        )
        ax.text(0.03, 0.95, stats_txt, transform=ax.transAxes, va="top", fontsize=9, fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.4", edgecolor="#1f77b4", facecolor="#f4f7fb", alpha=0.92))
        ax.grid(True, which="both", ls="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.5)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 2: Time-Resolved Phase Error & Energy-Weighted Mismatch Share
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        t = np.arange(1, len(diag_test["ph_med"]))
        axes[0].semilogy(t, np.maximum(diag_test["ph_med"][1:], 1e-12), color="#1f77b4", lw=1.8, label="Median |dphi| (rad)")
        axes[0].semilogy(t, np.maximum(diag_test["ph_p95"][1:], 1e-12), color="#d62728", lw=1.2, ls="--", label="p95 |dphi| (rad)")
        axes[0].axhline(3.2e-4, color="black", ls=":", lw=1.3, label="1e-7 budget (~3.2e-4 rad)")
        axes[0].axvline(1850, color="gray", ls=":", lw=1.0); axes[0].axvline(2020, color="gray", ls=":", lw=1.0)
        axes[0].set_xlabel("Time Sample Index"); axes[0].set_ylabel("|phi_pred - phi_true| (rad)")
        axes[0].set_title("Phase Error Over Time", fontweight="bold")
        axes[0].grid(True, which="both", ls="--", alpha=0.3); axes[0].legend(fontsize=8)

        z_lbls = ["Early Inspiral\n[0:1000)", "Late Inspiral\n[1000:1850)", "Merger\n[1850:2020)", "Ringdown\n[2020:2048)"]
        bars = axes[1].bar(z_lbls, diag_test["zone_shares"], color="#d62728", alpha=0.85)
        for b, v in zip(bars, diag_test["zone_shares"]):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
        axes[1].set_ylim(0, max(diag_test["zone_shares"]) + 12)
        axes[1].set_ylabel("% of Actual Phase Mismatch")
        axes[1].set_title("Energy-Weighted Mismatch Share by Stage", fontweight="bold")
        axes[1].grid(True, axis="y", ls="--", alpha=0.3)
        fig.suptitle(f"Where Is the Phase Error? — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 3: IRMAE Latent Space Health (Std, Covariance Spectrum, W_eff Singular Values)
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
        dims = np.arange(len(diag_test["z_stds"]))
        axes[0].semilogy(dims, np.maximum(diag_test["z_stds"], 1e-12), marker="o", ms=3.5, color="#1f77b4")
        axes[0].axhline(1e-3, color="red", ls="--", lw=1.0)
        axes[0].set_title(f"Latent Std per Dim (dead={(diag_test['z_stds']<1e-3).sum()})", fontweight="bold")
        axes[0].set_xlabel("Latent Dim"); axes[0].set_ylabel("Std across Test Set")
        axes[0].grid(True, which="both", ls="--", alpha=0.3)

        sv_idx = np.arange(1, len(diag_test["s_cov_norm"]) + 1)
        axes[1].semilogy(sv_idx, np.maximum(diag_test["s_cov_norm"], 1e-14), marker="o", ms=3.5, color="#1f77b4")
        axes[1].set_title(f"Latent Covariance Spectrum (eff_rank={diag_test['eff_rank']:.2f})", fontweight="bold")
        axes[1].set_xlabel("Singular Value Index"); axes[1].set_ylabel("s_i^2 / s_0^2")
        axes[1].grid(True, which="both", ls="--", alpha=0.3)

        axes[2].semilogy(sv_idx, np.maximum(diag_test["s_w_norm"], 1e-14), marker="s", ms=3.5, color="#d62728")
        axes[2].set_title("IRMAE Linear Stack W_eff Singular Values", fontweight="bold")
        axes[2].set_xlabel("Singular Value Index"); axes[2].set_ylabel("s_i(W_eff) / s_0(W_eff)")
        axes[2].grid(True, which="both", ls="--", alpha=0.3)
        fig.suptitle(f"IRMAE Latent Space Diagnostics — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 4: Training Curves (Exact Log-Mismatch & L1 Term)
        ep = np.arange(1, len(tr_logmm) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        axes[0].semilogy(ep, np.exp(tr_logmm), color="#1f77b4", lw=1.4, label="Train gmean exact MM")
        axes[0].semilogy(ep, np.exp(va_logmm), color="#d62728", lw=1.4, label="Val gmean exact MM")
        axes[0].axhline(1e-7, color="black", ls="--", lw=1.4, label="Target: 1e-7")
        ax_lr = axes[0].twinx()
        ax_lr.semilogy(ep, lr_hist, color="gray", ls=":", lw=1.0, alpha=0.8, label="LR")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("exp(mean log(MM + eps))")
        axes[0].set_title("Geometric-Mean Exact Phase Mismatch", fontweight="bold")
        axes[0].grid(True, which="both", ls="--", alpha=0.3)
        lns = axes[0].get_lines() + ax_lr.get_lines()
        axes[0].legend(lns, [l.get_label() for l in lns], loc="upper right", fontsize=8)

        axes[1].semilogy(ep, np.maximum(tr_l1, 1e-12), color="#1f77b4", lw=1.4, label="Train L1 (rad)")
        axes[1].semilogy(ep, np.maximum(va_l1, 1e-12), color="#d62728", lw=1.4, label="Val L1 (rad)")
        axes[1].axhline(3.2e-4, color="black", ls="--", lw=1.2, label="1e-7 budget (~3.2e-4 rad)")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Phase L1 Component (rad)")
        axes[1].set_title("Phase L1 Term (Tail / Unwrap Anchor)", fontweight="bold")
        axes[1].grid(True, which="both", ls="--", alpha=0.3); axes[1].legend(fontsize=8)
        fig.suptitle(f"Training Curves (L1 + LogMM) — {title}", fontweight="bold")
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

    title = args.title or f"IRMAE_Phase_L1MM_z{args.latent_dim}_l{args.lm_layers}_{datetime.now().strftime('%Y%m%d_%H%M')}"
    os.makedirs("model_weights", exist_ok=True)
    os.makedirs("runs", exist_ok=True)
    norm_path = f"model_weights/{title}_phase_norm_params.npz"

    data = load_phase_dataset(args.dataset, args.max_samples, norm_path, q_min=args.q_min, q_max=args.q_max)
    sample_len = data["sample_len"]
    train_idx, val_idx, test_idx = data["train_idx"], data["val_idx"], data["test_idx"]
    phase_norm_t = data["phase_norm_t"]
    phase_t = data["phase_t"]
    w_energy_t = data["w_energy_t"]
    ampl_t = data["ampl_t"]

    mu_ph_t = torch.from_numpy(data["mu_ph"]).to(device=device, dtype=dtype)
    sd_ph_t = torch.from_numpy(data["sd_ph"]).to(device=device, dtype=dtype)

    # Build Narrow IRMAE Phase Autoencoder (default l=4)
    ae_phase = irmae(
        NarrowEncoder(sample_len, args.latent_dim, n=args.ae_neurons),
        LinearMatrices(args.latent_dim, args.lm_layers),
        NarrowDecoder(sample_len, args.latent_dim, n=args.ae_neurons),
    ).to(device=device, dtype=dtype)

    n_total_params = sum(p.numel() for p in ae_phase.parameters())
    n_lm_params = sum(p.numel() for p in ae_phase.lm.parameters())
    print(f"Model: Narrow IRMAE (n={args.ae_neurons}, z={args.latent_dim}, lm_layers={args.lm_layers}) | "
          f"total={n_total_params:,} params (lm={n_lm_params:,})")

    loss_fn = L1LogPhaseMismatchLoss(
        mu_ph_t,
        sd_ph_t,
        l1_weight=args.l1_weight,
        l1_mode=args.l1_mode,
        l1_beta=args.l1_beta,
        log_eps=args.log_eps,
    ).to(device=device)
    print(
        f"Loss: log(MM_phase + {args.log_eps:.1e}) + {args.l1_weight:g} * L1({args.l1_mode}, beta={args.l1_beta:.1e})"
        + (f" -> {args.l1_end_weight:g} (cosine)" if args.l1_end_weight is not None else " (constant)")
    )

    pin = torch.cuda.is_available()
    tr_loader = DataLoader(
        TensorDataset(phase_norm_t[train_idx], phase_t[train_idx], w_energy_t[train_idx]),
        batch_size=args.batch_size, shuffle=True, pin_memory=pin,
    )
    va_loader = DataLoader(
        TensorDataset(phase_norm_t[val_idx], phase_t[val_idx], w_energy_t[val_idx]),
        batch_size=args.val_batch_size, shuffle=False, pin_memory=pin,
    )

    exec_model = ae_phase if args.no_compile else compile_model(ae_phase, "Narrow_IRMAE_Phase_L1MM")

    # Single SOAP optimizer (weight decay on encoder/decoder, 0 on bias-free IRMAE linear matrices)
    param_groups = [
        {"params": list(ae_phase.e.parameters()) + list(ae_phase.d.parameters()), "weight_decay": args.weight_decay},
        {"params": list(ae_phase.lm.parameters()), "weight_decay": 0.0},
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
    tr_tot_hist, va_tot_hist = [], []
    tr_logmm_hist, va_logmm_hist = [], []
    tr_l1_hist, va_l1_hist = [], []
    lr_hist, l1w_hist = [], []
    global_step = 0

    print(f"\n--- Training Phase Narrow IRMAE (L1 + LogMM) | epochs={args.epochs} (warmup={args.warmup_epochs}) | "
          f"B={args.batch_size} | lr={args.lr:.1e}->{args.min_lr:.1e} | grad_clip={args.grad_clip} ---")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        cur_l1_w = l1_weight_at_epoch(epoch, args.epochs, args.l1_weight, args.l1_end_weight)
        exec_model.train(True)
        tr_tot_sum, tr_logmm_sum, tr_l1_sum = 0.0, 0.0, 0.0

        for x_b, ph_b, w_b in tr_loader:
            cur_lr = lr_at_step(global_step, warmup_steps, total_steps, args.lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)

            x_b = x_b.to(device, non_blocking=True)
            ph_b = ph_b.to(device, non_blocking=True)
            w_b = w_b.to(device, non_blocking=True)

            if args.input_noise > 0.0:
                x_in = x_b + args.input_noise * torch.randn_like(x_b)
                x_in[:, 0] = 0.0
            else:
                x_in = x_b

            loss, log_mm, l1_val = loss_fn(exec_model(x_in), ph_b, w_b, l1_weight=cur_l1_w)
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(ae_phase.parameters(), args.grad_clip)
            optimizer.step()

            bs = len(x_b)
            tr_tot_sum += float(loss.item()) * bs
            tr_logmm_sum += float(log_mm.item()) * bs
            tr_l1_sum += float(l1_val.item()) * bs
            global_step += 1

        n_tr = len(tr_loader.dataset)
        tr_tot = tr_tot_sum / n_tr
        tr_logmm = tr_logmm_sum / n_tr
        tr_l1 = tr_l1_sum / n_tr

        exec_model.eval()
        va_tot_sum, va_logmm_sum, va_l1_sum = 0.0, 0.0, 0.0
        with torch.no_grad():
            for x_b, ph_b, w_b in va_loader:
                x_b = x_b.to(device, non_blocking=True)
                ph_b = ph_b.to(device, non_blocking=True)
                w_b = w_b.to(device, non_blocking=True)
                v_loss, v_logmm, v_l1 = loss_fn(exec_model(x_b), ph_b, w_b, l1_weight=cur_l1_w)
                bs = len(x_b)
                va_tot_sum += float(v_loss.item()) * bs
                va_logmm_sum += float(v_logmm.item()) * bs
                va_l1_sum += float(v_l1.item()) * bs

        n_va = len(va_loader.dataset)
        va_tot = va_tot_sum / n_va
        va_logmm = va_logmm_sum / n_va
        va_l1 = va_l1_sum / n_va

        tr_tot_hist.append(tr_tot)
        va_tot_hist.append(va_tot)
        tr_logmm_hist.append(tr_logmm)
        va_logmm_hist.append(va_logmm)
        tr_l1_hist.append(tr_l1)
        va_l1_hist.append(va_l1)
        lr_hist.append(cur_lr)
        l1w_hist.append(cur_l1_w)

        # Select best checkpoint using final-weight objective (safe even if l1_weight is annealed)
        eval_w = args.l1_weight if args.l1_end_weight is None else args.l1_end_weight
        val_score = va_logmm + eval_w * va_l1
        if val_score < best_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in ae_phase.state_dict().items()}

        if epoch == 1 or epoch % log_every == 0 or epoch == args.epochs:
            gap_ratio = math.exp(min(max(va_logmm - tr_logmm, -20.0), 20.0))
            print(
                f"  Epoch {epoch:4d}/{args.epochs} | "
                f"tr_mm={math.exp(tr_logmm):.2e} tr_l1={tr_l1:.2e} | "
                f"va_mm={math.exp(va_logmm):.2e} va_l1={va_l1:.2e} | "
                f"gap={gap_ratio:.2f}x | l1w={cur_l1_w:.2g} | lr={cur_lr:.2e}"
            )

    print(f"--- Finished in {time.time() - t0:.1f}s (best val score={best_val:+.4f}) ---")

    if best_state is not None:
        ae_phase.load_state_dict(best_state)

    # Full test evaluation + 2048-sample train evaluation for exact overfitting check
    diag_test = evaluate_phase_model(
        ae_phase, loss_fn,
        phase_norm_t[test_idx], phase_t[test_idx], ampl_t[test_idx], data["h_test_true"],
        args.val_batch_size, device, args.overlap_eps,
    )
    rng = np.random.RandomState(42)
    tr_chk = train_idx[rng.choice(len(train_idx), size=min(2048, len(train_idx)), replace=False)]
    h_tr_chk = torch.polar(ampl_t[tr_chk], -phase_t[tr_chk])
    diag_tr_chk = evaluate_phase_model(
        ae_phase, loss_fn,
        phase_norm_t[tr_chk], phase_t[tr_chk], ampl_t[tr_chk], h_tr_chk,
        args.val_batch_size, device, args.overlap_eps,
    )

    mm_te = diag_test["mm"]
    mm_tr = diag_tr_chk["mm"]
    print(
        f"\n[Test Eval] Phase-Only Mismatch | med={np.median(mm_te):.3e} | mean={np.mean(mm_te):.3e} | "
        f"p95={np.percentile(mm_te, 95):.3e} | p99={np.percentile(mm_te, 99):.3e} | max={np.max(mm_te):.3e} | "
        f"<1e-5={np.mean(mm_te<1e-5)*100:.1f}% | <1e-6={np.mean(mm_te<1e-6)*100:.1f}% | <1e-7={np.mean(mm_te<1e-7)*100:.1f}%"
    )
    print(
        f"[Overfit Check] Train med={np.median(mm_tr):.3e} vs Test med={np.median(mm_te):.3e} ({np.median(mm_te)/max(np.median(mm_tr),1e-30):.2f}x) | "
        f"Train p95={np.percentile(mm_tr,95):.3e} vs Test p95={np.percentile(mm_te,95):.3e} ({np.percentile(mm_te,95)/max(np.percentile(mm_tr,95),1e-30):.2f}x)"
    )
    print(
        f"[IRMAE Latent] eff_rank={diag_test['eff_rank']:.2f} | "
        f"W_eff min/max sv={diag_test['s_w_norm'][-1]:.2e} | "
        f"Merger phase mismatch share={diag_test['zone_shares'][2]:.1f}%"
    )

    ckpt_path = f"model_weights/{title}_phase_irmae_best.pt"
    pdf_path = f"runs/{title}_phase_plots.pdf"
    npz_path = f"runs/{title}_phase_mismatches.npz"
    csv_path = f"runs/{title}_phase_metrics.csv"

    meta = {
        "title": title,
        "arch": "irmae_phase_direct",
        "loss": "l1_log_phase_mismatch",
        "target": "unwrapped_phase_standardized",
        "dataset": args.dataset,
        "q_min": args.q_min,
        "q_max": args.q_max,
        "sample_len": sample_len,
        "labels": data["n_labels"],
        "latent_dim": args.latent_dim,
        "ae_neurons": args.ae_neurons,
        "lm_layers": args.lm_layers,
        "l1_weight": args.l1_weight,
        "l1_end_weight": args.l1_end_weight,
        "l1_mode": args.l1_mode,
        "l1_beta": args.l1_beta,
        "optimizer": "soap",
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "log_eps": args.log_eps,
        "f64": True,
        "norm_path": norm_path,
    }
    torch.save({**meta, "ae_phase": ae_phase.state_dict()}, ckpt_path)
    np.savez_compressed(npz_path, test_phase_mm=mm_te, train_sub_phase_mm=mm_tr)
    pd.DataFrame({
        "epoch": np.arange(1, len(tr_tot_hist) + 1),
        "train_loss": tr_tot_hist,
        "val_loss": va_tot_hist,
        "train_logmm": tr_logmm_hist,
        "val_logmm": va_logmm_hist,
        "train_l1": tr_l1_hist,
        "val_l1": va_l1_hist,
        "l1_weight": l1w_hist,
        "lr": lr_hist,
    }).to_csv(csv_path, index=False)
    save_phase_report_pdf(
        pdf_path, diag_test, mm_tr,
        tr_logmm_hist, va_logmm_hist, tr_l1_hist, va_l1_hist, lr_hist, title,
    )

    print("\nSaved Phase-Only IRMAE (L1 + LogMM) artifacts:")
    print(f"  - {norm_path}")
    print(f"  - {ckpt_path}")
    print(f"  - {pdf_path}")
    print(f"  - {npz_path}")
    print(f"  - {csv_path}")


if __name__ == "__main__":
    main()
