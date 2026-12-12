#!/usr/bin/env python3
"""
Phase-Only Stage 2 Parameter-to-Waveform Mapper Training (float64).

Trains a Residual MLP mapper (7 -> 384 x 4 -> z, residual skips across the 4
central layers, NO latent matrices) on top of a pretrained Stage 1 phase
autoencoder decoder (wirmae, irmae, or irmae_l1):

  Phase 2a (Frozen Decoder):
    - Trains ResMapper only with pretrained decoder frozen.
    - Default: 1500 epochs, SOAP, batch_size=512, wd=1e-5, cosine lr 1e-3 -> 5e-5.
  Phase 2b (Unfrozen Decoder):
    - Trains ResMapper + pretrained decoder jointly (no latent matrices).
    - Default: 3000 epochs, SOAP, batch_size=512, wd=1e-5, cosine lr 1e-3 -> 1e-7.

Inputs:
  - 7 physical parameters standardized on train split only (zero mean, unit std).
Target & Loss:
  - Direct standardized unwrapped phase phi(t) using Stage 1's (mu_ph, sd_ph)
    with LogWeightedPhaseMSELoss (default) or L1LogPhaseMismatchLoss (--loss l1mm).

Intended Log-Mismatch + SmoothL1 Training Run:
  python inertial7D/complete_pipeline/train_mapper_phase.py \\
    --title mapper_phase_irmae_mml1 \\
    --stage1_ckpt model_weights/irmae_l4_ph_mml1_phase_irmae_best.pt --ae_type irmae \\
    --loss l1mm --l1_weight 10.0 --l1_mode weighted --l1_beta 1e-5 --log_eps 1e-11 \\
    --frozen_epochs 1500 --unfrozen_epochs 3000 --batch_size 512 --weight_decay 1e-5
"""

import argparse
import copy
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

from models_mlp import (
    WLM,
    LinearMatrices,
    NarrowDecoder,
    NarrowEncoder,
    ResFull,
    WideDecoder,
    WideEncoder,
    irmae,
    wirmae,
)
from utils_inertial7d import (
    PRECONDITION_FREQ,
    SOAP_EPS,
    L1LogPhaseMismatchLoss,
    LogWeightedPhaseMSELoss,
    TasosOverlapTorch,
    compile_model,
    configure_precision,
    wave_to_phase,
)

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def parse_args():
    p = argparse.ArgumentParser(
        description="Stage 2 Phase ResMapper (7->384x4->z, no latent matrices, SOAP, f64)"
    )
    p.add_argument("--title", type=str, default=None, help="Run prefix for checkpoints and plots")
    p.add_argument("--stage1_ckpt", type=str, required=True, help="Path to Stage 1 phase AE checkpoint (.pt)")
    p.add_argument(
        "--ae_type",
        type=str,
        required=True,
        choices=["wirmae", "irmae", "irmae_l1"],
        help="Stage 1 AE type: 'wirmae' (wide), 'irmae' (narrow + LM), or 'irmae_l1' (narrow l=0 + L1)",
    )
    
    p.add_argument("--dataset", type=str, default=None, help="Dataset HDF5 (default: from Stage 1 ckpt)")
    p.add_argument("--norm_path", type=str, default=None, help="Phase norm .npz path (default: from Stage 1 ckpt)")
    p.add_argument("--max_samples", type=int, default=None, help="Optional cap on loaded samples")
    p.add_argument("--q_min", type=float, default=None, help="Optional minimum mass ratio q filter (default: from Stage 1 ckpt)")
    p.add_argument("--q_max", type=float, default=None, help="Optional maximum mass ratio q filter (default: from Stage 1 ckpt)")

    # ResMapper architecture (no latent matrices)
    p.add_argument("--mapper_width", type=int, default=384, help="ResMapper hidden width (default: 384)")
    p.add_argument("--mapper_layers", type=int, default=4, help="Number of central residual layers (default: 4)")

    # Batch sizes
    p.add_argument("--batch_size", type=int, default=512, help="Training batch size (default: 512)")
    p.add_argument("--val_batch_size", type=int, default=2048, help="Validation/test batch size (default: 2048)")

    # Phase 2a: Frozen decoder
    p.add_argument("--frozen_epochs", type=int, default=1500, help="Phase 2a frozen-decoder epochs (default: 1500)")
    p.add_argument("--warmup_epochs_frozen", type=int, default=30, help="Phase 2a linear LR warmup epochs (default: 30)")
    p.add_argument("--lr_frozen", type=float, default=1e-3, help="Phase 2a peak LR (default: 1e-3)")
    p.add_argument("--min_lr_frozen", type=float, default=5e-5, help="Phase 2a cosine min LR (default: 5e-5)")

    # Phase 2b: Unfrozen decoder
    p.add_argument("--unfrozen_epochs", type=int, default=3000, help="Phase 2b unfrozen-decoder epochs (default: 3000)")
    p.add_argument("--warmup_epochs_unfrozen", type=int, default=30, help="Phase 2b linear LR warmup epochs (default: 30)")
    p.add_argument("--lr_unfrozen", type=float, default=1e-3, help="Phase 2b peak LR (default: 1e-3)")
    p.add_argument("--min_lr_unfrozen", type=float, default=1e-7, help="Phase 2b cosine min LR (default: 1e-7)")
    p.add_argument(
        "--decoder_lr_scale",
        type=float,
        default=1.0,
        help="Optional LR multiplier for unfrozen decoder in Phase 2b (default: 1.0)",
    )

    # Regularization & stability
    p.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay on mapper (default: 1e-5)")
    p.add_argument(
        "--decoder_weight_decay",
        type=float,
        default=None,
        help="Weight decay on unfrozen decoder in Phase 2b (default: same as --weight_decay)",
    )
    p.add_argument("--grad_clip", type=float, default=1.0, help="Global gradient norm clip; <=0 disables (default: 1.0)")

    # Loss & numerical floors
    p.add_argument("--loss", type=str, default="log_mse", choices=["log_mse", "l1mm"],
                   help="Loss function: 'log_mse' (default) or 'l1mm' (exact log phase mismatch + SmoothL1)")
    p.add_argument("--l1_weight", type=float, default=10.0, help="Weight on SmoothL1 term when --loss=l1mm (default: 10.0)")
    p.add_argument("--l1_mode", type=str, default="weighted", choices=["weighted", "unweighted"],
                   help="Time weighting for L1 term when --loss=l1mm: 'weighted' (A^2/||A||^2, default) or 'unweighted'")
    p.add_argument("--l1_beta", type=float, default=1e-5, help="SmoothL1 beta in rad when --loss=l1mm; 0.0 = exact |dphi| (default: 1e-5)")
    p.add_argument("--log_eps", type=float, default=None, help="Override log_eps (default: from S1 ckpt or 1e-11)")
    p.add_argument("--overlap_eps", type=float, default=1e-30, help="eps for TasosOverlapTorch evaluation (default: 1e-30)")
    p.add_argument("--no_compile", action="store_true", help="Disable torch.compile")
    return p.parse_args()


# Loss classes (LogWeightedPhaseMSELoss, L1LogPhaseMismatchLoss) imported from utils_inertial7d


# ---------------------------------------------------------------------------
# Stage 1 AE Loader (extracts decoder cleanly; validates --ae_type)
# ---------------------------------------------------------------------------
def load_stage1_phase_ae(ckpt: dict, ae_type: str, device: torch.device, dtype: torch.dtype):
    arch = str(ckpt.get("arch", ""))
    expected_prefix = {
        "wirmae": "wirmae_phase_direct",
        "irmae": "irmae_phase_direct",
        "irmae_l1": "irmae_phase_direct_l1",
    }[ae_type]

    if ae_type == "wirmae" and not arch.startswith("wirmae"):
        raise ValueError(f"--ae_type=wirmae does not match checkpoint arch='{arch}'")
    if ae_type == "irmae" and (arch.startswith("wirmae") or arch.endswith("_l1")):
        raise ValueError(f"--ae_type=irmae does not match checkpoint arch='{arch}'")
    if ae_type == "irmae_l1" and not arch.endswith("_l1"):
        raise ValueError(f"--ae_type=irmae_l1 does not match checkpoint arch='{arch}' (expected '{expected_prefix}')")

    sample_len = int(ckpt["sample_len"])
    latent_dim = int(ckpt["latent_dim"])
    lm_layers = int(ckpt.get("lm_layers", 0 if ae_type == "irmae_l1" else 4))

    if ae_type == "wirmae":
        ae = wirmae(
            WideEncoder(sample_len, latent_dim),
            WLM(latent_dim, lm_layers),
            WideDecoder(sample_len, latent_dim),
        ).to(device=device, dtype=dtype)
        ae_neurons = None
    else:
        ae_neurons = int(ckpt["ae_neurons"])
        if ae_type == "irmae_l1":
            lm_layers = 0
        ae = irmae(
            NarrowEncoder(sample_len, latent_dim, n=ae_neurons),
            LinearMatrices(latent_dim, lm_layers),
            NarrowDecoder(sample_len, latent_dim, n=ae_neurons),
        ).to(device=device, dtype=dtype)

    state_key = "ae_phase" if "ae_phase" in ckpt else "model"
    ae.load_state_dict(ckpt[state_key])
    ae.eval()
    return ae, sample_len, latent_dim, ae_neurons, lm_layers


# ---------------------------------------------------------------------------
# Dataset Loader (Normalized 7D Params + Direct Unwrapped Phase, 80/10/10 Split)
# ---------------------------------------------------------------------------
def load_phase_mapper_dataset(
    filepath: str,
    norm_path: str,
    max_samples: int | None,
    seed: int = 42,
    q_min: float | None = None,
    q_max: float | None = None,
    reuse_param_norm: bool = True,
):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at '{filepath}'")
    if not os.path.exists(norm_path):
        raise FileNotFoundError(f"Stage 1 phase norm file not found at '{norm_path}'")

    norm = np.load(norm_path)
    mu_ph = norm["mu_ph"].astype(np.float64)
    sd_ph = norm["sd_ph"].astype(np.float64)
    print(f"Loaded Stage 1 phase normalization from '{norm_path}'")

    print(f"Loading '{filepath}' (normalized parameters + direct unwrapped phase)...")
    with h5py.File(filepath, "r") as f:
        wf_ds = f["Waveforms"]
        params_ds = f["Parameters"]
        total_avail, sample_len = wf_ds.shape
        n_base = min(total_avail, max_samples) if max_samples else total_avail
        n_labels = params_ds.shape[1]

        # Exact same 80/10/10 split (seed=42) on full base dataset BEFORE filtering (prevents leakage across q ranges)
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

    # Train-only 7D parameter standardization (reuse Stage 1 p_mu/p_sd if split matches & present)
    if reuse_param_norm and max_samples is None and "p_mu" in norm and "p_sd" in norm:
        p_mu = norm["p_mu"].astype(np.float64)
        p_sd = np.maximum(norm["p_sd"].astype(np.float64), 1e-8)
    else:
        p_mu = params_np[train_idx].mean(axis=0, keepdims=True)
        p_sd = np.maximum(params_np[train_idx].std(axis=0, keepdims=True), 1e-8)
    params_norm_np = (params_np - p_mu) / p_sd
    print(f"Normalized 7D params (train mean max|mu|={np.abs(params_norm_np[train_idx].mean(axis=0)).max():.2e}, "
          f"std range=[{params_norm_np[train_idx].std(axis=0).min():.4f}, {params_norm_np[train_idx].std(axis=0).max():.4f}])")

    # Precomputed energy weights w_t = A_t^2 / sum(A^2) + Stage 1 normalized test phase (for baseline eval)
    w_energy_np = np.empty_like(ampl_np)
    for s in range(0, n_samples, 5000):
        e = min(s + 5000, n_samples)
        a2 = ampl_np[s:e] ** 2
        w_energy_np[s:e] = a2 / np.maximum(a2.sum(axis=-1, keepdims=True), 1e-30)

    phase_norm_test_np = (phase_np[test_idx] - mu_ph) / sd_ph
    phase_norm_test_np[:, 0] = 0.0

    # Exact complex ground-truth waveforms on test split
    with h5py.File(filepath, "r") as f:
        wf_ds = f["Waveforms"]
        h5_test_idx = valid_idx[test_idx]
        order = np.argsort(h5_test_idx)
        inv_order = np.argsort(order)
        h_test_np = wf_ds[h5_test_idx[order]][inv_order]
        h_test_true = torch.from_numpy(h_test_np).to(torch.complex128)
        h_test_true = h_test_true * torch.exp(-1j * torch.angle(h_test_true[:, :1]))

    rng = np.random.RandomState(42)
    tr_chk_idx = train_idx[rng.choice(len(train_idx), size=min(2048, len(train_idx)), replace=False)]
    h_tr_chk = torch.polar(torch.from_numpy(ampl_np[tr_chk_idx]), -torch.from_numpy(phase_np[tr_chk_idx]))

    return {
        "sample_len": sample_len,
        "n_labels": n_labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "tr_chk_idx": tr_chk_idx,
        "params_norm_t": torch.from_numpy(params_norm_np),
        "p_mu": p_mu,
        "p_sd": p_sd,
        "mu_ph": mu_ph,
        "sd_ph": sd_ph,
        "ampl_t": torch.from_numpy(ampl_np),
        "phase_t": torch.from_numpy(phase_np),
        "phase_norm_test_t": torch.from_numpy(phase_norm_test_np),
        "w_energy_t": torch.from_numpy(w_energy_np),
        "h_test_true": h_test_true,
        "h_tr_chk": h_tr_chk,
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
# Training Loop Helper
# ---------------------------------------------------------------------------
def run_phase(
    phase_name: str,
    model: ResFull,
    exec_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    base_lr_scales: list[float],
    loss_fn: LogWeightedPhaseMSELoss,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    epochs: int,
    warmup_epochs: int,
    peak_lr: float,
    min_lr: float,
    grad_clip: float,
    device: torch.device,
):
    if epochs <= 0:
        return [], [], [], float("inf"), copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    steps_per_ep = len(tr_loader)
    total_steps = epochs * steps_per_ep
    warmup_steps = min(warmup_epochs, max(epochs - 1, 0)) * steps_per_ep
    log_every = max(1, epochs // 30)

    best_val = float("inf")
    best_state = None
    tr_hist, va_hist, lr_hist = [], [], []
    global_step = 0
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    print(
        f"\n--- {phase_name} | epochs={epochs} (warmup={warmup_epochs}) | "
        f"B={tr_loader.batch_size} | lr={peak_lr:.1e}->{min_lr:.1e} | "
        f"trainable={sum(p.numel() for p in trainable_params):,} | grad_clip={grad_clip} ---"
    )
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        exec_model.train(True)
        tr_sum = 0.0
        cur_lr = peak_lr
        for p_b, ph_b, w_b in tr_loader:
            cur_lr = lr_at_step(global_step, warmup_steps, total_steps, peak_lr, min_lr)
            for pg, scale in zip(optimizer.param_groups, base_lr_scales):
                pg["lr"] = cur_lr * scale
            optimizer.zero_grad(set_to_none=True)

            p_b = p_b.to(device, non_blocking=True)
            ph_b = ph_b.to(device, non_blocking=True)
            w_b = w_b.to(device, non_blocking=True)

            loss = loss_fn(exec_model(p_b), ph_b, w_b)
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()

            tr_sum += float(loss.item()) * len(p_b)
            global_step += 1

        tr_loss = tr_sum / len(tr_loader.dataset)

        exec_model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for p_b, ph_b, w_b in va_loader:
                p_b = p_b.to(device, non_blocking=True)
                ph_b = ph_b.to(device, non_blocking=True)
                w_b = w_b.to(device, non_blocking=True)
                va_sum += float(loss_fn(exec_model(p_b), ph_b, w_b).item()) * len(p_b)
        va_loss = va_sum / len(va_loader.dataset)

        tr_hist.append(tr_loss)
        va_hist.append(va_loss)
        lr_hist.append(cur_lr)

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            gap_ratio = math.exp(min(max(va_loss - tr_loss, -20.0), 20.0))
            print(
                f"  [{phase_name}] Epoch {epoch:4d}/{epochs} | "
                f"train={tr_loss:+.4f} (gmean {math.exp(tr_loss):.2e}) | "
                f"val={va_loss:+.4f} (gmean {math.exp(va_loss):.2e}) | "
                f"gap={gap_ratio:.2f}x | lr={cur_lr:.2e}"
            )

    print(f"--- {phase_name} finished in {time.time() - t0:.1f}s (best val={best_val:+.4f}, gmean MM≈{math.exp(best_val):.2e}) ---")
    return tr_hist, va_hist, lr_hist, best_val, best_state


# ---------------------------------------------------------------------------
# Evaluation & Diagnostic PDF Report
# ---------------------------------------------------------------------------
def evaluate_phase_predictor(
    pred_fn: nn.Module,
    lat_fn: nn.Module,
    loss_fn: LogWeightedPhaseMSELoss,
    x_in_t: torch.Tensor,
    ph_true_t: torch.Tensor,
    ampl_t: torch.Tensor,
    h_true_t: torch.Tensor,
    batch_size: int,
    device: torch.device,
    overlap_eps: float,
    z_ref: np.ndarray | None = None,
) -> dict:
    pred_fn.eval()
    lat_fn.eval()
    mms, ph_errs, mm_dens_list, zs = [], [], [], []

    with torch.no_grad():
        for s in range(0, len(x_in_t), batch_size):
            xb = x_in_t[s:s + batch_size].to(device)
            pt = ph_true_t[s:s + batch_size].to(device)
            amp = ampl_t[s:s + batch_size].to(device)
            ht = h_true_t[s:s + batch_size].to(device)

            pred_norm = pred_fn(xb)
            pred_ph = loss_fn.denorm_phase(pred_norm)
            hp = torch.polar(amp, -pred_ph)

            ov = TasosOverlapTorch(ht, hp, eps=overlap_eps)
            mms.append(torch.clamp(1.0 - ov, min=0.0).cpu().numpy())

            dph = pred_ph - pt
            ph_errs.append(dph.abs().cpu().numpy().astype(np.float32))
            w = amp.pow(2)
            w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            mm_dens_list.append((0.5 * w * dph.pow(2)).cpu().numpy().astype(np.float32))
            zs.append(lat_fn(xb).cpu().numpy())

    mm = np.concatenate(mms).astype(np.float64)
    ph_err = np.concatenate(ph_errs, axis=0)
    mm_dens = np.concatenate(mm_dens_list, axis=0)
    z = np.concatenate(zs, axis=0).astype(np.float64)

    tot = np.maximum(mm_dens.sum(axis=1), 1e-30)
    zones = [(0, 1000), (1000, 1850), (1850, 2020), (2020, mm_dens.shape[1])]
    zone_shares = [float((mm_dens[:, a:b].sum(axis=1) / tot).mean() * 100.0) for a, b in zones]

    r2_per_dim = None
    active_r2_mean = None
    if z_ref is not None:
        ss_res = np.sum((z - z_ref) ** 2, axis=0)
        ss_tot = np.sum((z_ref - z_ref.mean(axis=0, keepdims=True)) ** 2, axis=0)
        active = z_ref.std(axis=0) > 1e-3
        r2_per_dim = np.where(ss_tot > 1e-24, 1.0 - ss_res / np.maximum(ss_tot, 1e-24), np.nan)
        if np.any(active):
            active_r2_mean = float(np.nanmean(r2_per_dim[active]))

    return {
        "mm": mm,
        "ph_med": np.median(ph_err, axis=0),
        "ph_p95": np.percentile(ph_err, 95, axis=0),
        "zone_shares": zone_shares,
        "z": z,
        "z_stds": z.std(axis=0),
        "r2_per_dim": r2_per_dim,
        "active_r2_mean": active_r2_mean,
    }


def print_mm_summary(label: str, mm: np.ndarray):
    print(
        f"[{label}] Phase-Only Mismatch | med={np.median(mm):.3e} | mean={np.mean(mm):.3e} | "
        f"p95={np.percentile(mm, 95):.3e} | p99={np.percentile(mm, 99):.3e} | max={np.max(mm):.3e} | "
        f"<1e-5={np.mean(mm < 1e-5)*100:.1f}% | <1e-6={np.mean(mm < 1e-6)*100:.1f}% | <1e-7={np.mean(mm < 1e-7)*100:.1f}%"
    )


def save_phase_mapper_pdf(
    pdf_path: str,
    diag_s1: dict,
    diag_2a: dict,
    diag_2b: dict,
    mm_train_2b: np.ndarray,
    hist_2a: tuple,
    hist_2b: tuple,
    title: str,
    loss_type: str = "log_mse",
):
    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
    mm_s1 = diag_s1["mm"]
    mm_2a = diag_2a["mm"]
    mm_2b = diag_2b["mm"]

    with PdfPages(pdf_path) as pdf:
        # Page 1: Mismatch Histograms (S1 AE vs S2a Frozen vs S2b Unfrozen + Train Check)
        all_v = np.concatenate([
            np.maximum(mm_s1, 1e-12),
            np.maximum(mm_2a, 1e-12),
            np.maximum(mm_2b, 1e-12),
            np.maximum(mm_train_2b, 1e-12),
        ])
        lo = min(np.floor(np.log10(all_v.min())) - 0.3, -8.5)
        hi = max(np.ceil(np.log10(all_v.max())) + 0.3, -2.0)
        bins = np.logspace(lo, hi, 70)

        fig, ax = plt.subplots(figsize=(9.8, 5.6))
        ax.hist(np.maximum(mm_s1, 1e-12), bins=bins, density=True, histtype="step", lw=1.6, ls="--", color="#7f7f7f",
                label=f"Stage 1 AE test (med={np.median(mm_s1):.2e}, p95={np.percentile(mm_s1,95):.2e})")
        ax.hist(np.maximum(mm_2a, 1e-12), bins=bins, density=True, histtype="step", lw=1.6, color="#ff7f0e",
                label=f"Stage 2a Frozen test (med={np.median(mm_2a):.2e}, p95={np.percentile(mm_2a,95):.2e})")
        ax.hist(np.maximum(mm_train_2b, 1e-12), bins=bins, density=True, histtype="step", lw=1.6, color="#2ca02c",
                label=f"Stage 2b Train sub (med={np.median(mm_train_2b):.2e}, p95={np.percentile(mm_train_2b,95):.2e})")
        ax.hist(np.maximum(mm_2b, 1e-12), bins=bins, density=True, alpha=0.55, color="#1f77b4", edgecolor="#172b4d",
                label=f"Stage 2b Unfrozen test (med={np.median(mm_2b):.2e}, p95={np.percentile(mm_2b,95):.2e})")
        ax.axvline(np.median(mm_2b), color="#d62728", lw=2.0, label=f"2b Test Median: {np.median(mm_2b):.2e}")
        ax.axvline(1e-7, color="black", ls="--", lw=1.6, label="Target: 1e-7")
        ax.set_xscale("log")
        ax.set_xlabel("Phase-Only Waveform Mismatch (True Amp + Pred Phase)", fontweight="bold")
        ax.set_ylabel("Density", fontweight="bold")
        ax.set_title(f"Stage 2 Phase Mapper Mismatch — {title}", fontweight="bold")
        stats_txt = (
            f"2b Test N: {len(mm_2b)}\n"
            f"Median:    {np.median(mm_2b):.2e}\n"
            f"p95:       {np.percentile(mm_2b, 95):.2e}\n"
            f"p99:       {np.percentile(mm_2b, 99):.2e}\n"
            f"Max:       {np.max(mm_2b):.2e}\n"
            f"< 1e-6:    {np.mean(mm_2b < 1e-6)*100:.1f}%\n"
            f"< 1e-7:    {np.mean(mm_2b < 1e-7)*100:.1f}%"
        )
        ax.text(0.03, 0.95, stats_txt, transform=ax.transAxes, va="top", fontsize=9, fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.4", edgecolor="#1f77b4", facecolor="#f4f7fb", alpha=0.92))
        ax.grid(True, which="both", ls="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 2: Time-Resolved Phase Error & Zone Shares (Stage 2b)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        t = np.arange(1, len(diag_2b["ph_med"]))
        axes[0].semilogy(t, np.maximum(diag_2b["ph_med"][1:], 1e-12), color="#1f77b4", lw=1.8, label="2b Median |dphi| (rad)")
        axes[0].semilogy(t, np.maximum(diag_2b["ph_p95"][1:], 1e-12), color="#d62728", lw=1.2, ls="--", label="2b p95 |dphi| (rad)")
        axes[0].semilogy(t, np.maximum(diag_s1["ph_med"][1:], 1e-12), color="#7f7f7f", lw=1.2, ls=":", label="S1 AE Median |dphi|")
        axes[0].axhline(3.2e-4, color="black", ls=":", lw=1.2, label="1e-7 budget (~3.2e-4 rad)")
        axes[0].axvline(1850, color="gray", ls=":", lw=1.0); axes[0].axvline(2020, color="gray", ls=":", lw=1.0)
        axes[0].set_xlabel("Time Sample Index"); axes[0].set_ylabel("|phi_pred - phi_true| (rad)")
        axes[0].set_title("Phase Error Over Time", fontweight="bold")
        axes[0].grid(True, which="both", ls="--", alpha=0.3); axes[0].legend(fontsize=8)

        z_lbls = ["Early Inspiral\n[0:1000)", "Late Inspiral\n[1000:1850)", "Merger\n[1850:2020)", "Ringdown\n[2020:2048)"]
        bars = axes[1].bar(z_lbls, diag_2b["zone_shares"], color="#d62728", alpha=0.85)
        for b, v in zip(bars, diag_2b["zone_shares"]):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
        axes[1].set_ylim(0, max(diag_2b["zone_shares"]) + 12)
        axes[1].set_ylabel("% of Actual Phase Mismatch")
        axes[1].set_title("Stage 2b Energy-Weighted Mismatch Share", fontweight="bold")
        axes[1].grid(True, axis="y", ls="--", alpha=0.3)
        fig.suptitle(f"Where Is the Phase Error? — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 3: Latent Alignment (Stage 2a Frozen vs Stage 1 AE) & Latent Stds
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        dims = np.arange(len(diag_s1["z_stds"]))
        axes[0].semilogy(dims, np.maximum(diag_s1["z_stds"], 1e-12), marker="o", ms=3.5, color="#7f7f7f", label="S1 AE z_true")
        axes[0].semilogy(dims, np.maximum(diag_2a["z_stds"], 1e-12), marker="x", ms=3.5, color="#ff7f0e", label="2a Frozen z_pred")
        axes[0].semilogy(dims, np.maximum(diag_2b["z_stds"], 1e-12), marker=".", ms=3.5, color="#1f77b4", label="2b Unfrozen z_pred")
        axes[0].axhline(1e-3, color="red", ls="--", lw=1.0)
        axes[0].set_xlabel("Latent Dim"); axes[0].set_ylabel("Std across Test Set")
        axes[0].set_title("Latent Std per Dim", fontweight="bold")
        axes[0].grid(True, which="both", ls="--", alpha=0.3); axes[0].legend(fontsize=8)

        if diag_2a["r2_per_dim"] is not None:
            active = diag_s1["z_stds"] > 1e-3
            axes[1].plot(dims[active], np.clip(diag_2a["r2_per_dim"][active], -0.2, 1.02),
                         marker="o", ms=3.5, color="#ff7f0e", lw=1.2,
                         label=f"2a Frozen R^2 (mean={diag_2a['active_r2_mean']:.4f})")
            axes[1].axhline(1.0, color="black", ls="--", lw=1.0)
            axes[1].set_ylim(-0.1, 1.05)
            axes[1].set_xlabel("Active Latent Dim (S1 std > 1e-3)"); axes[1].set_ylabel("R^2 vs Stage 1 z_true")
            axes[1].set_title("Mapper Latent Alignment (Phase 2a Frozen)", fontweight="bold")
            axes[1].grid(True, ls="--", alpha=0.3); axes[1].legend(fontsize=8)
        fig.suptitle(f"Latent Space Alignment — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 4: Training Curves (Phase 2a + Phase 2b concatenated)
        tr_all = np.asarray(hist_2a[0] + hist_2b[0], dtype=np.float64)
        va_all = np.asarray(hist_2a[1] + hist_2b[1], dtype=np.float64)
        lr_all = np.asarray(hist_2a[2] + hist_2b[2], dtype=np.float64)
        ep = np.arange(1, len(tr_all) + 1)
        split_ep = len(hist_2a[0])

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        if len(ep) > 0:
            axes[0].plot(ep, tr_all, color="#1f77b4", lw=1.3, label="Train log-loss")
            axes[0].plot(ep, va_all, color="#d62728", lw=1.3, label="Val log-loss")
            if 0 < split_ep < len(ep):
                axes[0].axvline(split_ep, color="purple", ls=":", lw=1.4, label="Unfreeze Decoder")
            ax_lr = axes[0].twinx()
            ax_lr.semilogy(ep, lr_all, color="black", ls="--", lw=1.0, alpha=0.7, label="LR")
            axes[0].set_xlabel("Cumulative Epoch"); axes[0].set_ylabel("mean log(MM_phase + eps)")
            axes[0].set_title("Log-Scale Training Loss & LR Schedule", fontweight="bold")
            axes[0].grid(True, ls="--", alpha=0.3)
            lns = axes[0].get_lines() + ax_lr.get_lines()
            axes[0].legend(lns, [l.get_label() for l in lns], loc="upper right", fontsize=7.5)

            if loss_type == "l1mm":
                axes[1].plot(ep, va_all - tr_all, color="#9467bd", lw=1.3, label="Val - Train Gap")
                if 0 < split_ep < len(ep):
                    axes[1].axvline(split_ep, color="purple", ls=":", lw=1.4, label="Unfreeze Decoder")
                axes[1].axhline(0.0, color="black", ls="--", lw=1.2)
                axes[1].set_xlabel("Cumulative Epoch"); axes[1].set_ylabel("Val - Train Loss")
                axes[1].set_title("Generalization Gap (L1+LogMM)", fontweight="bold")
                axes[1].grid(True, ls="--", alpha=0.3); axes[1].legend(fontsize=7.5)
            else:
                axes[1].semilogy(ep, np.exp(tr_all), color="#1f77b4", lw=1.3, label="Train geom-mean MM")
                axes[1].semilogy(ep, np.exp(va_all), color="#d62728", lw=1.3, label="Val geom-mean MM")
                if 0 < split_ep < len(ep):
                    axes[1].axvline(split_ep, color="purple", ls=":", lw=1.4, label="Unfreeze Decoder")
                axes[1].axhline(1e-7, color="black", ls="--", lw=1.3, label="Target: 1e-7")
                axes[1].set_xlabel("Cumulative Epoch"); axes[1].set_ylabel("exp(loss) ≈ Geom-Mean Phase Mismatch")
                axes[1].set_title("Implied Phase Mismatch & Overfit Gap", fontweight="bold")
                axes[1].grid(True, which="both", ls="--", alpha=0.3); axes[1].legend(fontsize=7.5)
        fig.suptitle(f"Training Curves — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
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

    ckpt = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)
    dataset_path = args.dataset or ckpt["dataset"]
    q_min = args.q_min if args.q_min is not None else ckpt.get("q_min", None)
    q_max = args.q_max if args.q_max is not None else ckpt.get("q_max", None)
    reuse_param_norm = (q_min == ckpt.get("q_min", None)) and (q_max == ckpt.get("q_max", None))
    norm_path = args.norm_path or ckpt["norm_path"]
    log_eps = float(args.log_eps if args.log_eps is not None else ckpt.get("log_eps", 1e-11))
    dec_wd = float(args.decoder_weight_decay if args.decoder_weight_decay is not None else args.weight_decay)

    ae_phase, sample_len, latent_dim, ae_neurons, lm_layers = load_stage1_phase_ae(ckpt, args.ae_type, device, dtype)

    s1_title = ckpt.get("title", "stage1")
    title = args.title or f"{s1_title}_resmap_{args.ae_type}_w{args.mapper_width}x{args.mapper_layers}_{datetime.now().strftime('%Y%m%d_%H%M')}"
    os.makedirs("model_weights", exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    data = load_phase_mapper_dataset(
        dataset_path, norm_path, args.max_samples,
        q_min=q_min, q_max=q_max, reuse_param_norm=reuse_param_norm,
    )
    if data["sample_len"] != sample_len:
        raise ValueError(f"Dataset sample_len={data['sample_len']} != Stage 1 ckpt sample_len={sample_len}")
    n_labels = data["n_labels"]
    train_idx, val_idx, test_idx = data["train_idx"], data["val_idx"], data["test_idx"]
    tr_chk_idx = data["tr_chk_idx"]
    params_norm_t = data["params_norm_t"]
    phase_t = data["phase_t"]
    w_energy_t = data["w_energy_t"]
    ampl_t = data["ampl_t"]

    mu_ph_t = torch.from_numpy(data["mu_ph"]).to(device=device, dtype=dtype)
    sd_ph_t = torch.from_numpy(data["sd_ph"]).to(device=device, dtype=dtype)
    if args.loss == "l1mm":
        loss_fn = L1LogPhaseMismatchLoss(
            mu_ph_t,
            sd_ph_t,
            l1_weight=args.l1_weight,
            l1_mode=args.l1_mode,
            l1_beta=args.l1_beta,
            log_eps=log_eps,
        ).to(device=device)
        loss_name = "L1LogPhaseMismatchLoss"
        print(f"Loss: {loss_name} (l1_weight={args.l1_weight}, l1_mode={args.l1_mode}, l1_beta={args.l1_beta}, log_eps={log_eps})")
    else:
        loss_fn = LogWeightedPhaseMSELoss(mu_ph_t, sd_ph_t, log_eps=log_eps).to(device=device)
        loss_name = "LogWeightedPhaseMSELoss"
        print(f"Loss: {loss_name} (log_eps={log_eps})")

    # Stage 1 AE baseline evaluation on test set (also extracts z_true for latent R^2 alignment)
    s1_lat_fn = nn.Sequential(ae_phase.e, ae_phase.lm).eval()
    diag_s1 = evaluate_phase_predictor(
        ae_phase, s1_lat_fn, loss_fn,
        data["phase_norm_test_t"], phase_t[test_idx], ampl_t[test_idx], data["h_test_true"],
        args.val_batch_size, device, args.overlap_eps,
    )
    print_mm_summary("Stage 1 AE Baseline", diag_s1["mm"])

    # Extract decoder ONLY (no encoder, no latent matrices)
    decoder = copy.deepcopy(ae_phase.d).to(device=device, dtype=dtype)
    del ae_phase, s1_lat_fn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model = ResFull(
        decoder=decoder,
        labels=n_labels,
        latent_dim=latent_dim,
        width=args.mapper_width,
        num_layers=args.mapper_layers,
        trainable_decoder=False,
    ).to(device=device, dtype=dtype)

    n_map_params = sum(p.numel() for p in model.mapper.parameters())
    n_dec_params = sum(p.numel() for p in model.decoder.parameters())
    print(
        f"Model: ResFull(ae_type={args.ae_type}, NO latent matrices) | "
        f"ResMapper({n_labels}->{args.mapper_width}x{args.mapper_layers}->{latent_dim}): {n_map_params:,} params | "
        f"Decoder: {n_dec_params:,} params | Total: {n_map_params + n_dec_params:,} params"
    )

    pin = torch.cuda.is_available()
    tr_loader = DataLoader(
        TensorDataset(params_norm_t[train_idx], phase_t[train_idx], w_energy_t[train_idx]),
        batch_size=args.batch_size, shuffle=True, pin_memory=pin,
    )
    va_loader = DataLoader(
        TensorDataset(params_norm_t[val_idx], phase_t[val_idx], w_energy_t[val_idx]),
        batch_size=args.val_batch_size, shuffle=False, pin_memory=pin,
    )

    meta_base = {
        "title": title,
        "branch": "phase",
        "ae_type": args.ae_type,
        "stage1_ckpt": args.stage1_ckpt,
        "stage1_arch": ckpt.get("arch"),
        "dataset": dataset_path,
        "q_min": q_min,
        "q_max": q_max,
        "norm_path": norm_path,
        "sample_len": sample_len,
        "labels": n_labels,
        "latent_dim": latent_dim,
        "ae_neurons": ae_neurons,
        "lm_layers_stage1": lm_layers,
        "has_latent_matrices": False,
        "mapper_arch": "ResMapper",
        "mapper_width": args.mapper_width,
        "mapper_layers": args.mapper_layers,
        "optimizer": "soap",
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "decoder_weight_decay": dec_wd,
        "grad_clip": args.grad_clip,
        "loss": loss_name,
        "loss_type": args.loss,
        "l1_weight": args.l1_weight,
        "l1_mode": args.l1_mode,
        "l1_beta": args.l1_beta,
        "log_eps": log_eps,
        "f64": True,
        "p_mu": data["p_mu"],
        "p_sd": data["p_sd"],
        "mu_ph": data["mu_ph"],
        "sd_ph": data["sd_ph"],
    }

    # ------------------------------------------------------------------
    # Phase 2a: Frozen Decoder (Mapper Only)
    # ------------------------------------------------------------------
    model.set_decoder_trainable(False)
    exec_2a = model if args.no_compile else compile_model(model, "Phase_Mapper_2a_Frozen")
    opt_2a = opt_add.SOAP(
        [{"params": list(model.mapper.parameters()), "weight_decay": args.weight_decay}],
        lr=args.lr_frozen,
        betas=(0.95, 0.95),
        shampoo_beta=0.99,
        weight_decay=args.weight_decay,
        precondition_frequency=PRECONDITION_FREQ,
        merge_dims=False,
        eps=SOAP_EPS,
    )
    tr_2a, va_2a, lr_2a, best_va_2a, state_2a = run_phase(
        phase_name="Phase 2a (Frozen Dec)",
        model=model,
        exec_model=exec_2a,
        optimizer=opt_2a,
        base_lr_scales=[1.0],
        loss_fn=loss_fn,
        tr_loader=tr_loader,
        va_loader=va_loader,
        epochs=args.frozen_epochs,
        warmup_epochs=args.warmup_epochs_frozen,
        peak_lr=args.lr_frozen,
        min_lr=args.min_lr_frozen,
        grad_clip=args.grad_clip,
        device=device,
    )
    if state_2a is not None:
        model.load_state_dict(state_2a)

    ckpt_2a_path = f"model_weights/{title}_phase_mapper_frozen_best.pt"
    torch.save({**meta_base, "stage": "2a_frozen", "best_val_loss": best_va_2a, "model": model.state_dict()}, ckpt_2a_path)

    diag_2a = evaluate_phase_predictor(
        model, model.mapper, loss_fn,
        params_norm_t[test_idx], phase_t[test_idx], ampl_t[test_idx], data["h_test_true"],
        args.val_batch_size, device, args.overlap_eps, z_ref=diag_s1["z"],
    )
    print_mm_summary("Phase 2a Frozen Test", diag_2a["mm"])
    if diag_2a["active_r2_mean"] is not None:
        print(f"  [Phase 2a Latent Alignment] Mean active-dim R^2 vs Stage 1 z_true = {diag_2a['active_r2_mean']:.5f}")

    # ------------------------------------------------------------------
    # Phase 2b: Unfrozen Decoder (Joint Mapper + Decoder Fine-Tuning)
    # ------------------------------------------------------------------
    model.set_decoder_trainable(True)
    exec_2b = model if args.no_compile else compile_model(model, "Phase_Mapper_2b_Unfrozen")
    opt_2b = opt_add.SOAP(
        [
            {"params": list(model.mapper.parameters()), "weight_decay": args.weight_decay},
            {"params": list(model.decoder.parameters()), "weight_decay": dec_wd},
        ],
        lr=args.lr_unfrozen,
        betas=(0.95, 0.95),
        shampoo_beta=0.99,
        weight_decay=args.weight_decay,
        precondition_frequency=PRECONDITION_FREQ,
        merge_dims=False,
        eps=SOAP_EPS,
    )
    tr_2b, va_2b, lr_2b, best_va_2b, state_2b = run_phase(
        phase_name="Phase 2b (Unfrozen Dec)",
        model=model,
        exec_model=exec_2b,
        optimizer=opt_2b,
        base_lr_scales=[1.0, args.decoder_lr_scale],
        loss_fn=loss_fn,
        tr_loader=tr_loader,
        va_loader=va_loader,
        epochs=args.unfrozen_epochs,
        warmup_epochs=args.warmup_epochs_unfrozen,
        peak_lr=args.lr_unfrozen,
        min_lr=args.min_lr_unfrozen,
        grad_clip=args.grad_clip,
        device=device,
    )
    if state_2b is not None:
        model.load_state_dict(state_2b)

    diag_2b = evaluate_phase_predictor(
        model, model.mapper, loss_fn,
        params_norm_t[test_idx], phase_t[test_idx], ampl_t[test_idx], data["h_test_true"],
        args.val_batch_size, device, args.overlap_eps, z_ref=diag_s1["z"],
    )
    diag_tr_2b = evaluate_phase_predictor(
        model, model.mapper, loss_fn,
        params_norm_t[tr_chk_idx], phase_t[tr_chk_idx], ampl_t[tr_chk_idx], data["h_tr_chk"],
        args.val_batch_size, device, args.overlap_eps,
    )

    mm_te = diag_2b["mm"]
    mm_tr = diag_tr_2b["mm"]
    print()
    print_mm_summary("Phase 2b Unfrozen Test", mm_te)
    print(
        f"[Overfit Check] Train med={np.median(mm_tr):.3e} vs Test med={np.median(mm_te):.3e} "
        f"({np.median(mm_te)/max(np.median(mm_tr), 1e-30):.2f}x) | "
        f"Train p95={np.percentile(mm_tr, 95):.3e} vs Test p95={np.percentile(mm_te, 95):.3e} "
        f"({np.percentile(mm_te, 95)/max(np.percentile(mm_tr, 95), 1e-30):.2f}x)"
    )
    print(f"[Error Budget] Merger phase mismatch share = {diag_2b['zone_shares'][2]:.1f}%")

    ckpt_2b_path = f"model_weights/{title}_phase_mapper_best.pt"
    pdf_path = f"runs/{title}_phase_mapper_plots.pdf"
    npz_path = f"runs/{title}_phase_mapper_mismatches.npz"
    csv_path = f"runs/{title}_phase_mapper_metrics.csv"

    torch.save({**meta_base, "stage": "2b_unfrozen", "best_val_loss": best_va_2b, "model": model.state_dict()}, ckpt_2b_path)
    np.savez_compressed(
        npz_path,
        s1_ae_test_phase_mm=diag_s1["mm"],
        s2a_frozen_test_phase_mm=diag_2a["mm"],
        s2b_unfrozen_test_phase_mm=mm_te,
        s2b_train_sub_phase_mm=mm_tr,
    )

    rows = []
    for i, (tr, va, lr) in enumerate(zip(tr_2a, va_2a, lr_2a), start=1):
        rows.append({"phase": "2a_frozen", "epoch": i, "cum_epoch": i, "train_loss": tr, "val_loss": va, "lr": lr})
    offset = len(tr_2a)
    for i, (tr, va, lr) in enumerate(zip(tr_2b, va_2b, lr_2b), start=1):
        rows.append({"phase": "2b_unfrozen", "epoch": i, "cum_epoch": offset + i, "train_loss": tr, "val_loss": va, "lr": lr})
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    save_phase_mapper_pdf(pdf_path, diag_s1, diag_2a, diag_2b, mm_tr, (tr_2a, va_2a, lr_2a), (tr_2b, va_2b, lr_2b), title, loss_type=args.loss)

    print("\nSaved Stage 2 Phase Mapper artifacts:")
    print(f"  - {ckpt_2a_path}")
    print(f"  - {ckpt_2b_path}")
    print(f"  - {pdf_path}")
    print(f"  - {npz_path}")
    print(f"  - {csv_path}")


if __name__ == "__main__":
    main()
