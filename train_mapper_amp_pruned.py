#!/usr/bin/env python3
"""
Automated IRMAE Bottleneck Pruning + Stage 2 Amplitude Mapper Training (float64).

1. Loads a pretrained Stage 1 amplitude autoencoder (default: irmae_amp_l4_b512).
2. Automated Bottleneck Pruning (train split only, zero test leakage):
   - Encodes training waveforms through `ae.lm(ae.e(x))` -> Z_train (N_train, d).
   - Computes SVD of centered Z_train - mu_z = U S V^T.
   - Detects active rank k = count(S^2 / S[0]^2 >= prune_thresh) (e.g. 128 -> 74).
   - Losslessly folds (V_k, mu_z) into a new pruned decoder with input_dim = k:
       W_zD_pruned = W_zD @ V_k,   b_zD_pruned = b_zD + W_zD @ mu_z
   - Verifies lossless reconstruction on the test split and saves the pruned decoder.
3. Stage 2 ResMapper Training on the pruned decoder (output dim = k):
   - Phase 2a (Frozen pruned decoder): trains ResMapper (7 -> 384x4 -> k).
   - Phase 2b (Unfrozen pruned decoder): jointly fine-tunes ResMapper + pruned decoder.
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
from utils import TasosOverlapTorch
from utils_mlp import (
    PRECONDITION_FREQ,
    SOAP_EPS,
    RelativeAmplitudeRMSLoss,
    compile_model,
    configure_precision,
    wave_to_phase,
)

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def parse_args():
    p = argparse.ArgumentParser(
        description="Automated IRMAE Bottleneck Pruning + Stage 2 Amplitude ResMapper (SOAP, f64)"
    )
    p.add_argument(
        "--stage1_ckpt",
        type=str,
        default="model_weights/irmae_amp_l4_b512_amp_irmae_best.pt",
        help="Path to Stage 1 amplitude AE checkpoint (.pt)",
    )
    p.add_argument(
        "--ae_type",
        type=str,
        default="irmae",
        choices=["irmae", "wirmae"],
        help="Stage 1 AE type: 'irmae' (narrow + LM) or 'wirmae' (wide + WLM)",
    )
    p.add_argument("--title", type=str, default=None, help="Run prefix for checkpoints and plots")
    p.add_argument("--dataset", type=str, default=None, help="Dataset HDF5 (default: from Stage 1 ckpt)")
    p.add_argument("--max_samples", type=int, default=None, help="Optional cap on loaded samples")

    # Automated bottleneck pruning
    p.add_argument(
        "--prune_thresh",
        type=float,
        default=1e-6,
        help="Relative variance threshold S_i^2 / S_0^2 for keeping a latent direction (default: 1e-6)",
    )
    p.add_argument(
        "--force_k",
        type=int,
        default=None,
        help="Optional manual override for pruned bottleneck dimension k (bypasses --prune_thresh)",
    )
    p.add_argument(
        "--whiten",
        action="store_true",
        help="Also whiten active latent coordinates to unit std and absorb scales into decoder zD",
    )

    # ResMapper architecture (output dim = pruned k)
    p.add_argument("--mapper_width", type=int, default=384, help="ResMapper hidden width (default: 384)")
    p.add_argument("--mapper_layers", type=int, default=4, help="Number of central residual layers (default: 4)")

    # Batch sizes
    p.add_argument("--batch_size", type=int, default=512, help="Training batch size (default: 512)")
    p.add_argument("--val_batch_size", type=int, default=2048, help="Validation/test batch size (default: 2048)")

    # Phase 2a: Frozen pruned decoder
    p.add_argument("--frozen_epochs", type=int, default=1500, help="Phase 2a frozen-decoder epochs (default: 1500)")
    p.add_argument("--warmup_epochs_frozen", type=int, default=30, help="Phase 2a linear LR warmup epochs (default: 30)")
    p.add_argument("--lr_frozen", type=float, default=1e-3, help="Phase 2a peak LR (default: 1e-3)")
    p.add_argument("--min_lr_frozen", type=float, default=5e-5, help="Phase 2a cosine min LR (default: 5e-5)")

    # Phase 2b: Unfrozen pruned decoder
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
    p.add_argument("--rms_eps", type=float, default=None, help="Override RelativeAmplitudeRMSLoss rms_eps (default: from S1 ckpt)")
    p.add_argument("--overlap_eps", type=float, default=1e-30, help="eps for TasosOverlapTorch evaluation (default: 1e-30)")
    p.add_argument("--no_compile", action="store_true", help="Disable torch.compile")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Stage 1 AE Loader
# ---------------------------------------------------------------------------
def load_stage1_amp_ae(ckpt: dict, ae_type: str, device: torch.device, dtype: torch.dtype):
    arch = str(ckpt.get("arch", ""))
    if ae_type == "wirmae" and not arch.startswith("wirmae"):
        raise ValueError(f"--ae_type=wirmae does not match checkpoint arch='{arch}'")
    if ae_type == "irmae" and (arch.startswith("wirmae") or arch.endswith("_l1")):
        raise ValueError(f"--ae_type=irmae does not match checkpoint arch='{arch}'")

    sample_len = int(ckpt["sample_len"])
    latent_dim = int(ckpt["latent_dim"])
    lm_layers = int(ckpt.get("lm_layers", 4))

    if ae_type == "wirmae":
        ae = wirmae(
            WideEncoder(sample_len, latent_dim),
            WLM(latent_dim, lm_layers),
            WideDecoder(sample_len, latent_dim),
        ).to(device=device, dtype=dtype)
        ae_neurons = None
    else:
        ae_neurons = int(ckpt["ae_neurons"])
        ae = irmae(
            NarrowEncoder(sample_len, latent_dim, n=ae_neurons),
            LinearMatrices(latent_dim, lm_layers),
            NarrowDecoder(sample_len, latent_dim, n=ae_neurons),
        ).to(device=device, dtype=dtype)

    state_key = "ae_amp" if "ae_amp" in ckpt else "model"
    ae.load_state_dict(ckpt[state_key])
    ae.eval()
    return ae, sample_len, latent_dim, ae_neurons, lm_layers


# ---------------------------------------------------------------------------
# Automated SVD Bottleneck Pruning (Train Split Only -> Lossless Decoder Fold)
# ---------------------------------------------------------------------------
def prune_amp_decoder(
    ae: nn.Module,
    ae_type: str,
    sample_len: int,
    ae_neurons: int | None,
    x_train_t: torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    prune_thresh: float = 1e-6,
    force_k: int | None = None,
    whiten: bool = False,
):
    """Compute SVD of centered training latents Z = LM(E(X_train)) and fold top-k
    subspace losslessly into a new decoder with latent_dim = k."""
    ae.eval()
    lat_fn = nn.Sequential(ae.e, ae.lm).eval()
    zs = []
    with torch.no_grad():
        for s in range(0, len(x_train_t), batch_size):
            xb = x_train_t[s:s + batch_size].to(device=device, dtype=dtype)
            zs.append(lat_fn(xb).cpu().numpy())
    z_tr = np.concatenate(zs, axis=0).astype(np.float64)
    n_tr, orig_dim = z_tr.shape

    mu_z = z_tr.mean(axis=0, keepdims=True)  # (1, d)
    zc = z_tr - mu_z
    _, S, Vt = np.linalg.svd(zc, full_matrices=False)
    var = S ** 2
    tot_var = max(float(var.sum()), 1e-30)
    rel_var = var / max(float(var[0]), 1e-30)
    cum_pct = np.cumsum(var / tot_var) * 100.0

    if force_k is not None:
        k = int(force_k)
        if not (1 <= k <= orig_dim):
            raise ValueError(f"--force_k={k} out of valid range [1, {orig_dim}]")
    else:
        k = max(1, int((rel_var >= prune_thresh).sum()))

    V_k = Vt[:k].T.copy()  # (d, k)
    u_stds = S[:k] / math.sqrt(max(n_tr, 1))  # (k,)
    scale = u_stds.copy() if whiten else np.ones(k, dtype=np.float64)

    # Build pruned decoder with latent_dim = k and copy all downstream layers
    if ae_type == "wirmae":
        pruned_dec = WideDecoder(sample_len, k).to(device=device, dtype=dtype)
    else:
        pruned_dec = NarrowDecoder(sample_len, k, n=ae_neurons).to(device=device, dtype=dtype)

    other_state = {kk: vv for kk, vv in ae.d.state_dict().items() if not kk.startswith("zD.")}
    pruned_dec.load_state_dict(other_state, strict=False)

    with torch.no_grad():
        W_orig = ae.d.zD.weight.detach().to(device=device, dtype=dtype)  # (n, d)
        b_orig = ae.d.zD.bias.detach().to(device=device, dtype=dtype)    # (n,)
        V_k_t = torch.from_numpy(V_k).to(device=device, dtype=dtype)     # (d, k)
        mu_z_t = torch.from_numpy(mu_z.reshape(-1)).to(device=device, dtype=dtype)  # (d,)
        scale_t = torch.from_numpy(scale).to(device=device, dtype=dtype)  # (k,)

        # z = mu_z + (u * scale) @ V_k^T  =>  W_orig @ z + b_orig = (W_orig @ V_k * scale) @ u + (b_orig + W_orig @ mu_z)
        pruned_dec.zD.weight.copy_((W_orig @ V_k_t) * scale_t.unsqueeze(0))
        pruned_dec.zD.bias.copy_(b_orig + W_orig @ mu_z_t)

    pruned_dec.eval()
    p_pos = (var / tot_var)[(var / tot_var) > 1e-15]
    eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos)))) if len(p_pos) else 0.0

    cliff_lo = rel_var[k - 1]
    cliff_hi = rel_var[k] if k < orig_dim else 0.0
    print(
        f"[Auto-Prune Amp] d={orig_dim} -> k={k} (kept {k/orig_dim*100:.1f}%, pruned {orig_dim-k}) | "
        f"thresh={prune_thresh:.1e} | whiten={whiten} | eff_rank={eff_rank:.2f} | "
        f"cum_var={cum_pct[k-1]:.8f}% | cliff: rel_var[{k-1}]={cliff_lo:.2e} -> rel_var[{k}]={cliff_hi:.2e}"
    )

    prune_info = {
        "orig_latent_dim": orig_dim,
        "pruned_latent_dim": k,
        "prune_thresh": float(prune_thresh),
        "force_k": force_k,
        "whiten": bool(whiten),
        "eff_rank": eff_rank,
        "mu_z": mu_z.reshape(-1),
        "V_k": V_k,
        "scale": scale,
        "u_stds": u_stds,
        "singular_values": S,
        "rel_var": rel_var,
        "cum_pct": cum_pct,
    }
    return pruned_dec, prune_info


# ---------------------------------------------------------------------------
# Dataset Loader (Normalized 7D Params + Raw Amplitude, Exact 80/10/10 Split)
# ---------------------------------------------------------------------------
def load_amp_mapper_dataset(filepath: str, max_samples: int | None, seed: int = 42):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at '{filepath}'")

    print(f"Loading '{filepath}' (normalized parameters + raw amplitude)...")
    with h5py.File(filepath, "r") as f:
        wf_ds = f["Waveforms"]
        params_ds = f["Parameters"]
        total_avail, sample_len = wf_ds.shape
        n_samples = min(total_avail, max_samples) if max_samples else total_avail
        n_labels = params_ds.shape[1]

        params_np = params_ds[:n_samples].astype(np.float64)
        ampl_np = np.empty((n_samples, sample_len), dtype=np.float64)

        chunk_size = 10000
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            ampl_np[start:end] = np.abs(wf_ds[start:end]).astype(np.float64)

    print(f"Loaded {n_samples:,} waveforms (len={sample_len}, labels={n_labels}).")

    gen = torch.Generator().manual_seed(seed)
    tr_sub, va_sub, te_sub = random_split(np.arange(n_samples), [0.8, 0.1, 0.1], generator=gen)
    train_idx = np.array(tr_sub.indices)
    val_idx = np.array(va_sub.indices)
    test_idx = np.array(te_sub.indices)
    print(f"Splits: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}")

    p_mu = params_np[train_idx].mean(axis=0, keepdims=True)
    p_sd = np.maximum(params_np[train_idx].std(axis=0, keepdims=True), 1e-8)
    params_norm_np = (params_np - p_mu) / p_sd
    print(
        f"Normalized 7D params (train mean max|mu|={np.abs(params_norm_np[train_idx].mean(axis=0)).max():.2e}, "
        f"std range=[{params_norm_np[train_idx].std(axis=0).min():.4f}, {params_norm_np[train_idx].std(axis=0).max():.4f}])"
    )

    rng = np.random.RandomState(42)
    tr_chk_idx = train_idx[rng.choice(len(train_idx), size=min(2048, len(train_idx)), replace=False)]

    def load_complex_and_phase(indices):
        order = np.argsort(indices)
        inv = np.argsort(order)
        with h5py.File(filepath, "r") as f:
            w_np = f["Waveforms"][indices[order]][inv]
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
        "params_norm_t": torch.from_numpy(params_norm_np),
        "p_mu": p_mu,
        "p_sd": p_sd,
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
# Training Loop Helper
# ---------------------------------------------------------------------------
def run_phase(
    phase_name: str,
    model: ResFull,
    exec_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    base_lr_scales: list[float],
    loss_fn: nn.Module,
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
        for p_b, amp_b in tr_loader:
            cur_lr = lr_at_step(global_step, warmup_steps, total_steps, peak_lr, min_lr)
            for pg, scale in zip(optimizer.param_groups, base_lr_scales):
                pg["lr"] = cur_lr * scale
            optimizer.zero_grad(set_to_none=True)

            p_b = p_b.to(device, non_blocking=True)
            amp_b = amp_b.to(device, non_blocking=True)

            loss = loss_fn(exec_model(p_b), amp_b)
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
            for p_b, amp_b in va_loader:
                p_b = p_b.to(device, non_blocking=True)
                amp_b = amp_b.to(device, non_blocking=True)
                va_sum += float(loss_fn(exec_model(p_b), amp_b).item()) * len(p_b)
        va_loss = va_sum / len(va_loader.dataset)

        tr_hist.append(tr_loss)
        va_hist.append(va_loss)
        lr_hist.append(cur_lr)

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            gap_ratio = va_loss / max(tr_loss, 1e-30)
            print(
                f"  [{phase_name}] Epoch {epoch:4d}/{epochs} | "
                f"train={tr_loss:.4e} (≈MM {0.5*tr_loss**2:.2e}) | "
                f"val={va_loss:.4e} (≈MM {0.5*va_loss**2:.2e}) | "
                f"gap={gap_ratio:.2f}x | lr={cur_lr:.2e}"
            )

    print(f"--- {phase_name} finished in {time.time() - t0:.1f}s (best val={best_val:.4e}, ≈MM {0.5*best_val**2:.2e}) ---")
    return tr_hist, va_hist, lr_hist, best_val, best_state


# ---------------------------------------------------------------------------
# Evaluation & Diagnostic PDF Report
# ---------------------------------------------------------------------------
def evaluate_amp_predictor(
    pred_fn: nn.Module,
    lat_fn: nn.Module,
    x_in_t: torch.Tensor,
    amp_true_t: torch.Tensor,
    ph_true_t: torch.Tensor,
    h_true_t: torch.Tensor,
    batch_size: int,
    device: torch.device,
    overlap_eps: float,
    z_ref: np.ndarray | None = None,
) -> dict:
    pred_fn.eval()
    lat_fn.eval()
    mms, amp_errs, mm_dens_list, zs = [], [], [], []

    with torch.no_grad():
        for s in range(0, len(x_in_t), batch_size):
            xb = x_in_t[s:s + batch_size].to(device)
            at = amp_true_t[s:s + batch_size].to(device)
            pt = ph_true_t[s:s + batch_size].to(device)
            ht = h_true_t[s:s + batch_size].to(device)

            pred_amp = torch.clamp(pred_fn(xb), min=0.0)
            hp = torch.polar(pred_amp, -pt)

            ov = TasosOverlapTorch(ht, hp, eps=overlap_eps)
            mms.append(torch.clamp(1.0 - ov, min=0.0).cpu().numpy())

            dA = pred_amp - at
            amp_errs.append(dA.abs().cpu().numpy().astype(np.float32))
            e_tot = at.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-30)
            mm_dens_list.append((0.5 * dA.pow(2) / e_tot).cpu().numpy().astype(np.float32))
            zs.append(lat_fn(xb).cpu().numpy())

    mm = np.concatenate(mms).astype(np.float64)
    amp_err = np.concatenate(amp_errs, axis=0)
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
        active = z_ref.std(axis=0) > 1e-6
        r2_per_dim = np.where(ss_tot > 1e-24, 1.0 - ss_res / np.maximum(ss_tot, 1e-24), np.nan)
        if np.any(active):
            active_r2_mean = float(np.nanmean(r2_per_dim[active]))

    return {
        "mm": mm,
        "amp_med": np.median(amp_err, axis=0),
        "amp_p95": np.percentile(amp_err, 95, axis=0),
        "zone_shares": zone_shares,
        "z": z,
        "z_stds": z.std(axis=0),
        "r2_per_dim": r2_per_dim,
        "active_r2_mean": active_r2_mean,
    }


def print_mm_summary(label: str, mm: np.ndarray):
    print(
        f"[{label}] Amp-Only Mismatch | med={np.median(mm):.3e} | mean={np.mean(mm):.3e} | "
        f"p95={np.percentile(mm, 95):.3e} | p99={np.percentile(mm, 99):.3e} | max={np.max(mm):.3e} | "
        f"<1e-6={np.mean(mm < 1e-6)*100:.1f}% | <1e-7={np.mean(mm < 1e-7)*100:.1f}% | <1e-8={np.mean(mm < 1e-8)*100:.1f}%"
    )


def save_amp_mapper_pdf(
    pdf_path: str,
    prune_info: dict,
    diag_s1: dict,
    diag_s1_pruned: dict,
    diag_2a: dict,
    diag_2b: dict,
    mm_train_2b: np.ndarray,
    hist_2a: tuple,
    hist_2b: tuple,
    title: str,
):
    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
    mm_s1 = diag_s1["mm"]
    mm_2a = diag_2a["mm"]
    mm_2b = diag_2b["mm"]

    with PdfPages(pdf_path) as pdf:
        # Page 1: Automated Bottleneck Pruning Spectrum
        fig, ax = plt.subplots(figsize=(10.0, 5.2))
        d = prune_info["orig_latent_dim"]
        k = prune_info["pruned_latent_dim"]
        dims = np.arange(1, d + 1)
        rel = np.maximum(prune_info["rel_var"], 1e-30)
        colors = ["#1f77b4" if i < k else "#c7c7c7" for i in range(d)]
        ax.bar(dims, rel, color=colors, width=0.85, edgecolor="none")
        ax.set_yscale("log")
        ax.axhline(prune_info["prune_thresh"], color="#d62728", ls="--", lw=1.4, label=f"Threshold ({prune_info['prune_thresh']:.0e})")
        ax.axvline(k + 0.5, color="black", ls=":", lw=1.5, label=f"Pruned cutoff: k={k} / {d}")
        ax.set_xlabel("Principal Latent Direction (ranked)", fontweight="bold")
        ax.set_ylabel("Relative Variance (S_i^2 / S_0^2)", fontweight="bold")
        ax.set_title(
            f"Automated IRMAE Bottleneck Pruning (Amp: {d} -> {k}) — {title}",
            fontweight="bold",
        )
        ax2 = ax.twinx()
        ax2.plot(dims, prune_info["cum_pct"], color="#2ca02c", lw=1.8, label="Cumulative Variance (%)")
        ax2.set_ylabel("Cumulative Variance (%)", color="#2ca02c", fontweight="bold")
        ax2.set_ylim(0, 102)
        ax.grid(True, which="both", axis="y", ls="--", alpha=0.3)
        lns = ax.get_lines() + ax2.get_lines()
        ax.legend(lns, [l.get_label() for l in lns], loc="center right", fontsize=8.5)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 2: Mismatch Histograms
        all_v = np.concatenate([
            np.maximum(mm_s1, 1e-13),
            np.maximum(mm_2a, 1e-13),
            np.maximum(mm_2b, 1e-13),
            np.maximum(mm_train_2b, 1e-13),
        ])
        lo = min(np.floor(np.log10(all_v.min())) - 0.3, -9.5)
        hi = max(np.ceil(np.log10(all_v.max())) + 0.3, -4.0)
        bins = np.logspace(lo, hi, 70)

        fig, ax = plt.subplots(figsize=(9.8, 5.6))
        ax.hist(np.maximum(mm_s1, 1e-13), bins=bins, density=True, histtype="step", lw=1.6, ls="--", color="#7f7f7f",
                label=f"Stage 1 AE test (med={np.median(mm_s1):.2e}, p95={np.percentile(mm_s1,95):.2e})")
        ax.hist(np.maximum(mm_2a, 1e-13), bins=bins, density=True, histtype="step", lw=1.6, color="#ff7f0e",
                label=f"Stage 2a Frozen test (med={np.median(mm_2a):.2e}, p95={np.percentile(mm_2a,95):.2e})")
        ax.hist(np.maximum(mm_train_2b, 1e-13), bins=bins, density=True, histtype="step", lw=1.6, color="#2ca02c",
                label=f"Stage 2b Train sub (med={np.median(mm_train_2b):.2e}, p95={np.percentile(mm_train_2b,95):.2e})")
        ax.hist(np.maximum(mm_2b, 1e-13), bins=bins, density=True, alpha=0.55, color="#1f77b4", edgecolor="#172b4d",
                label=f"Stage 2b Unfrozen test (med={np.median(mm_2b):.2e}, p95={np.percentile(mm_2b,95):.2e})")
        ax.axvline(np.median(mm_2b), color="#d62728", lw=2.0, label=f"2b Test Median: {np.median(mm_2b):.2e}")
        ax.axvline(1e-7, color="black", ls="--", lw=1.6, label="Target: 1e-7")
        ax.set_xscale("log")
        ax.set_xlabel("Amplitude-Only Waveform Mismatch (Pred Amp + True Phase)", fontweight="bold")
        ax.set_ylabel("Density", fontweight="bold")
        ax.set_title(f"Stage 2 Pruned Amplitude Mapper (z={k}) — {title}", fontweight="bold")
        stats_txt = (
            f"Pruned z:  {d} -> {k}\n"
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

        # Page 3: Time-Resolved Amplitude Error & Zone Shares
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        t = np.arange(len(diag_2b["amp_med"]))
        axes[0].semilogy(t, np.maximum(diag_2b["amp_med"], 1e-12), color="#1f77b4", lw=1.8, label="2b Median |dA|")
        axes[0].semilogy(t, np.maximum(diag_2b["amp_p95"], 1e-12), color="#d62728", lw=1.2, ls="--", label="2b p95 |dA|")
        axes[0].semilogy(t, np.maximum(diag_s1_pruned["amp_med"], 1e-12), color="#7f7f7f", lw=1.2, ls=":", label="S1 Pruned AE Median |dA|")
        axes[0].axvline(1850, color="gray", ls=":", lw=1.0); axes[0].axvline(2020, color="gray", ls=":", lw=1.0)
        axes[0].set_xlabel("Time Sample Index"); axes[0].set_ylabel("|A_pred - A_true|")
        axes[0].set_title("Amplitude Error Over Time", fontweight="bold")
        axes[0].grid(True, which="both", ls="--", alpha=0.3); axes[0].legend(fontsize=8)

        z_lbls = ["Early Inspiral\n[0:1000)", "Late Inspiral\n[1000:1850)", "Merger\n[1850:2020)", "Ringdown\n[2020:2048)"]
        bars = axes[1].bar(z_lbls, diag_2b["zone_shares"], color="#2ca02c", alpha=0.85)
        for b, v in zip(bars, diag_2b["zone_shares"]):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
        axes[1].set_ylim(0, max(diag_2b["zone_shares"]) + 12)
        axes[1].set_ylabel("% of Actual Amplitude Mismatch")
        axes[1].set_title("Stage 2b Amplitude Mismatch Share by Stage", fontweight="bold")
        axes[1].grid(True, axis="y", ls="--", alpha=0.3)
        fig.suptitle(f"Where Is the Amplitude Error? — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 4: Pruned Latent Alignment (k dims)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        pdims = np.arange(k)
        axes[0].semilogy(pdims, np.maximum(diag_s1_pruned["z_stds"], 1e-12), marker="o", ms=2.5, color="#7f7f7f", label="S1 Pruned u_true")
        axes[0].semilogy(pdims, np.maximum(diag_2a["z_stds"], 1e-12), marker="x", ms=2.5, color="#ff7f0e", label="2a Frozen u_pred")
        axes[0].semilogy(pdims, np.maximum(diag_2b["z_stds"], 1e-12), marker=".", ms=2.5, color="#1f77b4", label="2b Unfrozen u_pred")
        axes[0].set_xlabel(f"Pruned Latent Dim (0..{k-1})"); axes[0].set_ylabel("Std across Test Set")
        axes[0].set_title("Pruned Latent Std per Dim", fontweight="bold")
        axes[0].grid(True, which="both", ls="--", alpha=0.3); axes[0].legend(fontsize=8)

        if diag_2a["r2_per_dim"] is not None:
            axes[1].plot(pdims, np.clip(diag_2a["r2_per_dim"], -0.2, 1.02),
                         marker="o", ms=3.0, color="#ff7f0e", lw=1.2,
                         label=f"2a Frozen R^2 (mean={diag_2a['active_r2_mean']:.4f})")
            axes[1].axhline(1.0, color="black", ls="--", lw=1.0)
            axes[1].set_ylim(-0.1, 1.05)
            axes[1].set_xlabel(f"Pruned Latent Dim (0..{k-1})"); axes[1].set_ylabel("R^2 vs S1 Pruned u_true")
            axes[1].set_title("Mapper Latent Alignment (Phase 2a Frozen)", fontweight="bold")
            axes[1].grid(True, ls="--", alpha=0.3); axes[1].legend(fontsize=8)
        fig.suptitle(f"Pruned Latent Space Alignment (z={k}) — {title}", fontweight="bold")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # Page 5: Training Curves
        tr_all = np.asarray(hist_2a[0] + hist_2b[0], dtype=np.float64)
        va_all = np.asarray(hist_2a[1] + hist_2b[1], dtype=np.float64)
        lr_all = np.asarray(hist_2a[2] + hist_2b[2], dtype=np.float64)
        ep = np.arange(1, len(tr_all) + 1)
        split_ep = len(hist_2a[0])

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        if len(ep) > 0:
            axes[0].semilogy(ep, tr_all, color="#1f77b4", lw=1.3, label="Train RelRMS")
            axes[0].semilogy(ep, va_all, color="#d62728", lw=1.3, label="Val RelRMS")
            if 0 < split_ep < len(ep):
                axes[0].axvline(split_ep, color="purple", ls=":", lw=1.4, label="Unfreeze Decoder")
            ax_lr = axes[0].twinx()
            ax_lr.semilogy(ep, lr_all, color="black", ls="--", lw=1.0, alpha=0.7, label="LR")
            axes[0].set_xlabel("Cumulative Epoch"); axes[0].set_ylabel("RelativeAmplitudeRMSLoss")
            axes[0].set_title("Training Loss & LR Schedule", fontweight="bold")
            axes[0].grid(True, which="both", ls="--", alpha=0.3)
            lns = axes[0].get_lines() + ax_lr.get_lines()
            axes[0].legend(lns, [l.get_label() for l in lns], loc="upper right", fontsize=7.5)

            axes[1].semilogy(ep, 0.5 * tr_all ** 2, color="#1f77b4", lw=1.3, label="Train ≈ 0.5 * RelRMS^2")
            axes[1].semilogy(ep, 0.5 * va_all ** 2, color="#d62728", lw=1.3, label="Val ≈ 0.5 * RelRMS^2")
            if 0 < split_ep < len(ep):
                axes[1].axvline(split_ep, color="purple", ls=":", lw=1.4, label="Unfreeze Decoder")
            axes[1].axhline(1e-7, color="black", ls="--", lw=1.3, label="Target: 1e-7")
            axes[1].set_xlabel("Cumulative Epoch"); axes[1].set_ylabel("0.5 * RelRMS^2 ≈ Amp Mismatch")
            axes[1].set_title("Implied Amplitude Mismatch & Overfit Gap", fontweight="bold")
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
    rms_eps = float(args.rms_eps if args.rms_eps is not None else ckpt.get("rms_eps", 1e-12))
    dec_wd = float(args.decoder_weight_decay if args.decoder_weight_decay is not None else args.weight_decay)

    ae_amp, sample_len, orig_latent_dim, ae_neurons, lm_layers = load_stage1_amp_ae(ckpt, args.ae_type, device, dtype)

    data = load_amp_mapper_dataset(dataset_path, args.max_samples)
    if data["sample_len"] != sample_len:
        raise ValueError(f"Dataset sample_len={data['sample_len']} != Stage 1 ckpt sample_len={sample_len}")
    n_labels = data["n_labels"]
    train_idx, val_idx, test_idx = data["train_idx"], data["val_idx"], data["test_idx"]
    tr_chk_idx = data["tr_chk_idx"]
    params_norm_t = data["params_norm_t"]
    ampl_t = data["ampl_t"]

    # Step 1: Automated bottleneck pruning on train split
    pruned_decoder, prune_info = prune_amp_decoder(
        ae=ae_amp,
        ae_type=args.ae_type,
        sample_len=sample_len,
        ae_neurons=ae_neurons,
        x_train_t=ampl_t[train_idx],
        batch_size=args.val_batch_size,
        device=device,
        dtype=dtype,
        prune_thresh=args.prune_thresh,
        force_k=args.force_k,
        whiten=args.whiten,
    )
    pruned_k = prune_info["pruned_latent_dim"]

    s1_title = ckpt.get("title", "stage1")
    title = args.title or f"{s1_title}_pruned_z{pruned_k}_resmap_w{args.mapper_width}x{args.mapper_layers}_{datetime.now().strftime('%Y%m%d_%H%M')}"
    os.makedirs("model_weights", exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    # Step 2: Verify Stage 1 unpruned vs pruned AE baseline on test split
    s1_lat_fn = nn.Sequential(ae_amp.e, ae_amp.lm).eval()
    diag_s1 = evaluate_amp_predictor(
        ae_amp, s1_lat_fn,
        ampl_t[test_idx], ampl_t[test_idx], data["ph_test_true"], data["h_test_true"],
        args.val_batch_size, device, args.overlap_eps,
    )
    print_mm_summary("Stage 1 AE Unpruned", diag_s1["mm"])

    class PrunedLatentProj(nn.Module):
        def __init__(self, base_lat_fn, mu_z, V_k, scale):
            super().__init__()
            self.base_lat_fn = base_lat_fn
            self.register_buffer("mu_z", torch.from_numpy(mu_z).to(dtype=dtype).view(1, -1))
            self.register_buffer("V_k", torch.from_numpy(V_k).to(dtype=dtype))
            self.register_buffer("inv_scale", torch.from_numpy(1.0 / scale).to(dtype=dtype).view(1, -1))

        def forward(self, x):
            return ((self.base_lat_fn(x) - self.mu_z) @ self.V_k) * self.inv_scale

    pruned_lat_fn = PrunedLatentProj(s1_lat_fn, prune_info["mu_z"], prune_info["V_k"], prune_info["scale"]).to(device).eval()
    pruned_ae_check = nn.Sequential(pruned_lat_fn, pruned_decoder).eval()
    diag_s1_pruned = evaluate_amp_predictor(
        pruned_ae_check, pruned_lat_fn,
        ampl_t[test_idx], ampl_t[test_idx], data["ph_test_true"], data["h_test_true"],
        args.val_batch_size, device, args.overlap_eps,
    )
    print_mm_summary(f"Stage 1 AE Pruned (z={pruned_k})", diag_s1_pruned["mm"])

    # Direct max waveform discrepancy check on first test batch
    with torch.no_grad():
        xb0 = ampl_t[test_idx[: min(512, len(test_idx))]].to(device)
        max_wf_diff = (ae_amp(xb0) - pruned_ae_check(xb0)).abs().max().item()
    print(f"[Pruning Check] Max |A_orig - A_pruned| on test batch = {max_wf_diff:.3e}")

    # Save standalone pruned decoder artifact
    pruned_dec_path = f"model_weights/{title}_pruned_decoder.pt"
    torch.save(
        {
            "title": title,
            "branch": "amplitude",
            "ae_type": args.ae_type,
            "stage1_ckpt": args.stage1_ckpt,
            "stage1_arch": ckpt.get("arch"),
            "sample_len": sample_len,
            "ae_neurons": ae_neurons,
            "orig_latent_dim": orig_latent_dim,
            "latent_dim": pruned_k,
            "prune_info": prune_info,
            "decoder": pruned_decoder.state_dict(),
            "f64": True,
        },
        pruned_dec_path,
    )
    print(f"Saved pruned decoder to '{pruned_dec_path}'")

    del ae_amp, s1_lat_fn, pruned_lat_fn, pruned_ae_check
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 3: Build ResFull with pruned decoder (mapper outputs pruned_k neurons)
    model = ResFull(
        decoder=pruned_decoder,
        labels=n_labels,
        latent_dim=pruned_k,
        width=args.mapper_width,
        num_layers=args.mapper_layers,
        trainable_decoder=False,
    ).to(device=device, dtype=dtype)

    n_map_params = sum(p.numel() for p in model.mapper.parameters())
    n_dec_params = sum(p.numel() for p in model.decoder.parameters())
    print(
        f"Model: ResFull(pruned {orig_latent_dim}->{pruned_k}, NO latent matrices) | "
        f"ResMapper({n_labels}->{args.mapper_width}x{args.mapper_layers}->{pruned_k}): {n_map_params:,} params | "
        f"Pruned Decoder: {n_dec_params:,} params | Total: {n_map_params + n_dec_params:,} params"
    )

    loss_fn = RelativeAmplitudeRMSLoss(rms_eps=rms_eps).to(device=device)

    pin = torch.cuda.is_available()
    tr_loader = DataLoader(
        TensorDataset(params_norm_t[train_idx], ampl_t[train_idx]),
        batch_size=args.batch_size, shuffle=True, pin_memory=pin,
    )
    va_loader = DataLoader(
        TensorDataset(params_norm_t[val_idx], ampl_t[val_idx]),
        batch_size=args.val_batch_size, shuffle=False, pin_memory=pin,
    )

    meta_base = {
        "title": title,
        "branch": "amplitude",
        "ae_type": args.ae_type,
        "stage1_ckpt": args.stage1_ckpt,
        "stage1_arch": ckpt.get("arch"),
        "pruned_decoder_ckpt": pruned_dec_path,
        "dataset": dataset_path,
        "sample_len": sample_len,
        "labels": n_labels,
        "orig_latent_dim": orig_latent_dim,
        "latent_dim": pruned_k,
        "prune_thresh": args.prune_thresh,
        "prune_whiten": args.whiten,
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
        "loss": "RelativeAmplitudeRMSLoss",
        "rms_eps": rms_eps,
        "f64": True,
        "p_mu": data["p_mu"],
        "p_sd": data["p_sd"],
    }

    # ------------------------------------------------------------------
    # Phase 2a: Frozen Pruned Decoder (Mapper Only)
    # ------------------------------------------------------------------
    model.set_decoder_trainable(False)
    exec_2a = model if args.no_compile else compile_model(model, "Amp_Pruned_Mapper_2a_Frozen")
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
        phase_name="Phase 2a (Frozen Pruned Dec)",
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

    ckpt_2a_path = f"model_weights/{title}_amp_mapper_frozen_best.pt"
    torch.save({**meta_base, "stage": "2a_frozen", "best_val_loss": best_va_2a, "model": model.state_dict()}, ckpt_2a_path)

    diag_2a = evaluate_amp_predictor(
        model, model.mapper,
        params_norm_t[test_idx], ampl_t[test_idx], data["ph_test_true"], data["h_test_true"],
        args.val_batch_size, device, args.overlap_eps, z_ref=diag_s1_pruned["z"],
    )
    print_mm_summary("Phase 2a Frozen Test", diag_2a["mm"])
    if diag_2a["active_r2_mean"] is not None:
        print(f"  [Phase 2a Latent Alignment] Mean pruned-dim R^2 vs Stage 1 u_true = {diag_2a['active_r2_mean']:.5f}")

    # ------------------------------------------------------------------
    # Phase 2b: Unfrozen Pruned Decoder (Joint Mapper + Decoder Fine-Tuning)
    # ------------------------------------------------------------------
    model.set_decoder_trainable(True)
    exec_2b = model if args.no_compile else compile_model(model, "Amp_Pruned_Mapper_2b_Unfrozen")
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
        phase_name="Phase 2b (Unfrozen Pruned Dec)",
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

    diag_2b = evaluate_amp_predictor(
        model, model.mapper,
        params_norm_t[test_idx], ampl_t[test_idx], data["ph_test_true"], data["h_test_true"],
        args.val_batch_size, device, args.overlap_eps, z_ref=diag_s1_pruned["z"],
    )
    diag_tr_2b = evaluate_amp_predictor(
        model, model.mapper,
        params_norm_t[tr_chk_idx], ampl_t[tr_chk_idx], data["ph_tr_chk"], data["h_tr_chk"],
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
    print(f"[Error Budget] Merger amp mismatch share = {diag_2b['zone_shares'][2]:.1f}%")

    ckpt_2b_path = f"model_weights/{title}_amp_mapper_best.pt"
    pdf_path = f"runs/{title}_amp_mapper_plots.pdf"
    npz_path = f"runs/{title}_amp_mapper_mismatches.npz"
    csv_path = f"runs/{title}_amp_mapper_metrics.csv"

    torch.save({**meta_base, "stage": "2b_unfrozen", "best_val_loss": best_va_2b, "model": model.state_dict()}, ckpt_2b_path)
    np.savez_compressed(
        npz_path,
        s1_ae_test_amp_mm=diag_s1["mm"],
        s1_pruned_test_amp_mm=diag_s1_pruned["mm"],
        s2a_frozen_test_amp_mm=diag_2a["mm"],
        s2b_unfrozen_test_amp_mm=mm_te,
        s2b_train_sub_amp_mm=mm_tr,
    )

    rows = []
    for i, (tr, va, lr) in enumerate(zip(tr_2a, va_2a, lr_2a), start=1):
        rows.append({"phase": "2a_frozen", "epoch": i, "cum_epoch": i, "train_loss": tr, "val_loss": va, "lr": lr})
    offset = len(tr_2a)
    for i, (tr, va, lr) in enumerate(zip(tr_2b, va_2b, lr_2b), start=1):
        rows.append({"phase": "2b_unfrozen", "epoch": i, "cum_epoch": offset + i, "train_loss": tr, "val_loss": va, "lr": lr})
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    save_amp_mapper_pdf(
        pdf_path, prune_info, diag_s1, diag_s1_pruned, diag_2a, diag_2b, mm_tr,
        (tr_2a, va_2a, lr_2a), (tr_2b, va_2b, lr_2b), title,
    )

    print("\nSaved Stage 2 Pruned Amplitude Mapper artifacts:")
    print(f"  - {pruned_dec_path}")
    print(f"  - {ckpt_2a_path}")
    print(f"  - {ckpt_2b_path}")
    print(f"  - {pdf_path}")
    print(f"  - {npz_path}")
    print(f"  - {csv_path}")


if __name__ == "__main__":
    main()
