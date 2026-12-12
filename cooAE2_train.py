#!/usr/bin/env python3
"""
Training script for 10-channel Co-orbital l=2 Mode Autoencoder (COOAE).

Features:
  - Weighted per-mode (Mismatch + L1) loss (placeholder weights clearly marked below)
  - SOAP optimizer (pytorch_optimizer) + CosineAnnealingLR (1e-3 -> 5e-7 over 3000 epochs)
  - Best-model & periodic resumable checkpoints + CSV history
  - Automatic multi-page PDF report:
      1. Train / Val loss curves (Total, Mismatch, L1) + LR schedule
      2. Per-mode validation L1 & mismatch curves
      3. Test-set physical inertial (2, 2) mismatch histogram & CDF
      4. True vs Pred 5-mode overlay (median & worst test samples) + IRMAE latent singular spectrum
"""
import argparse
import os
import sys
import time
from datetime import datetime

import h5py
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytorch_optimizer as opt_add
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset

from models_coo import COOAE, init_kaiming_weights
from utils import coorb_complex_to_reim, compute_inertial_mismatches_reim

# =============================================================================
# LOSS WEIGHTS (Measured on N=2000 NRSur7dq4v2 waveforms via compute_mode_weights.py)
# Mode order: [m=-2, m=-1, m=0, m=+1, m=+2]
# =============================================================================
MODE_NAMES = ["(2,-2)", "(2,-1)", "(2,0)", "(2,+1)", "(2,+2)"]

#MODE_WEIGHTS_MISMATCH = [0.00218, 0.00014, 0.00003, 0.00149, 1.0]  # Mean
MODE_WEIGHTS_MISMATCH = [0.02621, 0.00136, 0.00024, 0.00612, 1.0]  # P99 (strongly precessing tail)

# Inertial (2,2) linear amplitude sensitivity: <|D^(2)_{2,m}(t)|> (scaled max=1)
#MODE_WEIGHTS_L1 = [0.01447, 0.05645, 0.16401, 0.41901, 1.0]  # Mean
MODE_WEIGHTS_L1 = [0.07541, 0.20050, 0.36027, 0.53269, 1.0]  # P99

# Self-switching log(MM) + SmoothL1 weights (measured gradient crossover at rel_err ~ 0.1, MM ~ 5e-3):
#   - Early/tail (> 5e-3): 500 * L1 dominates & locks mode amplitude scales
#   - Bulk (< 5e-5):       log(MM) dominates 10:1 -> 100:1+ down to LOG_MM_EPS
LAMBDA_MISMATCH = 1.0
LAMBDA_L1       = 500.0
LOG_MM_EPS      = 1e-11
L1_BETA         = 1e-5


# =============================================================================
# Weighted Log-Mismatch + SmoothL1 Loss
# =============================================================================
class WeightedModeMismatchL1Loss(nn.Module):
    """
    Computes per-sample log of the weighted 5-mode mismatch proxy for inertial (2,2)
    plus weighted SmoothL1 (exact L1 above l1_beta) to lock mode amplitude scales:

        MM_{i,m}    = 0.5 * || p_{i,m}/||p_{i,m}|| - t_{i,m}/||t_{i,m}|| ||^2   (cancellation-free)
        MM_w_i      = sum_m w_mm[m] * MM_{i,m}
        loss_log_mm = mean_i log(MM_w_i + log_eps)
        loss_l1     = sum_m w_l1[m] * mean_{i,c,t} SmoothL1_beta(p_{i,m,c,t} - t_{i,m,c,t})
        total       = lambda_mm * loss_log_mm + lambda_l1 * loss_l1

    Input / target shape: (B, 10, L) ordered [Re(-2), Im(-2), ..., Re(+2), Im(+2)].
    """

    def __init__(
        self,
        weights_mm=MODE_WEIGHTS_MISMATCH,
        weights_l1=MODE_WEIGHTS_L1,
        lambda_mm: float = LAMBDA_MISMATCH,
        lambda_l1: float = LAMBDA_L1,
        log_eps: float = LOG_MM_EPS,
        l1_beta: float = L1_BETA,
        norm_eps: float = 1e-30,
    ):
        super().__init__()
        w_mm = torch.tensor(weights_mm, dtype=torch.float64)
        w_l1 = torch.tensor(weights_l1, dtype=torch.float64)
        self.register_buffer("w_mm", w_mm / w_mm.sum())
        self.register_buffer("w_l1", w_l1 / w_l1.sum())
        self.lambda_mm = float(lambda_mm)
        self.lambda_l1 = float(lambda_l1)
        self.log_eps = float(log_eps)
        self.l1_beta = float(l1_beta)
        self.norm_eps = float(norm_eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        # Reshape (B, 10, L) -> (B, 5, 2, L): dim 2 is [Re, Im]
        p = pred.view(pred.shape[0], 5, 2, pred.shape[-1])
        t = target.view(target.shape[0], 5, 2, target.shape[-1])

        # Cancellation-free 0.5 * ||p_hat - t_hat||^2 = 1 - Re<p_hat, t_hat> (float64)
        p_hat = p / torch.sqrt((p * p).sum(dim=(2, 3), keepdim=True) + self.norm_eps)
        t_hat = t / torch.sqrt((t * t).sum(dim=(2, 3), keepdim=True) + self.norm_eps)
        mm_bm = 0.5 * ((p_hat - t_hat) ** 2).sum(dim=(2, 3))           # (B, 5), strictly >= 0

        mm_weighted = (self.w_mm * mm_bm).sum(dim=1)                   # (B,)
        loss_log_mm = torch.log(mm_weighted + self.log_eps).mean()

        # SmoothL1 per mode (exact L1 above l1_beta, smooth near 0)
        if self.l1_beta > 0.0:
            l1_per_mode = F.smooth_l1_loss(p, t, beta=self.l1_beta, reduction="none").mean(dim=(0, 2, 3))
        else:
            l1_per_mode = torch.abs(p - t).mean(dim=(0, 2, 3))         # (5,)

        loss_l1 = (self.w_l1 * l1_per_mode).sum()

        total = self.lambda_mm * loss_log_mm + self.lambda_l1 * loss_l1
        # Return physical mean weighted mismatch (strictly >= 0) for semilogy logging
        mm_mean = mm_weighted.mean().detach()
        mm_per_mode = mm_bm.mean(dim=0).detach()
        return total, mm_mean, loss_l1.detach(), mm_per_mode, l1_per_mode.detach()


# =============================================================================
# CLI Arguments
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Train 10-ch COOAE with SOAP + CosineAnnealingLR")
    p.add_argument("--data", type=str, default="./datasets/NRSur7dq4v2_dataset.hdf", help="Path to 5-mode HDF5 dataset")
    p.add_argument("--out_dir", type=str, default="./runs/cooAE2", help="Directory for checkpoints, CSV, and PDF")
    p.add_argument("--title", type=str, default=None, help="Run name (default: cooAE2_<timestamp>)")
    p.add_argument("--epochs", type=int, default=2000, help="Total training epochs")
    p.add_argument("--batch_size", type=int, default=256, help="Batch size")
    p.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    p.add_argument("--min_lr", type=float, default=5e-7, help="Final cosine learning rate")
    p.add_argument("--precond_freq", type=int, default=30, help="SOAP precondition frequency")
    p.add_argument("--grad_clip", type=float, default=1.0, help="Gradient norm clip (0 disables)")
    p.add_argument("--ckpt_every", type=int, default=100, help="Save resumable checkpoint every N epochs")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from")
    p.add_argument("--max_samples", type=int, default=0, help="Cap dataset size for quick tests (0 = all)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for split & init")
    return p.parse_args()


# =============================================================================
# Auto Multi-Page PDF Report
# =============================================================================
def generate_pdf_report(
    pdf_path: str,
    title: str,
    history: dict,
    test_mismatches: np.ndarray,
    test_true_10: np.ndarray,
    test_pred_10: np.ndarray,
    latent_sv: np.ndarray,
):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    times = np.arange(-3996.0, 100.0, 2.0)

    with PdfPages(pdf_path) as pdf:
        # Page 1: Loss curves + LR
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f"{title} — Training Summary", fontsize=13, fontweight="bold")

        ax = axes[0, 0]
        ax.plot(epochs, history["train_loss"], label="Train", lw=1.3)
        ax.plot(epochs, history["val_loss"], label="Val", lw=1.3)
        ax.set_title("Total Weighted Loss (logMM + L1)")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

        ax = axes[0, 1]
        ax.semilogy(epochs, history["train_mm"], label="Train MM", lw=1.3)
        ax.semilogy(epochs, history["val_mm"], label="Val MM", lw=1.3)
        ax.set_title("Weighted Co-orbital Mismatch")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

        ax = axes[1, 0]
        ax.semilogy(epochs, history["train_l1"], label="Train L1", lw=1.3)
        ax.semilogy(epochs, history["val_l1"], label="Val L1", lw=1.3)
        ax.set_title("Weighted L1 Error")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

        ax = axes[1, 1]
        ax.semilogy(epochs, history["lr"], color="#d62728", lw=1.4)
        ax.set_title("Cosine Annealing LR")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Per-mode validation curves + IRMAE latent singular values
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        fig.suptitle(f"{title} — Per-Mode Validation & IRMAE Latent Spectrum", fontsize=13, fontweight="bold")

        for i, mname in enumerate(MODE_NAMES):
            axes[0].semilogy(epochs, history[f"val_mm_{i}"], label=mname, lw=1.2)
            axes[1].semilogy(epochs, history[f"val_l1_{i}"], label=mname, lw=1.2)
        axes[0].set_title("Val Mismatch per Mode")
        axes[0].set_xlabel("Epoch")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)

        axes[1].set_title("Val L1 per Mode")
        axes[1].set_xlabel("Epoch")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8)

        sv_norm = latent_sv / (latent_sv[0] + 1e-30)
        axes[2].semilogy(np.arange(1, len(sv_norm) + 1), sv_norm, lw=1.5, color="#1f77b4")
        axes[2].axhline(1e-3, color="gray", ls="--", lw=0.8)
        eff_rank = int(np.sum(sv_norm > 1e-3))
        axes[2].set_title(f"IRMAE Latent Singular Values (rank>1e-3: {eff_rank})")
        axes[2].set_xlabel("Singular Value Index")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: Physical inertial (2,2) mismatch distribution on test set
        mm_safe = np.clip(test_mismatches, 1e-16, 1.0)
        log_mm = np.log10(mm_safe)
        med = float(np.median(mm_safe))
        p90 = float(np.percentile(mm_safe, 90))
        p99 = float(np.percentile(mm_safe, 99))
        mx = float(np.max(mm_safe))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        fig.suptitle(
            f"{title} — Test Inertial (2,2) Mismatch (N={len(mm_safe)})\n"
            f"Med={med:.2e} | P90={p90:.2e} | P99={p99:.2e} | Max={mx:.2e}",
            fontsize=12, fontweight="bold",
        )
        axes[0].hist(log_mm, bins=50, color="#2563eb", alpha=0.8, edgecolor="white", lw=0.4)
        axes[0].axvline(np.log10(med), color="#059669", ls="--", lw=1.4, label=f"Med {med:.2e}")
        axes[0].axvline(np.log10(p99), color="#dc2626", ls="--", lw=1.4, label=f"P99 {p99:.2e}")
        axes[0].set_xlabel("log10(Mismatch)")
        axes[0].set_ylabel("Count")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        sorted_mm = np.sort(mm_safe)
        cdf = np.linspace(0, 1, len(sorted_mm))
        axes[1].semilogx(sorted_mm, cdf, lw=1.8, color="#2563eb")
        axes[1].axhline(0.5, color="#059669", ls=":", lw=1.0)
        axes[1].axhline(0.99, color="#dc2626", ls=":", lw=1.0)
        axes[1].set_xlabel("Inertial (2,2) Mismatch")
        axes[1].set_ylabel("CDF")
        axes[1].grid(True, which="both", alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.90])
        pdf.savefig(fig)
        plt.close(fig)

        # Page 4: True vs Pred 5-mode overlays (median & worst test samples, zoom [-250, 98] M)
        zoom = times >= -250.0
        t_z = times[zoom]
        idx_med = int(np.argsort(mm_safe)[len(mm_safe) // 2])
        idx_max = int(np.argmax(mm_safe))

        fig, axes = plt.subplots(5, 2, figsize=(13, 11), sharex=True)
        fig.suptitle(f"{title} — Merger/Ringdown Overlay (True vs Pred)", fontsize=13, fontweight="bold")
        for col, (s_idx, label) in enumerate([(idx_med, f"Median (MM={mm_safe[idx_med]:.2e})"), (idx_max, f"Worst (MM={mm_safe[idx_max]:.2e})")]):
            for i, mname in enumerate(MODE_NAMES):
                ax = axes[i, col]
                ax.plot(t_z, test_true_10[s_idx, 2 * i, zoom], color="#1f77b4", lw=1.3, label="Re true")
                ax.plot(t_z, test_pred_10[s_idx, 2 * i, zoom], color="#1f77b4", ls="--", lw=1.1, label="Re pred")
                ax.plot(t_z, test_true_10[s_idx, 2 * i + 1, zoom], color="#ff7f0e", lw=1.3, label="Im true")
                ax.plot(t_z, test_pred_10[s_idx, 2 * i + 1, zoom], color="#ff7f0e", ls="--", lw=1.1, label="Im pred")
                ax.grid(True, alpha=0.25)
                if col == 0:
                    ax.set_ylabel(mname, fontsize=9)
                if i == 0:
                    ax.set_title(label, fontsize=10, fontweight="bold")
                    if col == 0:
                        ax.legend(ncol=2, fontsize=7, loc="upper left")
        axes[-1, 0].set_xlabel("Time t [M]")
        axes[-1, 1].set_xlabel("Time t [M]")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        pdf.savefig(fig)
        plt.close(fig)

    print(f"PDF report saved: {pdf_path}")


def compile_model(model: nn.Module, label: str = "COOAE") -> nn.Module:
    if sys.version_info >= (3, 13):
        print(f"Notice: torch.compile not supported on Python 3.13+; running {label} eager.")
        return model
    try:
        compiled = torch.compile(model)
        print(f"Compiled {label} with torch.compile.")
        return compiled
    except Exception as e:
        print(f"Notice: torch.compile failed for {label} ({e}); running eager.")
        return model


# =============================================================================
# Main Training Loop
# =============================================================================
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    title = args.title or f"cooAE2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    dtype = torch.float64
    torch.set_default_dtype(dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== {title} | device={device} | dtype={dtype} | epochs={args.epochs} | lr={args.lr}->{args.min_lr} ===")
    print(
        f"Mode weights (P99) | MM={MODE_WEIGHTS_MISMATCH} | L1={MODE_WEIGHTS_L1} | "
        f"lambda_mm={LAMBDA_MISMATCH}, lambda_l1={LAMBDA_L1}, log_eps={LOG_MM_EPS:.0e}"
    )

    # 1. Load 5-mode co-orbital dataset
    with h5py.File(args.data, "r") as f:
        n_total = f["Waveforms_coorb"].shape[0]
        n = min(n_total, args.max_samples) if args.max_samples > 0 else n_total
        wfs_coorb = f["Waveforms_coorb"][:n]
        if wfs_coorb.ndim != 3 or wfs_coorb.shape[1] != 5:
            raise ValueError(f"Expected Waveforms_coorb shape (N, 5, 2048), got {wfs_coorb.shape}")
        x_10ch = coorb_complex_to_reim(wfs_coorb).astype(np.float64)

        # Split indices reproducibly (80 / 10 / 10)
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)
        idx_train = perm[:n_train]
        idx_val = perm[n_train:n_train + n_val]
        idx_test = perm[n_train + n_val:]

        # Load dynamics & inertial (2,2) only for test split (for physical mismatch eval)
        idx_test_sorted = np.sort(idx_test)
        test_inert = f["Waveforms"][idx_test_sorted]
        test_q = f["Dynamics/q_copr"][idx_test_sorted].astype(np.float64)
        test_orb = f["Dynamics/orbphase"][idx_test_sorted].astype(np.float64)
        test_x10_sorted = x_10ch[idx_test_sorted]

    num_workers = 4
    pin = device.type == "cuda"
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_10ch[idx_train])),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=pin,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_10ch[idx_val])),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=pin,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )
    print(f"Dataset loaded: N={n} (train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)})")

    # 2. Model, Loss, SOAP Optimizer, CosineAnnealingLR
    model = COOAE().to(device=device, dtype=dtype)
    init_kaiming_weights(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: COOAE | params={n_params:,} | latent_dim={model.latent_dim}")

    criterion = WeightedModeMismatchL1Loss().to(device=device, dtype=dtype)
    soap_eps = 1e-16
    optimizer = opt_add.SOAP(
        model.parameters(),
        lr=args.lr,
        betas=(0.95, 0.95),
        shampoo_beta=0.99,
        weight_decay=0.0,
        precondition_frequency=args.precond_freq,
        merge_dims=False,
        eps=soap_eps,
    )
    total_steps = args.epochs * max(len(train_loader), 1)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.min_lr)

    history = {
        "train_loss": [], "val_loss": [],
        "train_mm": [], "val_mm": [],
        "train_l1": [], "val_l1": [],
        "lr": [],
        **{f"val_mm_{i}": [] for i in range(5)},
        **{f"val_l1_{i}": [] for i in range(5)},
    }
    start_epoch = 1
    best_val_loss = float("inf")

    best_path = os.path.join(args.out_dir, f"{title}_best.pt")
    ckpt_path = os.path.join(args.out_dir, f"{title}_checkpoint.pt")
    csv_path = os.path.join(args.out_dir, f"{title}_history.csv")
    pdf_path = os.path.join(args.out_dir, f"{title}_report.pdf")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        history = ckpt["history"]
        best_val_loss = ckpt["best_val_loss"]
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_val={best_val_loss:.4e})")

    exec_model = compile_model(model, "COOAE")

    # 3. Training loop
    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        exec_model.train()
        tr_tot, tr_mm, tr_l1, n_tr = 0.0, 0.0, 0.0, 0
        for (xb,) in train_loader:
            xb = xb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = exec_model(xb)
            loss, l_mm, l_l1, _, _ = criterion(pred, xb)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()

            bs = xb.shape[0]
            tr_tot += loss.item() * bs
            tr_mm += l_mm.item() * bs
            tr_l1 += l_l1.item() * bs
            n_tr += bs

        exec_model.eval()
        va_tot, va_mm, va_l1, n_va = 0.0, 0.0, 0.0, 0
        va_mm_modes = np.zeros(5, dtype=np.float64)
        va_l1_modes = np.zeros(5, dtype=np.float64)
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device, non_blocking=True)
                pred = exec_model(xb)
                loss, l_mm, l_l1, mm_m, l1_m = criterion(pred, xb)
                bs = xb.shape[0]
                va_tot += loss.item() * bs
                va_mm += l_mm.item() * bs
                va_l1 += l_l1.item() * bs
                va_mm_modes += mm_m.cpu().numpy() * bs
                va_l1_modes += l1_m.cpu().numpy() * bs
                n_va += bs

        tr_tot /= n_tr; tr_mm /= n_tr; tr_l1 /= n_tr
        va_tot /= n_va; va_mm /= n_va; va_l1 /= n_va
        va_mm_modes /= n_va; va_l1_modes /= n_va
        cur_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(tr_tot)
        history["val_loss"].append(va_tot)
        history["train_mm"].append(tr_mm)
        history["val_mm"].append(va_mm)
        history["train_l1"].append(tr_l1)
        history["val_l1"].append(va_l1)
        history["lr"].append(cur_lr)
        for i in range(5):
            history[f"val_mm_{i}"].append(float(va_mm_modes[i]))
            history[f"val_l1_{i}"].append(float(va_l1_modes[i]))

        if va_tot < best_val_loss:
            best_val_loss = va_tot
            torch.save(model.state_dict(), best_path)

        if epoch % args.ckpt_every == 0 or epoch == args.epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "history": history,
                    "args": vars(args),
                },
                ckpt_path,
            )
            pd.DataFrame(history).to_csv(csv_path, index=False)

        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            elapsed = time.time() - t_start
            print(
                f"Epoch {epoch:4d}/{args.epochs} | lr={cur_lr:.2e} | "
                f"train={tr_tot:.3e} (mm={tr_mm:.2e}, l1={tr_l1:.2e}) | "
                f"val={va_tot:.3e} (mm={va_mm:.2e}, l1={va_l1:.2e}) | best={best_val_loss:.3e} | {elapsed:.0f}s",
                flush=True,
            )

    # 4. Evaluate best model on test set (physical inertial mismatch + IRMAE spectrum)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    preds_list, z_list = [], []
    test_loader = DataLoader(TensorDataset(torch.from_numpy(test_x10_sorted)), batch_size=args.batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in test_loader:
            xb = xb.to(device)
            z = model.lm(model.encode(xb))
            rec = model.decode(z)
            preds_list.append(rec.cpu().numpy())
            z_list.append(z.cpu().numpy())

    test_pred_10 = np.concatenate(preds_list, axis=0)
    z_all = np.concatenate(z_list, axis=0).astype(np.float64)
    z_centered = z_all - z_all.mean(axis=0, keepdims=True)
    latent_sv = np.linalg.svd(z_centered, compute_uv=False)

    test_mismatches = compute_inertial_mismatches_reim(
        pred_coorb=test_pred_10,
        pred_ophase=test_orb,
        pred_q=test_q,
        true_inertial=test_inert,
    )
    print(
        f"\nTest Inertial (2,2) Mismatch (N={len(test_mismatches)}): "
        f"Med={np.median(test_mismatches):.3e} | P90={np.percentile(test_mismatches, 90):.3e} | "
        f"P99={np.percentile(test_mismatches, 99):.3e} | Max={np.max(test_mismatches):.3e}"
    )

    pd.DataFrame(history).to_csv(csv_path, index=False)
    generate_pdf_report(pdf_path, title, history, test_mismatches, test_x10_sorted, test_pred_10, latent_sv)
    print(f"Saved best weights: {best_path}\nSaved checkpoint:   {ckpt_path}\nSaved history CSV:  {csv_path}")


if __name__ == "__main__":
    main()
