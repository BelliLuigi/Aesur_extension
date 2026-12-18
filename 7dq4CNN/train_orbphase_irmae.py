#!/usr/bin/env python3
"""
Train Narrow IRMAE Autoencoder for Orbital Phase (Dynamics/orbphase, float64)
using pure log(exact inertial (2,2) mismatch + eps) + L1 loss.

Matches COOAE_3's exact 80/10/10 split (np.random.default_rng(seed).permutation(n)).
No t=0 zero pin (orbphase[:, 0] spans [4.59, 6.24] rad).
No proxy losses or extra regularization terms.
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
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models_dyn import (
    LogMismatchL1Loss,
    OrbPhaseNarrowIRMAE,
    reconstruct_inertial_22_torch,
)
from utils import compute_inertial_mismatches_reim

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def parse_args():
    p = argparse.ArgumentParser(description="Train Narrow IRMAE for orbphase with exact log(MM) + L1 loss")
    p.add_argument("--data", type=str, default="./datasets/NRSur7dq4v2_dataset.hdf")
    p.add_argument("--out_dir", type=str, default="./runs/orbphase_irmae")
    p.add_argument("--title", type=str, default=None)

    # Architecture
    p.add_argument("--latent_dim", type=int, default=96)
    p.add_argument("--ae_neurons", type=int, default=256)
    p.add_argument("--lm_layers", type=int, default=4)

    # Loss: log(MM_exact + log_eps) + lambda_l1 * L1(orb_pred, orb_true)
    p.add_argument("--lambda_mm", type=float, default=1.0)
    p.add_argument("--lambda_l1", type=float, default=10.0)
    p.add_argument("--log_eps", type=float, default=1e-11)
    p.add_argument("--l1_beta", type=float, default=0.0, help="0.0 = exact L1 (default); >0 = SmoothL1 beta")

    # Optimization
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=5e-7)
    p.add_argument("--precond_freq", type=int, default=30)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ckpt_every", type=int, default=100)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--max_samples", type=int, default=0, help="0 = full dataset")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def generate_pdf_report(
    pdf_path: str,
    title: str,
    history: dict,
    test_mm: np.ndarray,
    test_true: np.ndarray,
    test_pred: np.ndarray,
    latent_sv: np.ndarray,
):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    times = np.arange(-3996.0, 100.0, 2.0)

    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f"{title} — Training Summary", fontsize=13, fontweight="bold")
        axes[0, 0].plot(epochs, history["train_loss"], label="Train", lw=1.3)
        axes[0, 0].plot(epochs, history["val_loss"], label="Val", lw=1.3)
        axes[0, 0].set_title("Total Loss (logMM + L1)"); axes[0, 0].set_xlabel("Epoch"); axes[0, 0].grid(True, alpha=0.3); axes[0, 0].legend()
        axes[0, 1].semilogy(epochs, history["train_mm"], label="Train MM", lw=1.3)
        axes[0, 1].semilogy(epochs, history["val_mm"], label="Val MM", lw=1.3)
        axes[0, 1].set_title("Exact Inertial (2,2) Mismatch"); axes[0, 1].set_xlabel("Epoch"); axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend()
        axes[1, 0].semilogy(epochs, history["train_l1"], label="Train L1", lw=1.3)
        axes[1, 0].semilogy(epochs, history["val_l1"], label="Val L1", lw=1.3)
        axes[1, 0].set_title("L1 Error (rad)"); axes[1, 0].set_xlabel("Epoch"); axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend()
        axes[1, 1].semilogy(epochs, history["lr"], color="#d62728", lw=1.4)
        axes[1, 1].set_title("Cosine Annealing LR"); axes[1, 1].set_xlabel("Epoch"); axes[1, 1].grid(True, alpha=0.3)
        plt.tight_layout(rect=[0, 0, 1, 0.96]); pdf.savefig(fig); plt.close(fig)

        med, p95, p99, mx = np.median(test_mm), np.percentile(test_mm, 95), np.percentile(test_mm, 99), np.max(test_mm)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        fig.suptitle(
            f"{title} — Test Inertial (2,2) Mismatch (oracle modes+q, N={len(test_mm):,})\n"
            f"Med={med:.2e} | P95={p95:.2e} | P99={p99:.2e} | Max={mx:.2e}",
            fontsize=11.5, fontweight="bold",
        )
        axes[0].hist(np.log10(np.clip(test_mm, 1e-16, 1.0)), bins=60, color="#2563eb", alpha=0.8, edgecolor="white", lw=0.3)
        axes[0].axvline(np.log10(max(med, 1e-16)), color="#059669", ls="--", lw=1.3, label=f"Med {med:.2e}")
        axes[0].axvline(np.log10(max(p99, 1e-16)), color="#dc2626", ls="--", lw=1.3, label=f"P99 {p99:.2e}")
        axes[0].set_xlabel("log10(Mismatch)"); axes[0].set_ylabel("Count"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)

        sv_norm = latent_sv / (latent_sv[0] + 1e-30)
        axes[1].semilogy(np.arange(1, len(sv_norm) + 1), np.maximum(sv_norm, 1e-16), lw=1.5, color="#1f77b4")
        axes[1].axhline(1e-3, color="gray", ls="--", lw=0.8)
        axes[1].set_title(f"IRMAE Latent SV (rank>1e-3: {int(np.sum(sv_norm > 1e-3))})")
        axes[1].set_xlabel("Singular Value Index"); axes[1].grid(True, alpha=0.3)

        worst_idx = int(np.argmax(test_mm))
        med_idx = int(np.argmin(np.abs(test_mm - med)))
        axes[2].plot(times, test_pred[med_idx] - test_true[med_idx], lw=1.2, label=f"Median (mm={test_mm[med_idx]:.1e})")
        axes[2].plot(times, test_pred[worst_idx] - test_true[worst_idx], lw=1.0, alpha=0.85, label=f"Worst (mm={test_mm[worst_idx]:.1e})")
        axes[2].set_title("Orbital Phase Residual (rad)"); axes[2].set_xlabel("t [M]"); axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.90]); pdf.savefig(fig); plt.close(fig)

    print(f"PDF report saved: {pdf_path}")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    title = args.title or f"orbphase_irmae_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    dtype = torch.float64
    torch.set_default_dtype(dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(
        f"=== {title} | device={device} | z={args.latent_dim} n={args.ae_neurons} l={args.lm_layers} | "
        f"loss=log(MM_exact+{args.log_eps:.0e})*{args.lambda_mm:g} + {args.lambda_l1:g}*L1(beta={args.l1_beta}) ==="
    )

    with h5py.File(args.data, "r") as f:
        n_total = f["Dynamics/orbphase"].shape[0]
        n = min(n_total, args.max_samples) if args.max_samples > 0 else n_total
        orb_all = f["Dynamics/orbphase"][:n].astype(np.float64)
        q_all = f["Dynamics/q_copr"][:n].astype(np.float64)
        coorb_all = f["Waveforms_coorb"][:n].astype(np.complex128)
        inert_all = f["Waveforms"][:n].astype(np.complex128)

    # Exact same split as COOAE_3 (cooAE2_train.py)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    idx_train = perm[:n_train]
    idx_val = perm[n_train:n_train + n_val]
    idx_test = np.sort(perm[n_train + n_val:])

    # Per-time-step standardization fitted on train split only (no t=0 zero pin)
    mu = orb_all[idx_train].mean(axis=0, keepdims=True)
    sd = np.maximum(orb_all[idx_train].std(axis=0, keepdims=True), 1e-12)
    orb_norm = (orb_all - mu) / sd

    mu_t = torch.from_numpy(mu).to(device=device, dtype=dtype)
    sd_t = torch.from_numpy(sd).to(device=device, dtype=dtype)

    norm_path = os.path.join(args.out_dir, f"{title}_norm_params.npz")
    np.savez(norm_path, mu=mu.squeeze(0), sd=sd.squeeze(0))

    pin = device.type == "cuda"
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(orb_norm[idx_train]),
            torch.from_numpy(orb_all[idx_train]),
            torch.from_numpy(q_all[idx_train]),
            torch.from_numpy(coorb_all[idx_train]),
            torch.from_numpy(inert_all[idx_train]),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=pin,
        num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(orb_norm[idx_val]),
            torch.from_numpy(orb_all[idx_val]),
            torch.from_numpy(q_all[idx_val]),
            torch.from_numpy(coorb_all[idx_val]),
            torch.from_numpy(inert_all[idx_val]),
        ),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=pin,
        num_workers=0,
    )
    print(f"Dataset loaded: N={n} (train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)})")

    model = OrbPhaseNarrowIRMAE(
        input_dim=orb_all.shape[1],
        latent_dim=args.latent_dim,
        n=args.ae_neurons,
        lm_layers=args.lm_layers,
    ).to(device=device, dtype=dtype)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: OrbPhaseNarrowIRMAE | params={n_params:,} | latent_dim={model.latent_dim}")

    criterion = LogMismatchL1Loss(
        lambda_mm=args.lambda_mm,
        lambda_l1=args.lambda_l1,
        log_eps=args.log_eps,
        l1_beta=args.l1_beta,
    ).to(device=device, dtype=dtype)

    optimizer = opt_add.SOAP(
        model.parameters(),
        lr=args.lr,
        betas=(0.95, 0.95),
        shampoo_beta=0.99,
        weight_decay=0.0,
        precondition_frequency=args.precond_freq,
        merge_dims=False,
        eps=1e-16,
    )
    total_steps = args.epochs * max(len(train_loader), 1)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.min_lr)

    history = {"train_loss": [], "val_loss": [], "train_mm": [], "val_mm": [], "train_l1": [], "val_l1": [], "lr": []}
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

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        tr_tot, tr_mm, tr_l1, n_tr = 0.0, 0.0, 0.0, 0
        for orb_n, orb_true, q_b, coorb_b, inert_b in train_loader:
            orb_n = orb_n.to(device, non_blocking=True)
            orb_true = orb_true.to(device, non_blocking=True)
            q_b = q_b.to(device, non_blocking=True)
            coorb_b = coorb_b.to(device, non_blocking=True)
            inert_b = inert_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred_norm = model(orb_n)
            pred_orb = pred_norm * sd_t + mu_t
            h_pred = reconstruct_inertial_22_torch(coorb_b, pred_orb, q_b)
            loss, l_mm, l_l1 = criterion(h_pred, inert_b, pred_orb, orb_true)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()

            bs = orb_n.shape[0]
            tr_tot += loss.item() * bs
            tr_mm += l_mm.item() * bs
            tr_l1 += l_l1.item() * bs
            n_tr += bs

        model.eval()
        va_tot, va_mm, va_l1, n_va = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for orb_n, orb_true, q_b, coorb_b, inert_b in val_loader:
                orb_n = orb_n.to(device, non_blocking=True)
                orb_true = orb_true.to(device, non_blocking=True)
                q_b = q_b.to(device, non_blocking=True)
                coorb_b = coorb_b.to(device, non_blocking=True)
                inert_b = inert_b.to(device, non_blocking=True)

                pred_orb = model(orb_n) * sd_t + mu_t
                h_pred = reconstruct_inertial_22_torch(coorb_b, pred_orb, q_b)
                loss, l_mm, l_l1 = criterion(h_pred, inert_b, pred_orb, orb_true)

                bs = orb_n.shape[0]
                va_tot += loss.item() * bs
                va_mm += l_mm.item() * bs
                va_l1 += l_l1.item() * bs
                n_va += bs

        tr_tot /= n_tr; tr_mm /= n_tr; tr_l1 /= n_tr
        va_tot /= n_va; va_mm /= n_va; va_l1 /= n_va
        cur_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(tr_tot)
        history["val_loss"].append(va_tot)
        history["train_mm"].append(tr_mm)
        history["val_mm"].append(va_mm)
        history["train_l1"].append(tr_l1)
        history["val_l1"].append(va_l1)
        history["lr"].append(cur_lr)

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
                    "mu": mu,
                    "sd": sd,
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

    # Evaluate best checkpoint on held-out test set via gwsurrogate
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    preds_list, z_list = [], []
    test_loader = DataLoader(TensorDataset(torch.from_numpy(orb_norm[idx_test])), batch_size=args.batch_size, shuffle=False)
    with torch.no_grad():
        for (orb_n,) in test_loader:
            orb_n = orb_n.to(device)
            z = model.encode(orb_n)
            pred_orb = model.decode(z) * sd_t + mu_t
            preds_list.append(pred_orb.cpu().numpy())
            z_list.append(z.cpu().numpy())

    test_pred = np.concatenate(preds_list, axis=0)
    z_all = np.concatenate(z_list, axis=0).astype(np.float64)
    latent_sv = np.linalg.svd(z_all - z_all.mean(axis=0, keepdims=True), compute_uv=False)

    test_mm = compute_inertial_mismatches_reim(
        pred_coorb=coorb_all[idx_test],
        pred_ophase=test_pred,
        pred_q=q_all[idx_test],
        true_inertial=inert_all[idx_test],
    )
    print(
        f"\nTest Inertial (2,2) Mismatch (oracle modes+q, N={len(test_mm)}): "
        f"Med={np.median(test_mm):.3e} | P90={np.percentile(test_mm, 90):.3e} | "
        f"P99={np.percentile(test_mm, 99):.3e} | Max={np.max(test_mm):.3e}"
    )

    pd.DataFrame(history).to_csv(csv_path, index=False)
    generate_pdf_report(pdf_path, title, history, test_mm, orb_all[idx_test], test_pred, latent_sv)
    print(f"Saved best weights: {best_path}\nSaved norm params:  {norm_path}\nSaved checkpoint:   {ckpt_path}\nSaved history CSV:  {csv_path}")


if __name__ == "__main__":
    main()
