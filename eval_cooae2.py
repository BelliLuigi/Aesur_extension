#!/usr/bin/env python3
"""Evaluate runs/COOAE2/cooAE_l2modes_2_best.pt on the 5-mode dataset and generate a 5-page PDF report."""

import argparse
import os
import sys
import time
import h5py
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "7dq4CNN"))

from models_coo import COOAE
from utils import coorb_complex_to_reim, compute_inertial_mismatches_reim

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
MODE_NAMES = ["(2,-2)", "(2,-1)", "(2,0)", "(2,+1)", "(2,+2)"]


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate COOAE2 checkpoint and generate full diagnostic PDF")
    p.add_argument("--data", type=str, default="./datasets/NRSur7dq4v2_dataset.hdf", help="5-mode HDF5 dataset")
    p.add_argument("--best_pt", type=str, default="./runs/COOAE2/cooAE_l2modes_2_best.pt")
    p.add_argument("--history_csv", type=str, default="./runs/COOAE2/cooAE_l2modes_2_history.csv")
    p.add_argument("--out_pdf", type=str, default="./runs/COOAE2/cooAE_l2modes_2_report.pdf")
    p.add_argument("--out_npz", type=str, default="./runs/COOAE2/cooAE_l2modes_2_test_mismatches.npz")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with h5py.File(args.data, "r") as f:
        if f["Waveforms_coorb"].ndim != 3 or f["Waveforms_coorb"].shape[1] != 5:
            raise ValueError(f"Expected Waveforms_coorb shape (N, 5, 2048), got {f['Waveforms_coorb'].shape}")
        n_total = f["Waveforms_coorb"].shape[0]
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n_total)
        idx_test_sorted = np.sort(perm[int(0.8 * n_total) + int(0.1 * n_total):])

        test_x10 = coorb_complex_to_reim(f["Waveforms_coorb"][idx_test_sorted]).astype(np.float64)
        test_inert = f["Waveforms"][idx_test_sorted]
        test_q = f["Dynamics/q_copr"][idx_test_sorted].astype(np.float64)
        test_orb = f["Dynamics/orbphase"][idx_test_sorted].astype(np.float64)
        test_params = f["Parameters"][idx_test_sorted].astype(np.float64)

    model = COOAE().to(device=device, dtype=torch.float64)
    model.load_state_dict(torch.load(args.best_pt, map_location=device, weights_only=True))
    model.eval()

    preds_list, z_list = [], []
    loader = DataLoader(TensorDataset(torch.from_numpy(test_x10)), batch_size=args.batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            z = model.lm(model.encode(xb))
            preds_list.append(model.decode(z).cpu().numpy())
            z_list.append(z.cpu().numpy())

    test_pred_10 = np.concatenate(preds_list, axis=0)
    z_all = np.concatenate(z_list, axis=0).astype(np.float64)

    test_mm = np.clip(
        compute_inertial_mismatches_reim(
            pred_coorb=test_pred_10,
            pred_ophase=test_orb,
            pred_q=test_q,
            true_inertial=test_inert,
        ),
        1e-16,
        1.0,
    )

    p_m = test_pred_10.reshape(-1, 5, 2, test_pred_10.shape[-1])
    t_m = test_x10.reshape(-1, 5, 2, test_x10.shape[-1])
    p_hat = p_m / np.sqrt((p_m * p_m).sum(axis=(2, 3), keepdims=True) + 1e-30)
    t_hat = t_m / np.sqrt((t_m * t_m).sum(axis=(2, 3), keepdims=True) + 1e-30)
    mode_mm = 0.5 * ((p_hat - t_hat) ** 2).sum(axis=(2, 3))

    z_c = z_all - z_all.mean(axis=0, keepdims=True)
    latent_sv = np.linalg.svd(z_c, compute_uv=False)
    sv_norm = latent_sv / (latent_sv[0] + 1e-30)

    q_arr = test_params[:, 0]
    chi1 = np.linalg.norm(test_params[:, 1:4], axis=1)
    chi2 = np.linalg.norm(test_params[:, 4:7], axis=1)
    chi_p = np.maximum(
        np.linalg.norm(test_params[:, 1:3], axis=1),
        ((3.0 + 4.0 / q_arr) / (4.0 + 3.0 * q_arr)) * np.linalg.norm(test_params[:, 4:6], axis=1),
    )

    for label, arr in [("ALL q∈[1,4]", test_mm), ("q∈[1,3.5]", test_mm[q_arr <= 3.5]), ("q∈(3.5,4]", test_mm[q_arr > 3.5])]:
        print(
            f"[{label:11s}] N={len(arr):5d} | med={np.median(arr):.3e} | p90={np.percentile(arr,90):.3e} | "
            f"p95={np.percentile(arr,95):.3e} | p99={np.percentile(arr,99):.3e} | max={np.max(arr):.3e} | "
            f"<1e-6={np.mean(arr<1e-6)*100:.1f}% | <1e-7={np.mean(arr<1e-7)*100:.1f}%"
        )

    np.savez_compressed(args.out_npz, test_mismatches=test_mm, mode_mm=mode_mm, latent_sv=latent_sv, test_params=test_params)

    df = pd.read_csv(args.history_csv)
    epochs = np.arange(1, len(df) + 1)
    times = np.arange(-3996.0, 100.0, 2.0)
    title = f"cooAE_l2modes_2 ({len(df)} ep logged, best ckpt)"

    with PdfPages(args.out_pdf) as pdf:
        # Page 1: Training curves
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f"{title} — Training Summary", fontsize=13, fontweight="bold")
        axes[0, 0].plot(epochs, df["train_loss"], label="Train", lw=1.3)
        axes[0, 0].plot(epochs, df["val_loss"], label="Val", lw=1.3)
        axes[0, 0].set_title("Total Weighted Loss (logMM + L1)"); axes[0, 0].set_xlabel("Epoch"); axes[0, 0].grid(True, alpha=0.3); axes[0, 0].legend()
        axes[0, 1].semilogy(epochs, df["train_mm"], label="Train MM", lw=1.3)
        axes[0, 1].semilogy(epochs, df["val_mm"], label="Val MM", lw=1.3)
        axes[0, 1].set_title("Weighted Co-orbital Mismatch"); axes[0, 1].set_xlabel("Epoch"); axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend()
        axes[1, 0].semilogy(epochs, df["train_l1"], label="Train L1", lw=1.3)
        axes[1, 0].semilogy(epochs, df["val_l1"], label="Val L1", lw=1.3)
        axes[1, 0].set_title("Weighted L1 Error"); axes[1, 0].set_xlabel("Epoch"); axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend()
        axes[1, 1].semilogy(epochs, df["lr"], color="#d62728", lw=1.4)
        axes[1, 1].set_title("Cosine Annealing LR"); axes[1, 1].set_xlabel("Epoch"); axes[1, 1].grid(True, alpha=0.3)
        plt.tight_layout(rect=[0, 0, 1, 0.96]); pdf.savefig(fig); plt.close(fig)

        # Page 2: Per-mode + Latent SV
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        fig.suptitle(f"{title} — Per-Mode Validation & IRMAE Latent Spectrum", fontsize=13, fontweight="bold")
        for i, mname in enumerate(MODE_NAMES):
            axes[0].semilogy(epochs, df[f"val_mm_{i}"], label=mname, lw=1.2)
            axes[1].semilogy(epochs, df[f"val_l1_{i}"], label=mname, lw=1.2)
        axes[0].set_title("Val Mismatch per Mode"); axes[0].set_xlabel("Epoch"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)
        axes[1].set_title("Val L1 per Mode"); axes[1].set_xlabel("Epoch"); axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)
        axes[2].semilogy(np.arange(1, len(sv_norm) + 1), np.maximum(sv_norm, 1e-16), lw=1.5, color="#1f77b4")
        axes[2].axhline(1e-4, color="red", ls="--", lw=0.8)
        axes[2].set_title(f"IRMAE Latent SV (rank>1e-4: {int(np.sum(sv_norm > 1e-4))})")
        axes[2].set_xlabel("Singular Value Index"); axes[2].grid(True, alpha=0.3)
        plt.tight_layout(rect=[0, 0, 1, 0.93]); pdf.savefig(fig); plt.close(fig)

        # Page 3: Inertial (2,2) mismatch distribution
        med, p90, p95, p99, mx = np.median(test_mm), np.percentile(test_mm, 90), np.percentile(test_mm, 95), np.percentile(test_mm, 99), np.max(test_mm)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        fig.suptitle(f"{title} — Test Inertial (2,2) Mismatch (N={len(test_mm):,})\nMed={med:.2e} | P90={p90:.2e} | P95={p95:.2e} | P99={p99:.2e} | Max={mx:.2e}", fontsize=12, fontweight="bold")
        axes[0].hist(np.log10(test_mm), bins=60, color="#2563eb", alpha=0.8, edgecolor="white", lw=0.4)
        axes[0].axvline(np.log10(med), color="#059669", ls="--", lw=1.4, label=f"Med {med:.2e}")
        axes[0].axvline(np.log10(p95), color="#f59e0b", ls="--", lw=1.4, label=f"P95 {p95:.2e}")
        axes[0].axvline(np.log10(p99), color="#dc2626", ls="--", lw=1.4, label=f"P99 {p99:.2e}")
        axes[0].set_xlabel("log10(Mismatch)"); axes[0].set_ylabel("Count"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)
        s_all = np.sort(test_mm)
        s_qr = np.sort(test_mm[q_arr <= 3.5])
        axes[1].semilogx(s_all, np.linspace(0, 1, len(s_all)), lw=1.8, color="#2563eb", label="All q∈[1,4]")
        axes[1].semilogx(s_qr, np.linspace(0, 1, len(s_qr)), lw=1.5, ls="--", color="#059669", label="q∈[1,3.5]")
        axes[1].set_xlabel("Inertial (2,2) Mismatch"); axes[1].set_ylabel("CDF"); axes[1].grid(True, which="both", alpha=0.3); axes[1].legend(fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.90]); pdf.savefig(fig); plt.close(fig)

        # Page 4: Overlays
        zoom = times >= -250.0; t_z = times[zoom]
        idx_med = int(np.argsort(test_mm)[len(test_mm) // 2]); idx_max = int(np.argmax(test_mm))
        fig, axes = plt.subplots(5, 2, figsize=(13, 11), sharex=True)
        fig.suptitle(f"{title} — Merger/Ringdown Overlay (True vs Pred)", fontsize=13, fontweight="bold")
        for col, (s_idx, label) in enumerate([
            (idx_med, f"Median (MM={test_mm[idx_med]:.2e}, q={q_arr[idx_med]:.2f}, chi_p={chi_p[idx_med]:.2f})"),
            (idx_max, f"Worst (MM={test_mm[idx_max]:.2e}, q={q_arr[idx_max]:.2f}, chi_p={chi_p[idx_max]:.2f})"),
        ]):
            for i, mname in enumerate(MODE_NAMES):
                ax = axes[i, col]
                ax.plot(t_z, test_x10[s_idx, 2 * i, zoom], color="#1f77b4", lw=1.3, label="Re true")
                ax.plot(t_z, test_pred_10[s_idx, 2 * i, zoom], color="#1f77b4", ls="--", lw=1.1, label="Re pred")
                ax.plot(t_z, test_x10[s_idx, 2 * i + 1, zoom], color="#ff7f0e", lw=1.3, label="Im true")
                ax.plot(t_z, test_pred_10[s_idx, 2 * i + 1, zoom], color="#ff7f0e", ls="--", lw=1.1, label="Im pred")
                ax.grid(True, alpha=0.25)
                if col == 0: ax.set_ylabel(mname, fontsize=9)
                if i == 0:
                    ax.set_title(label, fontsize=10, fontweight="bold")
                    if col == 0: ax.legend(ncol=2, fontsize=7, loc="upper left")
        axes[-1, 0].set_xlabel("Time t [M]"); axes[-1, 1].set_xlabel("Time t [M]")
        plt.tight_layout(rect=[0, 0, 1, 0.96]); pdf.savefig(fig); plt.close(fig)

        # Page 5: Mismatch vs Physical Parameters
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f"{title} — Inertial (2,2) Mismatch vs Physical Parameters", fontsize=13, fontweight="bold")
        for ax, xval, xlabel in [
            (axes[0, 0], q_arr, "Mass ratio q"),
            (axes[0, 1], chi_p, "Effective precessing spin chi_p"),
            (axes[1, 0], chi1, "Primary spin |chi_1|"),
            (axes[1, 1], chi2, "Secondary spin |chi_2|"),
        ]:
            ax.scatter(xval, test_mm, s=3, alpha=0.22, color="#2563eb", rasterized=True)
            bins = np.linspace(xval.min(), xval.max(), 13)
            xc, ym, y95 = [], [], []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                m = (xval >= b0) & (xval < b1)
                if m.sum() >= 10:
                    xc.append(0.5 * (b0 + b1)); ym.append(np.median(test_mm[m])); y95.append(np.percentile(test_mm[m], 95))
            ax.plot(xc, ym, "o-", color="#059669", lw=1.6, ms=4, label="Bin median")
            ax.plot(xc, y95, "s--", color="#dc2626", lw=1.4, ms=3.5, label="Bin P95")
            ax.set_yscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("Inertial (2,2) Mismatch")
            ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.96]); pdf.savefig(fig); plt.close(fig)

    print(f"Saved PDF: {args.out_pdf}\nSaved NPZ: {args.out_npz}")


if __name__ == "__main__":
    main()
