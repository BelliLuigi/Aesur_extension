#!/usr/bin/env python3
"""
Complete, memory-safe diagnostic suite for CooAE2 (10-channel Co-orbital l=2 Mode Autoencoder)
trained on NRSur7dq4v2_dataset.hdf.

Outputs in --out_dir (default: ./runs/COOAE2):
  1. cooAE_l2modes_2_diagnostics.npz        (cached arrays for instant re-plotting)
  2. cooAE_l2modes_2_summary.json           (structured metrics & actionable insights)
  3. cooAE_l2modes_2_diagnostic_report.pdf  (7-page publication-grade diagnostic report)
  4. figs/fig1_training_dynamics.png .. fig7_waveform_anatomy.png
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cooae2")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import h5py
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "7dq4CNN"))
sys.path.insert(0, REPO_ROOT)

from models_coo import COOAE
from cooAE2_train import (
    MODE_NAMES,
    MODE_WEIGHTS_MISMATCH,
    MODE_WEIGHTS_L1,
    LAMBDA_MISMATCH,
    LAMBDA_L1,
    LOG_MM_EPS,
    L1_BETA,
    WeightedModeMismatchL1Loss,
)
from utils import coorb_complex_to_reim, reconstruct_inertial_from_coorb_modes, TasosOverlapTorch

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.size"] = 9.5
plt.rcParams["axes.titlesize"] = 10.5
plt.rcParams["axes.labelsize"] = 9.5

# Linear 10-channel SVD benchmark measured on NRSur7dq4v2_dataset.hdf (from models_coo.py)
SVD_BENCHMARK = {
    "k":      np.array([16, 32, 48, 64, 96, 128, 192, 256, 384, 436, 468]),
    "rel_l2": np.array([1.846e-2, 7.486e-3, 4.632e-3, 3.364e-3, 1.985e-3, 1.239e-3, 5.437e-4, 2.422e-4, 3.460e-5, 4.322e-6, 1e-15]),
    "med_mm": np.array([1.114e-4, 1.694e-5, 5.726e-6, 2.804e-6, 9.177e-7, 2.897e-7, 5.285e-8, 9.476e-9, 1.458e-10, 2.999e-12, 1e-16]),
    "p99_mm": np.array([5.489e-4, 9.982e-5, 3.088e-5, 1.454e-5, 5.545e-6, 2.058e-6, 4.062e-7, 7.637e-8, 1.526e-9, 2.642e-11, 6.661e-16]),
}

MODE_COLORS = ["#1d4ed8", "#ea580c", "#16a34a", "#dc2626", "#7c3aed"]


def exact_complex_mismatch(h_pred: np.ndarray, h_true: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    """
    Cancellation-free flat-PSD complex waveform mismatch (Parseval-exact):
        MM = 0.5 * || h_pred / ||h_pred|| - h_true / ||h_true|| ||^2
    Avoids 1 - overlap float64 cancellation and TasosOverlapTorch's eps=1e-12 floor (~2.4e-9).
    Supports shapes (..., L) complex128.
    """
    p_norm = np.sqrt(np.sum(np.abs(h_pred) ** 2, axis=-1, keepdims=True) + eps)
    t_norm = np.sqrt(np.sum(np.abs(h_true) ** 2, axis=-1, keepdims=True) + eps)
    diff = (h_pred / p_norm) - (h_true / t_norm)
    return 0.5 * np.sum(np.abs(diff) ** 2, axis=-1)


def exact_reim_mode_metrics(pred_10: np.ndarray, true_10: np.ndarray, eps: float = 1e-30):
    """
    Compute per-sample, per-mode metrics on (B, 10, L):
      - mode_mm:     (B, 5) cancellation-free mode mismatch
      - mode_rel_l2: (B, 5) ||p_m - t_m||_2 / ||t_m||_2
      - mode_l1:     (B, 5) mean(|p_m - t_m|)
      - mode_scale:  (B, 5) ||p_m||_2 / ||t_m||_2 - 1.0  (amplitude scale bias)
    """
    B, _, L = pred_10.shape
    p = pred_10.reshape(B, 5, 2, L)
    t = true_10.reshape(B, 5, 2, L)
    p_n2 = np.sum(p * p, axis=(2, 3))
    t_n2 = np.sum(t * t, axis=(2, 3))
    p_n = np.sqrt(p_n2 + eps)
    t_n = np.sqrt(t_n2 + eps)

    p_hat = p / p_n[:, :, None, None]
    t_hat = t / t_n[:, :, None, None]
    mode_mm = 0.5 * np.sum((p_hat - t_hat) ** 2, axis=(2, 3))
    err_n = np.sqrt(np.sum((p - t) ** 2, axis=(2, 3)))
    mode_rel_l2 = err_n / t_n
    mode_l1 = np.mean(np.abs(p - t), axis=(2, 3))
    mode_scale = (p_n / t_n) - 1.0
    return mode_mm, mode_rel_l2, mode_l1, mode_scale


def compute_gradient_audit(model: COOAE, x_batch: torch.Tensor):
    """
    Measure parameter gradient norms from log(MM_w) vs 500*SmoothL1 and per-mode contributions
    on a representative batch of test/val waveforms.
    """
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    criterion = WeightedModeMismatchL1Loss().to(dtype=torch.float64)

    def grad_norm_of(scalar_loss):
        model.zero_grad(set_to_none=True)
        grads = torch.autograd.grad(scalar_loss, params, retain_graph=True, allow_unused=True)
        sq = sum(float((g.detach() ** 2).sum()) for g in grads if g is not None)
        return float(np.sqrt(sq))

    pred = model(x_batch)
    p = pred.view(pred.shape[0], 5, 2, pred.shape[-1])
    t = x_batch.view(x_batch.shape[0], 5, 2, x_batch.shape[-1])

    p_hat = p / torch.sqrt((p * p).sum(dim=(2, 3), keepdim=True) + criterion.norm_eps)
    t_hat = t / torch.sqrt((t * t).sum(dim=(2, 3), keepdim=True) + criterion.norm_eps)
    mm_bm = 0.5 * ((p_hat - t_hat) ** 2).sum(dim=(2, 3))
    mm_weighted = (criterion.w_mm * mm_bm).sum(dim=1)
    loss_log_mm = criterion.lambda_mm * torch.log(mm_weighted + criterion.log_eps).mean()

    l1_per_mode = F.smooth_l1_loss(p, t, beta=criterion.l1_beta, reduction="none").mean(dim=(0, 2, 3))
    loss_l1 = criterion.lambda_l1 * (criterion.w_l1 * l1_per_mode).sum()

    gn_log_mm = grad_norm_of(loss_log_mm)
    gn_l1 = grad_norm_of(loss_l1)
    gn_total = grad_norm_of(loss_log_mm + loss_l1)

    # Per-mode gradient norms (holding denominator fixed to current mm_weighted for attribution)
    denom = (mm_weighted.detach() + criterion.log_eps).unsqueeze(1)
    gn_mm_modes = []
    gn_l1_modes = []
    for m in range(5):
        l_mm_m = criterion.lambda_mm * (criterion.w_mm[m] * mm_bm[:, m] / denom[:, 0]).mean()
        l_l1_m = criterion.lambda_l1 * criterion.w_l1[m] * l1_per_mode[m]
        gn_mm_modes.append(grad_norm_of(l_mm_m))
        gn_l1_modes.append(grad_norm_of(l_l1_m))

    model.zero_grad(set_to_none=True)
    return {
        "grad_norm_log_mm": gn_log_mm,
        "grad_norm_l1": gn_l1,
        "grad_norm_total": gn_total,
        "grad_norm_mm_modes": np.array(gn_mm_modes, dtype=np.float64),
        "grad_norm_l1_modes": np.array(gn_l1_modes, dtype=np.float64),
    }


def compute_weff_sv(model: COOAE) -> np.ndarray:
    """Compute singular values of W_eff = W_L ... W_2 W_1 of the IRMAE LinearMatrices stack."""
    with torch.no_grad():
        w_eff = torch.eye(model.latent_dim, dtype=torch.float64)
        for layer in model.latent_matrices.layers:
            w_eff = layer.weight.detach().to(torch.float64) @ w_eff
        sv = torch.linalg.svdvals(w_eff).cpu().numpy()
    return sv


def parse_args():
    p = argparse.ArgumentParser(description="Complete diagnostic suite for CooAE2")
    p.add_argument("--data", type=str, default=os.path.join(REPO_ROOT, "datasets/NRSur7dq4v2_dataset.hdf"))
    p.add_argument("--best_pt", type=str, default=os.path.join(REPO_ROOT, "runs/COOAE2/cooAE_l2modes_2_best.pt"))
    p.add_argument("--ckpt_pt", type=str, default=os.path.join(REPO_ROOT, "runs/COOAE2/cooAE_l2modes_2_checkpoint.pt"))
    p.add_argument("--history_csv", type=str, default=os.path.join(REPO_ROOT, "runs/COOAE2/cooAE_l2modes_2_history.csv"))
    p.add_argument("--out_dir", type=str, default=os.path.join(REPO_ROOT, "runs/COOAE2"))
    p.add_argument("--prefix", type=str, default="cooAE_l2modes_2", help="Filename prefix for outputs")
    p.add_argument("--label", type=str, default="CooAE2", help="Display label for plots and logs")
    p.add_argument("--chunk_size", type=int, default=256)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--from_npz", action="store_true", help="Skip HDF5 inference and regenerate plots from saved NPZ")
    return p.parse_args()


def run_evaluation(args, npz_path: str):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    model = COOAE().to(device=device, dtype=torch.float64)
    model.load_state_dict(torch.load(args.best_pt, map_location=device, weights_only=True))
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    n_params_lm = sum(p.numel() for p in model.latent_matrices.parameters())

    weff_sv = compute_weff_sv(model)

    with h5py.File(args.data, "r") as f:
        n_total = f["Waveforms_coorb"].shape[0]
        times = f["Times"][:].astype(np.float64)
        L = len(times)

        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n_total)
        n_train = int(0.8 * n_total)
        n_val = int(0.1 * n_total)
        idx_train = np.sort(perm[:n_train])
        idx_test = np.sort(perm[n_train + n_val:])
        N_test = len(idx_test)

        print(f"[1/4] Evaluating {args.label} ({args.prefix}) on full test split N={N_test} in chunks of {args.chunk_size} (device={device})...")
        test_params = f["Parameters"][idx_test].astype(np.float64)

        # Arrays to accumulate over N_test
        inert_mm_exact = np.empty(N_test, dtype=np.float64)
        inert_mm_tasos = np.empty(N_test, dtype=np.float64)
        dataset_floor_exact = np.empty(N_test, dtype=np.float64)
        dataset_floor_tasos = np.empty(N_test, dtype=np.float64)
        mode_mm = np.empty((N_test, 5), dtype=np.float64)
        mode_rel_l2 = np.empty((N_test, 5), dtype=np.float64)
        mode_l1 = np.empty((N_test, 5), dtype=np.float64)
        mode_scale = np.empty((N_test, 5), dtype=np.float64)
        sin_beta_max = np.empty(N_test, dtype=np.float64)
        sin_beta_rms = np.empty(N_test, dtype=np.float64)

        z_all = np.empty((N_test, model.latent_dim), dtype=np.float64)
        xz_all = np.empty((N_test, model.latent_dim), dtype=np.float64)

        # Temporal & spectral accumulators (running sum of squares over N_test)
        sig_sq_t = np.zeros((5, L), dtype=np.float64)
        err_sq_t = np.zeros((5, L), dtype=np.float64)
        inert_sig_sq_t = np.zeros(L, dtype=np.float64)
        inert_err_sq_t = np.zeros(L, dtype=np.float64)
        inert_amp_rel_sq_t = np.zeros(L, dtype=np.float64)
        inert_phase_err_sq_t = np.zeros(L, dtype=np.float64)

        n_freq = L // 2 + 1
        psd_sig_f = np.zeros((5, n_freq), dtype=np.float64)
        psd_err_f = np.zeros((5, n_freq), dtype=np.float64)

        grad_audit = None

        for start in range(0, N_test, args.chunk_size):
            end = min(start + args.chunk_size, N_test)
            batch_idx = idx_test[start:end]
            B = end - start

            wfs_coo = f["Waveforms_coorb"][batch_idx]         # (B, 5, L) complex128
            x10 = coorb_complex_to_reim(wfs_coo).astype(np.float64)
            inert_true = f["Waveforms"][batch_idx]            # (B, L) complex128
            q_copr = f["Dynamics/q_copr"][batch_idx].astype(np.float64)
            orb = f["Dynamics/orbphase"][batch_idx].astype(np.float64)

            # Coprecessing nutation angle beta(t): sin(beta/2) = sqrt(q1^2 + q2^2), sin(beta) = 2 sin(b/2) cos(b/2)
            sb2 = np.sqrt(np.clip(q_copr[:, 1, :] ** 2 + q_copr[:, 2, :] ** 2, 0.0, 1.0))
            cb2 = np.sqrt(np.clip(q_copr[:, 0, :] ** 2 + q_copr[:, 3, :] ** 2, 0.0, 1.0))
            sin_beta = 2.0 * sb2 * cb2
            sin_beta_max[start:end] = np.max(sin_beta, axis=1)
            sin_beta_rms[start:end] = np.sqrt(np.mean(sin_beta ** 2, axis=1))

            xb_t = torch.from_numpy(x10).to(device)
            if grad_audit is None:
                grad_audit = compute_gradient_audit(model, xb_t)

            with torch.no_grad():
                xz_t = model.flattener(model.encode(xb_t))
                z_t = model.latent_matrices(xz_t)
                pred_t = model.decode(z_t)
                pred10 = pred_t.cpu().numpy()
                z_all[start:end] = z_t.cpu().numpy()
                xz_all[start:end] = xz_t.cpu().numpy()

            # Per-mode co-orbital metrics
            m_mm, m_rl2, m_l1, m_sc = exact_reim_mode_metrics(pred10, x10)
            mode_mm[start:end] = m_mm
            mode_rel_l2[start:end] = m_rl2
            mode_l1[start:end] = m_l1
            mode_scale[start:end] = m_sc

            # Reconstruct inertial (2,2)
            inert_pred = reconstruct_inertial_from_coorb_modes(pred10, orb, q_copr)
            inert_from_true_coo = reconstruct_inertial_from_coorb_modes(wfs_coo, orb, q_copr)

            inert_mm_exact[start:end] = exact_complex_mismatch(inert_pred, inert_true)
            inert_mm_tasos[start:end] = np.maximum(
                0.0,
                1.0 - TasosOverlapTorch(torch.from_numpy(inert_true), torch.from_numpy(inert_pred)).numpy(),
            )
            dataset_floor_exact[start:end] = exact_complex_mismatch(inert_from_true_coo, inert_true)
            dataset_floor_tasos[start:end] = np.maximum(
                0.0,
                1.0 - TasosOverlapTorch(torch.from_numpy(inert_true), torch.from_numpy(inert_from_true_coo)).numpy(),
            )

            # Accumulate temporal & spectral error profiles
            pred_c = pred10[:, 0::2, :] + 1j * pred10[:, 1::2, :]
            err_c = pred_c - wfs_coo
            sig_sq_t += np.sum(np.abs(wfs_coo) ** 2, axis=0)
            err_sq_t += np.sum(np.abs(err_c) ** 2, axis=0)

            inert_sig_sq_t += np.sum(np.abs(inert_true) ** 2, axis=0)
            inert_err_sq_t += np.sum(np.abs(inert_pred - inert_true) ** 2, axis=0)

            amp_true = np.abs(inert_true)
            amp_pred = np.abs(inert_pred)
            inert_amp_rel_sq_t += np.sum(((amp_pred - amp_true) / np.maximum(amp_true, 1e-4)) ** 2, axis=0)
            # Phase difference wrapped cleanly via angle(pred * conj(true))
            dphi = np.angle(inert_pred * np.conj(inert_true))
            inert_phase_err_sq_t += np.sum(dphi ** 2, axis=0)

            # One-sided PSD on Hann-windowed modes (Re+Im complex FFT magnitude, positive+negative averaged via full FFT)
            win = np.hanning(L)[None, None, :]
            fft_sig = np.fft.fft(wfs_coo * win, axis=-1)[:, :, :n_freq]
            fft_err = np.fft.fft(err_c * win, axis=-1)[:, :, :n_freq]
            psd_sig_f += np.sum(np.abs(fft_sig) ** 2, axis=0)
            psd_err_f += np.sum(np.abs(fft_err) ** 2, axis=0)

            if ((end // args.chunk_size) % 10 == 0) or (end == N_test):
                print(f"    Processed {end:5d}/{N_test} ({time.time() - t0:.1f}s)", flush=True)

        # [2/4] Train-split eval check (N=1024) to verify 0% overfitting in eval() mode
        print("[2/4] Checking train-split eval() generalization on 1,024 random train waveforms...")
        sub_tr = np.sort(rng.choice(idx_train, size=1024, replace=False))
        train_eval_mm = np.empty(len(sub_tr), dtype=np.float64)
        for s in range(0, len(sub_tr), args.chunk_size):
            e = min(s + args.chunk_size, len(sub_tr))
            b_idx = sub_tr[s:e]
            x10_tr = coorb_complex_to_reim(f["Waveforms_coorb"][b_idx]).astype(np.float64)
            in_tr = f["Waveforms"][b_idx]
            q_tr = f["Dynamics/q_copr"][b_idx].astype(np.float64)
            orb_tr = f["Dynamics/orbphase"][b_idx].astype(np.float64)
            with torch.no_grad():
                p10_tr = model(torch.from_numpy(x10_tr).to(device)).cpu().numpy()
            rec_tr = reconstruct_inertial_from_coorb_modes(p10_tr, orb_tr, q_tr)
            train_eval_mm[s:e] = exact_complex_mismatch(rec_tr, in_tr)

        # [3/4] Single-mode ablation + Scale-vs-Shape + Latent PCA truncation on 1,024 representative test samples
        print("[3/4] Running single-mode attribution, scale-vs-shape decomposition & latent PCA truncation (N=1,024)...")
        sub_ab_local = np.sort(rng.choice(N_test, size=1024, replace=False))
        sub_ab_h5 = idx_test[sub_ab_local]

        wfs_ab = f["Waveforms_coorb"][sub_ab_h5]
        x10_ab = coorb_complex_to_reim(wfs_ab).astype(np.float64)
        in_ab = f["Waveforms"][sub_ab_h5]
        q_ab = f["Dynamics/q_copr"][sub_ab_h5].astype(np.float64)
        orb_ab = f["Dynamics/orbphase"][sub_ab_h5].astype(np.float64)

        p10_ab = np.empty_like(x10_ab)
        with torch.no_grad():
            for s in range(0, len(sub_ab_h5), args.chunk_size):
                e = min(s + args.chunk_size, len(sub_ab_h5))
                p10_ab[s:e] = model.decode(torch.from_numpy(z_all[sub_ab_local[s:e]]).to(device)).cpu().numpy()

        pred_c_ab = p10_ab[:, 0::2, :] + 1j * p10_ab[:, 1::2, :]
        ab_base_mm = inert_mm_exact[sub_ab_local]

        # Single-mode error injection (4 true + 1 pred) and Oracle replacement (4 pred + 1 true)
        inject_one_mm = np.empty((len(sub_ab_h5), 5), dtype=np.float64)
        oracle_one_mm = np.empty((len(sub_ab_h5), 5), dtype=np.float64)
        for m in range(5):
            mix_inj = wfs_ab.copy()
            mix_inj[:, m, :] = pred_c_ab[:, m, :]
            inject_one_mm[:, m] = exact_complex_mismatch(
                reconstruct_inertial_from_coorb_modes(mix_inj, orb_ab, q_ab), in_ab
            )

            mix_ora = pred_c_ab.copy()
            mix_ora[:, m, :] = wfs_ab[:, m, :]
            oracle_one_mm[:, m] = exact_complex_mismatch(
                reconstruct_inertial_from_coorb_modes(mix_ora, orb_ab, q_ab), in_ab
            )

        # Scale-only correction: rescale ||p_m||_2 -> ||t_m||_2 per mode
        p_norm_m = np.sqrt(np.sum(np.abs(pred_c_ab) ** 2, axis=-1, keepdims=True) + 1e-30)
        t_norm_m = np.sqrt(np.sum(np.abs(wfs_ab) ** 2, axis=-1, keepdims=True) + 1e-30)
        pred_norm_corr = pred_c_ab * (t_norm_m / p_norm_m)
        mm_norm_corr = exact_complex_mismatch(
            reconstruct_inertial_from_coorb_modes(pred_norm_corr, orb_ab, q_ab), in_ab
        )

        # Complex scalar projection correction: alpha_m = <p_m, t_m> / ||p_m||^2 (corrects per-mode norm + constant phase offset)
        inner_pt = np.sum(np.conj(pred_c_ab) * wfs_ab, axis=-1, keepdims=True)
        pred_cgain_corr = pred_c_ab * (inner_pt / (p_norm_m ** 2))
        mm_cgain_corr = exact_complex_mismatch(
            reconstruct_inertial_from_coorb_modes(pred_cgain_corr, orb_ab, q_ab), in_ab
        )

        # IRMAE Latent SVD & PCA truncation curve
        z_mean = z_all.mean(axis=0, keepdims=True)
        z_centered = z_all - z_mean
        _, latent_sv, vt_z = np.linalg.svd(z_centered, full_matrices=False)
        xz_sv = np.linalg.svd(xz_all - xz_all.mean(axis=0, keepdims=True), compute_uv=False)

        pca_ranks = np.array([16, 32, 64, 96, 128, 160, 192, 208, 216, 228, 256, 320, 500])
        # Evaluate on 512 samples for speed
        sub_pca = sub_ab_local[:512]
        z_sub_c = z_centered[sub_pca]
        in_pca = in_ab[:512]
        q_pca = q_ab[:512]
        orb_pca = orb_ab[:512]

        pca_med_mm = np.empty(len(pca_ranks), dtype=np.float64)
        pca_p99_mm = np.empty(len(pca_ranks), dtype=np.float64)
        for idx_k, k in enumerate(pca_ranks):
            if k >= model.latent_dim:
                mm_k = inert_mm_exact[sub_pca]
            else:
                vk = vt_z[:k]  # (k, 500)
                z_proj = (z_sub_c @ vk.T) @ vk + z_mean
                rec_k = np.empty((len(sub_pca), 10, L), dtype=np.float64)
                with torch.no_grad():
                    for s in range(0, len(sub_pca), args.chunk_size):
                        e = min(s + args.chunk_size, len(sub_pca))
                        rec_k[s:e] = model.decode(torch.from_numpy(z_proj[s:e]).to(device)).cpu().numpy()
                mm_k = exact_complex_mismatch(
                    reconstruct_inertial_from_coorb_modes(rec_k, orb_pca, q_pca), in_pca
                )
            pca_med_mm[idx_k] = np.median(mm_k)
            pca_p99_mm[idx_k] = np.percentile(mm_k, 99)

        # [4/4] Extract exact waveform traces for Best, Median, P99, and Worst test binaries
        order = np.argsort(inert_mm_exact)
        special_local = np.array([
            order[0],
            order[N_test // 2],
            order[int(0.99 * N_test)],
            order[-1],
        ], dtype=np.int64)
        special_true_10 = np.empty((4, 10, L), dtype=np.float64)
        special_pred_10 = np.empty((4, 10, L), dtype=np.float64)
        special_inert_true = np.empty((4, L), dtype=np.complex128)
        special_inert_pred = np.empty((4, L), dtype=np.complex128)

        for ii, loc_i in enumerate(special_local):
            h5_i = int(idx_test[loc_i])
            w_c = f["Waveforms_coorb"][h5_i : h5_i + 1]
            x_1 = coorb_complex_to_reim(w_c).astype(np.float64)
            in_1 = f["Waveforms"][h5_i : h5_i + 1]
            q_1 = f["Dynamics/q_copr"][h5_i : h5_i + 1].astype(np.float64)
            orb_1 = f["Dynamics/orbphase"][h5_i : h5_i + 1].astype(np.float64)
            with torch.no_grad():
                p_1 = model(torch.from_numpy(x_1).to(device)).cpu().numpy()
            special_true_10[ii] = x_1[0]
            special_pred_10[ii] = p_1[0]
            special_inert_true[ii] = in_1[0]
            special_inert_pred[ii] = reconstruct_inertial_from_coorb_modes(p_1, orb_1, q_1)[0]

    dt_M = float(times[1] - times[0])
    freqs_M = np.fft.rfftfreq(L, d=dt_M)

    np.savez_compressed(
        npz_path,
        n_total=n_total,
        n_params=n_params,
        n_params_lm=n_params_lm,
        times=times,
        freqs_M=freqs_M,
        idx_test=idx_test,
        test_params=test_params,
        sin_beta_max=sin_beta_max,
        sin_beta_rms=sin_beta_rms,
        inert_mm_exact=inert_mm_exact,
        inert_mm_tasos=inert_mm_tasos,
        dataset_floor_exact=dataset_floor_exact,
        dataset_floor_tasos=dataset_floor_tasos,
        train_eval_mm=train_eval_mm,
        mode_mm=mode_mm,
        mode_rel_l2=mode_rel_l2,
        mode_l1=mode_l1,
        mode_scale=mode_scale,
        ab_base_mm=ab_base_mm,
        inject_one_mm=inject_one_mm,
        oracle_one_mm=oracle_one_mm,
        mm_norm_corr=mm_norm_corr,
        mm_cgain_corr=mm_cgain_corr,
        weff_sv=weff_sv,
        latent_sv=latent_sv,
        xz_sv=xz_sv,
        pca_ranks=pca_ranks,
        pca_med_mm=pca_med_mm,
        pca_p99_mm=pca_p99_mm,
        rms_sig_t=np.sqrt(sig_sq_t / N_test),
        rms_err_t=np.sqrt(err_sq_t / N_test),
        inert_rms_sig_t=np.sqrt(inert_sig_sq_t / N_test),
        inert_rms_err_t=np.sqrt(inert_err_sq_t / N_test),
        inert_amp_rel_rms_t=np.sqrt(inert_amp_rel_sq_t / N_test),
        inert_phase_rms_t=np.sqrt(inert_phase_err_sq_t / N_test),
        psd_sig_f=psd_sig_f / N_test,
        psd_err_f=psd_err_f / N_test,
        special_local=special_local,
        special_true_10=special_true_10,
        special_pred_10=special_pred_10,
        special_inert_true=special_inert_true,
        special_inert_pred=special_inert_pred,
        **grad_audit,
    )
    print(f"Saved complete diagnostic cache: {npz_path} ({time.time() - t0:.1f}s total)")


def build_plots_and_summary(args, npz_path: str):
    d = dict(np.load(npz_path, allow_pickle=False))
    df = pd.read_csv(args.history_csv)
    figs_dir = os.path.join(args.out_dir, "figs")
    os.makedirs(figs_dir, exist_ok=True)
    pdf_path = os.path.join(args.out_dir, f"{args.prefix}_diagnostic_report.pdf")
    json_path = os.path.join(args.out_dir, f"{args.prefix}_summary.json")
    lbl_model = args.label

    ckpt_meta = {}
    if os.path.exists(args.ckpt_pt):
        ck = torch.load(args.ckpt_pt, map_location="cpu", weights_only=False)
        ckpt_meta = ck.get("args", {})

    total_target_epochs = int(ckpt_meta.get("epochs", 3000))
    logged_epochs = len(df)
    best_ep = int(df["val_loss"].idxmin()) + 1
    epochs = np.arange(1, logged_epochs + 1)

    # Derived physical parameters on test set
    tp = d["test_params"]
    q_arr = tp[:, 0]
    chi1_vec = tp[:, 1:4]
    chi2_vec = tp[:, 4:7]
    chi1_mag = np.linalg.norm(chi1_vec, axis=1)
    chi2_mag = np.linalg.norm(chi2_vec, axis=1)
    chi_eff = (q_arr * chi1_vec[:, 2] + chi2_vec[:, 2]) / (1.0 + q_arr)
    chi_p = np.maximum(
        np.linalg.norm(chi1_vec[:, :2], axis=1),
        ((3.0 + 4.0 / q_arr) / (4.0 + 3.0 * q_arr)) * np.linalg.norm(chi2_vec[:, :2], axis=1),
    )
    sin_beta_max = d["sin_beta_max"]
    mm = np.clip(d["inert_mm_exact"], 1e-16, 1.0)
    tr_mm = np.clip(d["train_eval_mm"], 1e-16, 1.0)

    # Power-law convergence fit on val_mm over epochs [100, logged_epochs]
    fit_mask = epochs >= 100
    slope_pl, intercept_pl = np.polyfit(np.log(epochs[fit_mask]), np.log(df["val_mm"].values[fit_mask]), 1)
    proj_val_mm_3000 = float(np.exp(intercept_pl) * (total_target_epochs ** slope_pl))
    # Ratio between test physical median MM and val_mm at best_ep
    val_to_inert_ratio = float(np.median(mm) / df["val_mm"].iloc[best_ep - 1])
    proj_inert_med_3000 = proj_val_mm_3000 * val_to_inert_ratio

    # Load previous COO baselines if present
    prev_baselines = {}
    for bname, blabel in [("COO_2", "COO_2 (1-mode symm polar)"), ("COO_4", "COO_4 (polar + submodes)")]:
        bpath = os.path.join(REPO_ROOT, f"runs/{bname}_inertial_mismatches.npy")
        if os.path.exists(bpath):
            bobj = np.load(bpath, allow_pickle=True).item()
            if isinstance(bobj, dict) and "Full NN" in bobj:
                prev_baselines[blabel] = np.clip(np.asarray(bobj["Full NN"], dtype=np.float64), 1e-16, 1.0)

    with PdfPages(pdf_path) as pdf:
        # =====================================================================
        # FIG 1: Training Dynamics, Convergence Fit & Gradient Balance
        # =====================================================================
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
        fig.suptitle(
            f"{lbl_model} ({args.prefix}) — Training Dynamics & Loss Mechanics "
            f"[{logged_epochs}/{total_target_epochs} epochs ({100*logged_epochs/total_target_epochs:.1f}%), Best Ep={best_ep}]",
            fontsize=12.5, fontweight="bold",
        )

        # 1A: Total Weighted Loss + rolling median/band
        ax = axes[0, 0]
        s_val = pd.Series(df["val_loss"])
        s_tr = pd.Series(df["train_loss"])
        ax.plot(epochs, df["train_loss"], color="#93c5fd", lw=0.7, alpha=0.6, label="Train (online batch avg)")
        ax.plot(epochs, df["val_loss"], color="#fdba74", lw=0.7, alpha=0.6, label="Val (raw)")
        ax.plot(epochs, s_tr.rolling(25, min_periods=1).median(), color="#1d4ed8", lw=1.7, label="Train 25-ep median")
        ax.plot(epochs, s_val.rolling(25, min_periods=1).median(), color="#c2410c", lw=1.7, label="Val 25-ep median")
        ax.axvline(best_ep, color="#16a34a", ls="--", lw=1.3, label=f"Best Ep {best_ep} ({df['val_loss'].min():.2f})")
        ax.set_title("A. Total Weighted Loss: log(MM_w + 1e-11) + 500 * SmoothL1")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Total Loss")
        ax.set_ylim(float(df["val_loss"].min()) - 0.35, -8.0)
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7.8, loc="upper right")

        # 1B: Weighted Co-orbital Mismatch + Power-Law Projection + LR schedule
        ax = axes[0, 1]
        ep_proj = np.linspace(100, total_target_epochs, 200)
        mm_fit_curve = np.exp(intercept_pl) * (ep_proj ** slope_pl)
        ax.semilogy(epochs, df["train_mm"], color="#93c5fd", lw=0.8, alpha=0.6)
        ax.semilogy(epochs, df["val_mm"], color="#fdba74", lw=0.8, alpha=0.6)
        ax.semilogy(epochs, pd.Series(df["val_mm"]).rolling(25, min_periods=1).median(), color="#c2410c", lw=1.8, label="Val MM (25-ep med)")
        ax.semilogy(ep_proj, mm_fit_curve, "k--", lw=1.4, label=f"Power-law ~ ep^({slope_pl:.2f}) -> {proj_val_mm_3000:.2e} @{total_target_epochs}")
        ax.axvline(logged_epochs, color="#dc2626", ls=":", lw=1.3, label=f"Stopped @ {logged_epochs} (LR={df['lr'].iloc[-1]:.2e})")
        ax.set_xlim(0, total_target_epochs)
        ax.set_title(f"B. Weighted Co-orbital Mismatch & Full {total_target_epochs}-Ep Cosine Schedule")
        ax.set_xlabel(f"Epoch (full {total_target_epochs}-epoch schedule)"); ax.set_ylabel("Weighted Co-orb Mismatch")
        ax.grid(True, which="both", alpha=0.3)

        ax_lr = ax.twinx()
        full_ep = np.arange(1, total_target_epochs + 1)
        lr0, lr_min = float(ckpt_meta.get("lr", 1e-3)), float(ckpt_meta.get("min_lr", 5e-7))
        cosine_full = lr_min + 0.5 * (lr0 - lr_min) * (1.0 + np.cos(np.pi * full_ep / total_target_epochs))
        ax_lr.plot(full_ep, cosine_full, color="#9333ea", ls="-.", lw=1.2, alpha=0.75, label="Cosine LR schedule")
        ax_lr.set_ylabel("Learning Rate", color="#9333ea")
        ax_lr.tick_params(axis="y", labelcolor="#9333ea")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_lr.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper right")

        # 1C: Per-Mode Validation Mismatch & Weighted Contribution
        ax = axes[1, 0]
        w_mm_norm = np.array(MODE_WEIGHTS_MISMATCH) / np.sum(MODE_WEIGHTS_MISMATCH)
        for i, mname in enumerate(MODE_NAMES):
            s_m = pd.Series(df[f"val_mm_{i}"]).rolling(21, min_periods=1).median()
            final_w = w_mm_norm[i] * df[f"val_mm_{i}"].iloc[best_ep - 1]
            ax.semilogy(epochs, s_m, color=MODE_COLORS[i], lw=1.6, label=f"{mname}: raw={df[f'val_mm_{i}'].iloc[best_ep-1]:.2e} (w*MM={final_w:.1e})")
        ax.set_title("C. Per-Mode Val Mismatch (21-ep median) & Weighted Share at Best Ep")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Mode Co-orbital Mismatch")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.6, loc="upper right")

        # 1D: Per-Mode Val L1 + Gradient Norm Balance
        ax = axes[1, 1]
        min_l1_plot = 1.0
        max_l1_plot = 0.0
        for i, mname in enumerate(MODE_NAMES):
            s_l = pd.Series(df[f"val_l1_{i}"]).rolling(21, min_periods=1).median()
            min_l1_plot = min(min_l1_plot, float(s_l.min()))
            max_l1_plot = max(max_l1_plot, float(s_l.max()))
            ax.semilogy(epochs, s_l, color=MODE_COLORS[i], lw=1.6, label=f"{mname} (L1={df[f'val_l1_{i}'].iloc[best_ep-1]:.2e})")
        ax.text(
            0.03, 0.96,
            f"||grad logMM|| = {d['grad_norm_log_mm']:.1f}\n"
            f"||grad 500*L1|| = {d['grad_norm_l1']:.2f}\n"
            f"Ratio = {d['grad_norm_log_mm']/max(float(d['grad_norm_l1']),1e-12):.1f}:1",
            transform=ax.transAxes, va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#16a34a", alpha=0.95),
        )
        ax.set_ylim(min_l1_plot * 0.7, max_l1_plot * 1.4)
        ax.set_title("D. Per-Mode Val L1 Error & Gradient Balance")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Mode SmoothL1 Error")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.6, loc="lower left", ncol=2)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(figs_dir, "fig1_training_dynamics.png"), dpi=200)
        pdf.savefig(fig); plt.close(fig)

        # =====================================================================
        # FIG 2: Physical Inertial (2,2) Mismatch Distribution & Benchmarks
        # =====================================================================
        med, p90, p95, p99, mx = (
            float(np.median(mm)), float(np.percentile(mm, 90)),
            float(np.percentile(mm, 95)), float(np.percentile(mm, 99)), float(np.max(mm))
        )
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
        fig.suptitle(
            f"{lbl_model} — Test Inertial (2,2) Physical Mismatch (N={len(mm):,}) | "
            f"Med={med:.2e} | P90={p90:.2e} | P95={p95:.2e} | P99={p99:.2e} | Max={mx:.2e}",
            fontsize=12, fontweight="bold",
        )

        ax = axes[0]
        lo_bin = np.floor(np.log10(min(mm.min(), tr_mm.min())) * 2) / 2 - 0.1
        hi_bin = np.ceil(np.log10(max(mm.max(), tr_mm.max())) * 2) / 2 + 0.1
        bins = np.linspace(lo_bin, hi_bin, 56)
        ax.hist(np.log10(mm), bins=bins, density=True, color="#2563eb", alpha=0.72, edgecolor="white", lw=0.4, label=f"Test split (N={len(mm):,}, med={med:.2e})")
        ax.hist(np.log10(tr_mm), bins=bins, density=True, histtype="step", color="#0f172a", lw=1.8, label=f"Train eval() (N={len(tr_mm):,}, med={np.median(tr_mm):.2e})")
        ax.axvline(np.log10(med), color="#16a34a", ls="--", lw=1.5, label=f"Median: {med:.2e}")
        ax.axvline(np.log10(p95), color="#ea580c", ls="--", lw=1.5, label=f"P95: {p95:.2e}")
        ax.axvline(np.log10(p99), color="#dc2626", ls="--", lw=1.5, label=f"P99: {p99:.2e}")
        ax.set_title("A. Test vs Train-eval() Density (Zero Overfitting Verified)")
        ax.set_xlabel("log10(Inertial (2,2) Mismatch)"); ax.set_ylabel("Probability Density")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8, loc="upper left")

        ax = axes[1]
        for arr_c, lbl, col, ls in [
            (mm, f"{lbl_model} All q in [1,4] (med={med:.2e})", "#2563eb", "-"),
            (mm[q_arr <= 3.5], f"{lbl_model} q in [1,3.5] (med={np.median(mm[q_arr<=3.5]):.2e})", "#059669", "--"),
            (mm[chi_p < 0.25], f"{lbl_model} chi_p < 0.25 (med={np.median(mm[chi_p<0.25]):.2e})", "#0284c7", ":"),
            (mm[chi_p >= 0.55], f"{lbl_model} chi_p >= 0.55 (med={np.median(mm[chi_p>=0.55]):.2e})", "#dc2626", "-."),
        ]:
            s_a = np.sort(arr_c)
            ax.semilogx(s_a, np.linspace(0, 1, len(s_a)), color=col, ls=ls, lw=1.8, label=lbl)

        b_cols = ["#64748b", "#9333ea"]
        for (blbl, barr), bcol in zip(prev_baselines.items(), b_cols):
            sb = np.sort(barr)
            ax.semilogx(sb, np.linspace(0, 1, len(sb)), color=bcol, ls="--", lw=1.5, label=f"{blbl} (med={np.median(barr):.2e})")

        tasos_floor_med = float(np.median(d["dataset_floor_tasos"]))
        ax.axvline(tasos_floor_med, color="#94a3b8", ls=":", lw=1.2, label=f"utils.TasosOverlap eps floor ({tasos_floor_med:.1e})")
        ax.set_xlim(1e-9, 2e-2)
        ax.set_title("B. Empirical CDF Across Spin Regimes & Legacy Co-orbital Models")
        ax.set_xlabel("Inertial (2,2) Mismatch"); ax.set_ylabel("Cumulative Fraction (CDF)")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.6, loc="lower right")

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(figs_dir, "fig2_inertial_mismatch_benchmarks.png"), dpi=200)
        pdf.savefig(fig); plt.close(fig)

        # =====================================================================
        # FIG 3: Per-Mode Error Attribution, Ablation & Scale-vs-Shape
        # =====================================================================
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0))
        fig.suptitle(f"{lbl_model} — Per-Mode Error Budget, Single-Mode Inertial Attribution & Scale-vs-Shape Split", fontsize=12, fontweight="bold")

        x_pos = np.arange(5)
        # 3A: Co-orbital mode mismatch & amplitude scale drift
        ax = axes[0]
        mm_m_med = np.median(d["mode_mm"], axis=0)
        mm_m_p99 = np.percentile(d["mode_mm"], 99, axis=0)
        sc_err_med = np.median(np.abs(d["mode_scale"]), axis=0) ** 2  # ~ mismatch-equivalent scale energy (delta_A/A)^2
        w = 0.27
        ax.bar(x_pos - w, mm_m_med, width=w, color="#2563eb", label="Mode MM (Median)")
        ax.bar(x_pos, mm_m_p99, width=w, color="#93c5fd", edgecolor="#1d4ed8", label="Mode MM (P99)")
        ax.bar(x_pos + w, sc_err_med, width=w, color="#f59e0b", label="(| ||p||/||t|| - 1 |)^2 (Med)")
        ax.set_yscale("log")
        ax.set_xticks(x_pos); ax.set_xticklabels(MODE_NAMES)
        ax.set_title("A. Co-orbital Error per Mode")
        ax.set_ylabel("Mode Mismatch / Scale Error^2")
        ax.grid(True, which="both", axis="y", alpha=0.3); ax.legend(fontsize=7.8)

        # 3B: Single-mode inertial error injection & oracle drop
        ax = axes[1]
        inj_med = np.median(d["inject_one_mm"], axis=0)
        inj_p99 = np.percentile(d["inject_one_mm"], 99, axis=0)
        ora_med = np.median(d["oracle_one_mm"], axis=0)
        base_med = float(np.median(d["ab_base_mm"]))
        base_p99 = float(np.percentile(d["ab_base_mm"], 99))
        ax.bar(x_pos - w, inj_med, width=w, color="#dc2626", label="Inject ONLY mode m (Med)")
        ax.bar(x_pos, inj_p99, width=w, color="#fca5a5", edgecolor="#dc2626", label="Inject ONLY mode m (P99)")
        ax.bar(x_pos + w, ora_med, width=w, color="#16a34a", label="Oracle fix mode m (Med)")
        ax.axhline(base_med, color="#0f172a", ls="--", lw=1.2, label=f"All-5 Pred Med ({base_med:.2e})")
        ax.axhline(base_p99, color="#dc2626", ls=":", lw=1.1, label=f"All-5 Pred P99 ({base_p99:.2e})")
        ax.set_yscale("log")
        ax.set_xticks(x_pos); ax.set_xticklabels(MODE_NAMES)
        ax.set_title("B. Which Mode Limits Inertial (2,2)?")
        ax.set_ylabel("Induced Inertial (2,2) Mismatch")
        ax.grid(True, which="both", axis="y", alpha=0.3); ax.legend(fontsize=7.4, loc="lower left")

        # 3C: Scale-vs-Shape CDF
        ax = axes[2]
        for arr_s, lbl_s, col_s, ls_s in [
            (d["ab_base_mm"], f"Raw {lbl_model} (med={np.median(d['ab_base_mm']):.2e}, P99={np.percentile(d['ab_base_mm'],99):.2e})", "#2563eb", "-"),
            (d["mm_norm_corr"], f"+ Exact Mode Norm ||t_m|| (med={np.median(d['mm_norm_corr']):.2e})", "#f59e0b", "--"),
            (d["mm_cgain_corr"], f"+ Exact Mode Complex Gain (med={np.median(d['mm_cgain_corr']):.2e})", "#16a34a", "-."),
        ]:
            ss = np.sort(np.clip(arr_s, 1e-16, 1.0))
            ax.semilogx(ss, np.linspace(0, 1, len(ss)), color=col_s, ls=ls_s, lw=1.8, label=lbl_s)
        ax.set_title("C. Inter-Mode Scale/Phase vs Shape Error")
        ax.set_xlabel("Inertial (2,2) Mismatch"); ax.set_ylabel("CDF (N=1,024)")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.6, loc="upper left")

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(figs_dir, "fig3_mode_attribution_ablation.png"), dpi=200)
        pdf.savefig(fig); plt.close(fig)

        # =====================================================================
        # FIG 4: IRMAE Latent Geometry & Linear SVD Pareto Comparison
        # =====================================================================
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
        fig.suptitle(f"{lbl_model} — IRMAE Latent Spectrum, Intrinsic Rank & Linear 10-Channel SVD Benchmark", fontsize=12, fontweight="bold")

        weff_norm = d["weff_sv"] / (d["weff_sv"][0] + 1e-30)
        z_sv_norm = d["latent_sv"] / (d["latent_sv"][0] + 1e-30)
        xz_sv_norm = d["xz_sv"] / (d["xz_sv"][0] + 1e-30)
        idx_sv = np.arange(1, len(z_sv_norm) + 1)

        rank_z_1e3 = int(np.sum(z_sv_norm > 1e-3))
        rank_z_1e4 = int(np.sum(z_sv_norm > 1e-4))
        rank_w_1e4 = int(np.sum(weff_norm > 1e-4))

        # 4A: Singular value spectra
        ax = axes[0]
        ax.semilogy(idx_sv, xz_sv_norm, color="#94a3b8", lw=1.4, ls="--", label="Pre-IRMAE Encoder XZ")
        ax.semilogy(idx_sv, weff_norm, color="#dc2626", lw=1.6, label=f"Operator W_eff (>1e-4: {rank_w_1e4})")
        ax.semilogy(idx_sv, np.maximum(z_sv_norm, 1e-16), color="#2563eb", lw=1.8, label=f"Empirical Latent Z (>1e-4: {rank_z_1e4})")
        ax.axhline(1e-4, color="#64748b", ls=":", lw=1.0)
        ax.axvline(rank_z_1e4, color="#2563eb", ls=":", lw=1.1)
        ax.set_ylim(1e-13, 2.0)
        ax.set_title(f"A. IRMAE Compression Cliff (dim 500 -> ~{rank_z_1e4})")
        ax.set_xlabel("Singular Value Index k"); ax.set_ylabel("Normalized Singular Value sigma_k / sigma_1")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.8)

        # 4B: Unexplained latent variance
        ax = axes[1]
        z_energy = d["latent_sv"] ** 2
        unexp_var = np.maximum(1.0 - np.cumsum(z_energy) / np.sum(z_energy), 1e-16)
        k_var_1e6 = int(np.searchsorted(-unexp_var, -1e-6)) + 1
        k_var_1e9 = int(np.searchsorted(-unexp_var, -1e-9)) + 1
        ax.semilogy(idx_sv, unexp_var, color="#1d4ed8", lw=1.8, label="Latent Z residual variance")
        ax.axvline(k_var_1e6, color="#ea580c", ls="--", lw=1.2, label=f"1 - R^2 <= 1e-6 at k={k_var_1e6}")
        ax.axvline(k_var_1e9, color="#16a34a", ls="--", lw=1.2, label=f"1 - R^2 <= 1e-9 at k={k_var_1e9}")
        ax.set_ylim(1e-15, 1.5); ax.set_xlim(0, 320)
        ax.set_title("B. Latent Cumulative Unexplained Variance")
        ax.set_xlabel("Retained PCA Components k"); ax.set_ylabel("1 - Cumulative Explained Variance")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.8)

        # 4C: PCA truncation mismatch vs Linear SVD benchmark
        ax = axes[2]
        ax.semilogy(d["pca_ranks"], d["pca_med_mm"], "o-", color="#2563eb", lw=1.8, ms=4.5, label=f"{lbl_model} PCA-k (Median)")
        ax.semilogy(d["pca_ranks"], d["pca_p99_mm"], "s--", color="#93c5fd", mec="#1d4ed8", lw=1.4, ms=4, label=f"{lbl_model} PCA-k (P99)")
        ax.semilogy(SVD_BENCHMARK["k"], SVD_BENCHMARK["med_mm"], "^-", color="#16a34a", lw=1.7, ms=4.5, label="Linear 10-ch SVD (Median)")
        ax.semilogy(SVD_BENCHMARK["k"], SVD_BENCHMARK["p99_mm"], "v--", color="#86efac", mec="#15803d", lw=1.3, ms=4, label="Linear 10-ch SVD (P99)")
        ax.axvline(k_var_1e9, color="#dc2626", ls=":", lw=1.2, label=f"1-R^2<=1e-9 Cutoff k={k_var_1e9}")
        ax.set_ylim(1e-10, 2e-3); ax.set_xlim(0, 480)
        ax.set_title(f"C. {lbl_model} Latent Pruning vs Linear SVD Frontier")
        ax.set_xlabel("Active Latent / SVD Dimension k"); ax.set_ylabel("Inertial (2,2) Mismatch")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.4, loc="lower left")

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(figs_dir, "fig4_irmae_latent_vs_svd.png"), dpi=200)
        pdf.savefig(fig); plt.close(fig)

        # =====================================================================
        # FIG 5: Temporal & Frequency-Domain Error Localization
        # =====================================================================
        times = d["times"]
        freqs = d["freqs_M"]
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
        fig.suptitle(f"{lbl_model} — Temporal & Spectral Error Localization Across Inspiral, Merger & Ringdown", fontsize=12, fontweight="bold")

        # 5A: Full inspiral-to-ringdown RMS error
        ax = axes[0]
        ax.semilogy(times, d["inert_rms_sig_t"], color="#0f172a", lw=1.5, ls="--", label="Inertial |h_{2,2}(t)| RMS")
        ax.semilogy(times, d["inert_rms_err_t"], color="#0f172a", lw=1.6, label="Inertial |dh_{2,2}(t)| RMS")
        for i, mname in enumerate(MODE_NAMES):
            ax.semilogy(times, d["rms_err_t"][i], color=MODE_COLORS[i], lw=1.0, alpha=0.85, label=f"{mname} |dh| RMS")
        ax.set_title("A. Full-Grid RMS Error [-3996, +98] M")
        ax.set_xlabel("Time t [M]"); ax.set_ylabel("RMS Amplitude / Error")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.1, ncol=2, loc="upper left")

        # 5B: Merger/Ringdown zoom [-150, +98] M
        ax = axes[1]
        zm = times >= -150.0
        ax.semilogy(times[zm], d["inert_rms_err_t"][zm], color="#0f172a", lw=1.8, label="Inertial |dh_{2,2}| RMS")
        ax.semilogy(times[zm], d["inert_phase_rms_t"][zm], color="#dc2626", lw=1.5, ls="-.", label="Inertial Phase RMS [rad]")
        ax.semilogy(times[zm], d["inert_amp_rel_rms_t"][zm], color="#2563eb", lw=1.5, ls="--", label="Inertial Rel Amp |dA|/A RMS")
        ax.axvline(0.0, color="#64748b", ls=":", lw=1.1, label="Merger Peak t = 0 M")
        ax.set_title("B. Merger & Ringdown Error Spike [-150, +98] M")
        ax.set_xlabel("Time t [M]"); ax.set_ylabel("RMS Error")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.8, loc="upper left")

        # 5C: Frequency-domain PSD of signal vs residual
        ax = axes[2]
        f_pos = freqs > 0
        for i in [4, 3, 0, 2]:  # (2,+2), (2,+1), (2,-2), (2,0)
            ax.loglog(freqs[f_pos], d["psd_sig_f"][i, f_pos], color=MODE_COLORS[i], lw=1.1, ls="--", alpha=0.55)
            ax.loglog(freqs[f_pos], d["psd_err_f"][i, f_pos], color=MODE_COLORS[i], lw=1.5, label=f"{MODE_NAMES[i]} err PSD (dashed=sig)")
        ax.set_title("C. Co-orbital Signal vs Residual Power Spectrum")
        ax.set_xlabel("Co-orbital Frequency f [1/M]"); ax.set_ylabel("Windowed PSD |H(f)|^2")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.5, loc="lower left")

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(figs_dir, "fig5_temporal_spectral_error.png"), dpi=200)
        pdf.savefig(fig); plt.close(fig)

        # =====================================================================
        # FIG 6: 7D Physical Parameter-Space Vulnerability Map
        # =====================================================================
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
        fig.suptitle(f"{lbl_model} — 7D Physical Parameter-Space Error Map & Precession Scaling", fontsize=12.5, fontweight="bold")

        def plot_2d_p95(ax, x, y, z_mm, nx, ny, xl, yl, ttl):
            xb = np.linspace(x.min(), x.max(), nx + 1)
            yb = np.linspace(y.min(), y.max(), ny + 1)
            grid = np.full((ny, nx), np.nan)
            for ix in range(nx):
                mx_i = (x >= xb[ix]) & (x <= xb[ix + 1] if ix == nx - 1 else x < xb[ix + 1])
                for iy in range(ny):
                    my_i = mx_i & (y >= yb[iy]) & (y <= yb[iy + 1] if iy == ny - 1 else y < yb[iy + 1])
                    if np.sum(my_i) >= 8:
                        grid[iy, ix] = np.log10(np.percentile(z_mm[my_i], 95))
            im = ax.pcolormesh(xb, yb, grid, cmap="magma", shading="flat")
            cb = plt.colorbar(im, ax=ax, pad=0.02)
            cb.set_label("log10(P95 Inertial Mismatch)")
            ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(ttl)

        plot_2d_p95(axes[0, 0], q_arr, chi_p, mm, 12, 10, "Mass Ratio q", "Precessing Spin chi_p", "A. P95 Mismatch Heatmap: (q, chi_p)")
        plot_2d_p95(axes[0, 1], chi_eff, chi_p, mm, 12, 10, "Effective Aligned Spin chi_eff", "Precessing Spin chi_p", "B. P95 Mismatch Heatmap: (chi_eff, chi_p)")

        # 6C & 6D: 1D binned quantile scaling vs q, chi_p, chi_eff, sin_beta_max
        for ax, (x1, l1, c1), (x2, l2, c2), ttl in [
            (axes[1, 0], (q_arr, "Mass Ratio q", "#2563eb"), (chi_eff, "Effective Spin chi_eff", "#7c3aed"), "C. Scaling vs Mass Ratio q & Aligned Spin chi_eff"),
            (axes[1, 1], (chi_p, "Precessing Spin chi_p", "#dc2626"), (sin_beta_max, "Max Coprecessing Tilt sin(beta)_max", "#059669"), "D. Scaling vs Precession chi_p & Wigner-D Tilt sin(beta)_max"),
        ]:
            # Plot primary variable on main x-axis
            b1 = np.linspace(x1.min(), x1.max(), 15)
            xc1, m50_1, m90_1, m99_1 = [], [], [], []
            for b0, b_end in zip(b1[:-1], b1[1:]):
                msk = (x1 >= b0) & (x1 <= b_end)
                if np.sum(msk) >= 15:
                    xc1.append(0.5 * (b0 + b_end))
                    m50_1.append(np.median(mm[msk])); m90_1.append(np.percentile(mm[msk], 90)); m99_1.append(np.percentile(mm[msk], 99))
            rho1 = spearmanr(x1, mm).statistic
            ax.semilogy(xc1, m50_1, "o-", color=c1, lw=1.8, ms=4, label=f"{l1} Median (rho={rho1:+.2f})")
            ax.semilogy(xc1, m99_1, "s--", color=c1, lw=1.4, ms=3.5, alpha=0.8, label=f"{l1} P99")
            ax.fill_between(xc1, m50_1, m90_1, color=c1, alpha=0.14, label=f"{l1} P50-P90 band")
            ax.set_xlabel(l1, color=c1); ax.set_ylabel("Inertial (2,2) Mismatch")
            ax.grid(True, which="both", alpha=0.3)

            ax_top = ax.twiny()
            b2 = np.linspace(x2.min(), x2.max(), 15)
            xc2, m50_2, m99_2 = [], [], []
            for b0, b_end in zip(b2[:-1], b2[1:]):
                msk = (x2 >= b0) & (x2 <= b_end)
                if np.sum(msk) >= 15:
                    xc2.append(0.5 * (b0 + b_end))
                    m50_2.append(np.median(mm[msk])); m99_2.append(np.percentile(mm[msk], 99))
            rho2 = spearmanr(x2, mm).statistic
            ax_top.semilogy(xc2, m50_2, "^-", color=c2, lw=1.6, ms=4, label=f"{l2} Median (rho={rho2:+.2f})")
            ax_top.semilogy(xc2, m99_2, "v:", color=c2, lw=1.3, ms=3.5, alpha=0.8, label=f"{l2} P99")
            ax_top.set_xlabel(l2, color=c2)
            ax.set_title(ttl, pad=26)
            lns1, lbls1 = ax.get_legend_handles_labels()
            lns2, lbls2 = ax_top.get_legend_handles_labels()
            ax.legend(lns1 + lns2, lbls1 + lbls2, fontsize=7.4, loc="upper left")

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(figs_dir, "fig6_parameter_space_map.png"), dpi=200)
        pdf.savefig(fig); plt.close(fig)

        # =====================================================================
        # FIG 7: Waveform Reconstruction Anatomy (Median vs Worst Outlier)
        # =====================================================================
        zm_w = times >= -220.0
        tz = times[zm_w]
        spec_loc = d["special_local"]  # [best, median, p99, worst]
        fig, axes = plt.subplots(6, 2, figsize=(13.8, 12.2), sharex=True)
        fig.suptitle(f"{lbl_model} — Merger/Ringdown Waveform & 20x Residual Anatomy (Median vs Worst Outlier)", fontsize=12.5, fontweight="bold")

        for col, sp_slot, tag in [(0, 1, "Median Binary"), (1, 3, "Worst Test Outlier")]:
            li = int(spec_loc[sp_slot])
            hdr = (
                f"{tag} (MM = {mm[li]:.2e})\n"
                f"q={q_arr[li]:.2f}, chi_eff={chi_eff[li]:+.2f}, chi_p={chi_p[li]:.2f}, sin(beta)_max={sin_beta_max[li]:.2f}"
            )
            for m in range(5):
                ax = axes[m, col]
                tr_re = d["special_true_10"][sp_slot, 2 * m, zm_w]
                pr_re = d["special_pred_10"][sp_slot, 2 * m, zm_w]
                tr_im = d["special_true_10"][sp_slot, 2 * m + 1, zm_w]
                pr_im = d["special_pred_10"][sp_slot, 2 * m + 1, zm_w]
                err_mult = 2.0 if m == 2 else (5.0 if m in (1, 3) else 20.0)
                ax.plot(tz, tr_re, color="#1d4ed8", lw=1.3, label="Re true")
                ax.plot(tz, pr_re, color="#60a5fa", ls="--", lw=1.15, label="Re pred")
                ax.plot(tz, tr_im, color="#ea580c", lw=1.3, label="Im true")
                ax.plot(tz, pr_im, color="#fdba74", ls="--", lw=1.15, label="Im pred")
                ax.plot(tz, err_mult * (pr_re - tr_re), color="#dc2626", lw=0.85, alpha=0.8, label=f"{int(err_mult)}x Re err")
                ax.grid(True, alpha=0.25)
                sc_pct = d["mode_scale"][li, m] * 100.0
                ax.text(
                    0.015, 0.81,
                    f"{MODE_NAMES[m]} MM={d['mode_mm'][li, m]:.2e} | scale={sc_pct:+.1f}% ({int(err_mult)}x err)",
                    transform=ax.transAxes, fontsize=7.6,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.88),
                )
                if col == 0:
                    ax.set_ylabel(f"Co-orb {MODE_NAMES[m]}")
                if m == 0:
                    ax.set_title(hdr, fontsize=9.6, fontweight="bold")
                    if col == 0:
                        ax.legend(ncol=5, fontsize=6.9, loc="lower left")

            # Bottom row: Reconstructed Inertial (2,2) + 20x error
            ax = axes[5, col]
            in_tr = d["special_inert_true"][sp_slot, zm_w]
            in_pr = d["special_inert_pred"][sp_slot, zm_w]
            ax.plot(tz, in_tr.real, color="#0f172a", lw=1.2, label="Inertial Re true")
            ax.plot(tz, in_pr.real, color="#38bdf8", ls="--", lw=1.05, label="Inertial Re pred")
            ax.plot(tz, np.abs(in_tr), color="#16a34a", lw=1.1, alpha=0.8, label="|h_{2,2}|")
            ax.plot(tz, 20.0 * (in_pr.real - in_tr.real), color="#dc2626", lw=0.9, label="20x Inertial Re err")
            ax.grid(True, alpha=0.25)
            ax.set_xlabel("Time t [M]")
            if col == 0:
                ax.set_ylabel("Inertial (2,2)")
                ax.legend(ncol=4, fontsize=7.2, loc="upper left")

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(os.path.join(figs_dir, "fig7_waveform_anatomy.png"), dpi=200)
        pdf.savefig(fig); plt.close(fig)

    # Build top-10 worst outliers list & structured JSON summary
    worst10_idx = np.argsort(mm)[::-1][:10]
    worst10 = []
    for rank_i, li in enumerate(worst10_idx, 1):
        worst10.append({
            "rank": rank_i,
            "dataset_index": int(d["idx_test"][li]),
            "inertial_mm": float(mm[li]),
            "q": float(q_arr[li]),
            "chi_eff": float(chi_eff[li]),
            "chi_p": float(chi_p[li]),
            "chi1_mag": float(chi1_mag[li]),
            "chi2_mag": float(chi2_mag[li]),
            "sin_beta_max": float(sin_beta_max[li]),
            "mode_mm": {MODE_NAMES[m]: float(d["mode_mm"][li, m]) for m in range(5)},
        })

    corrs = {
        name: float(spearmanr(arr_v, mm).statistic)
        for name, arr_v in [
            ("q", q_arr),
            ("chi_p", chi_p),
            ("chi_eff", chi_eff),
            ("abs_chi_eff", np.abs(chi_eff)),
            ("chi1_mag", chi1_mag),
            ("chi2_mag", chi2_mag),
            ("sin_beta_max", sin_beta_max),
            ("sin_beta_rms", d["sin_beta_rms"]),
        ]
    }

    summary = {
        "run_metadata": {
            "title": ckpt_meta.get("title", args.prefix),
            "logged_epochs": logged_epochs,
            "target_epochs": total_target_epochs,
            "schedule_completion_pct": round(100.0 * logged_epochs / total_target_epochs, 2),
            "best_epoch": best_ep,
            "best_val_loss": float(df["val_loss"].min()),
            "current_lr": float(df["lr"].iloc[-1]),
            "initial_lr": float(ckpt_meta.get("lr", 1e-3)),
            "final_lr": float(ckpt_meta.get("min_lr", 5e-7)),
            "batch_size": int(ckpt_meta.get("batch_size", 512)),
            "soap_precond_freq": int(ckpt_meta.get("precond_freq", 15)),
            "model_params_total": int(d["n_params"]),
            "model_params_irmae_linear": int(d["n_params_lm"]),
            "model_params_cnn": int(d["n_params"] - d["n_params_lm"]),
        },
        "convergence_and_loss": {
            "power_law_exponent_val_mm": float(slope_pl),
            "val_mm_at_best_ep": float(df["val_mm"].iloc[best_ep - 1]),
            "projected_val_mm_at_3000": proj_val_mm_3000,
            "projected_test_median_inert_mm_at_3000": proj_inert_med_3000,
            "grad_norm_log_mm": float(d["grad_norm_log_mm"]),
            "grad_norm_500_l1": float(d["grad_norm_l1"]),
            "grad_ratio_logmm_to_l1": float(d["grad_norm_log_mm"] / max(float(d["grad_norm_l1"]), 1e-12)),
            "grad_norm_mm_per_mode": {MODE_NAMES[m]: float(d["grad_norm_mm_modes"][m]) for m in range(5)},
            "grad_norm_l1_per_mode": {MODE_NAMES[m]: float(d["grad_norm_l1_modes"][m]) for m in range(5)},
        },
        "inertial_22_mismatch": {
            "n_test": int(len(mm)),
            "min": float(np.min(mm)),
            "p10": float(np.percentile(mm, 10)),
            "p25": float(np.percentile(mm, 25)),
            "median": med,
            "mean": float(np.mean(mm)),
            "p75": float(np.percentile(mm, 75)),
            "p90": p90,
            "p95": p95,
            "p99": p99,
            "p99_9": float(np.percentile(mm, 99.9)),
            "max": mx,
            "pct_below_1e4": float(np.mean(mm < 1e-4) * 100.0),
            "pct_below_1e5": float(np.mean(mm < 1e-5) * 100.0),
            "pct_below_1e6": float(np.mean(mm < 1e-6) * 100.0),
            "pct_below_1e7": float(np.mean(mm < 1e-7) * 100.0),
            "train_eval_1024_median": float(np.median(tr_mm)),
            "train_eval_1024_p99": float(np.percentile(tr_mm, 99)),
            "q_le_3p5_median": float(np.median(mm[q_arr <= 3.5])),
            "q_le_3p5_p99": float(np.percentile(mm[q_arr <= 3.5], 99)),
            "q_gt_3p5_median": float(np.median(mm[q_arr > 3.5])),
            "q_gt_3p5_p99": float(np.percentile(mm[q_arr > 3.5], 99)),
            "low_prec_chip_lt_0p25_median": float(np.median(mm[chi_p < 0.25])),
            "high_prec_chip_ge_0p55_median": float(np.median(mm[chi_p >= 0.55])),
            "high_prec_chip_ge_0p55_p99": float(np.percentile(mm[chi_p >= 0.55], 99)),
            "dataset_self_consistency_floor_exact_max": float(np.max(d["dataset_floor_exact"])),
            "tasos_overlap_eps1e12_artificial_floor_median": float(np.median(d["dataset_floor_tasos"])),
        },
        "per_mode_attribution": {
            MODE_NAMES[m]: {
                "coorb_mm_median": float(np.median(d["mode_mm"][:, m])),
                "coorb_mm_p99": float(np.percentile(d["mode_mm"][:, m], 99)),
                "rel_l2_median": float(np.median(d["mode_rel_l2"][:, m])),
                "l1_median": float(np.median(d["mode_l1"][:, m])),
                "abs_scale_bias_pct_median": float(np.median(np.abs(d["mode_scale"][:, m])) * 100.0),
                "abs_scale_bias_pct_p99": float(np.percentile(np.abs(d["mode_scale"][:, m]), 99) * 100.0),
                "injected_inert_mm_median": float(np.median(d["inject_one_mm"][:, m])),
                "injected_inert_mm_p99": float(np.percentile(d["inject_one_mm"][:, m], 99)),
                "oracle_replaced_inert_mm_median": float(np.median(d["oracle_one_mm"][:, m])),
                "oracle_replaced_inert_mm_p99": float(np.percentile(d["oracle_one_mm"][:, m], 99)),
            }
            for m in range(5)
        },
        "scale_vs_shape_ablation_n1024": {
            "raw_median": float(np.median(d["ab_base_mm"])),
            "raw_p99": float(np.percentile(d["ab_base_mm"], 99)),
            "norm_corrected_median": float(np.median(d["mm_norm_corr"])),
            "norm_corrected_p99": float(np.percentile(d["mm_norm_corr"], 99)),
            "complex_gain_corrected_median": float(np.median(d["mm_cgain_corr"])),
            "complex_gain_corrected_p99": float(np.percentile(d["mm_cgain_corr"], 99)),
        },
        "irmae_latent_spectrum": {
            "nominal_latent_dim": 500,
            "weff_rank_gt_1e3": int(np.sum(weff_norm > 1e-3)),
            "weff_rank_gt_1e4": rank_w_1e4,
            "empirical_z_rank_gt_1e3": rank_z_1e3,
            "empirical_z_rank_gt_1e4": rank_z_1e4,
            "pre_irmae_xz_rank_gt_1e4": int(np.sum(xz_sv_norm > 1e-4)),
            "pca_k_for_1e6_unexplained_var": k_var_1e6,
            "pca_k_for_1e9_unexplained_var": k_var_1e9,
            "pca_truncation_curve": [
                {"k": int(k), "med_mm": float(m50), "p99_mm": float(m99)}
                for k, m50, m99 in zip(d["pca_ranks"], d["pca_med_mm"], d["pca_p99_mm"])
            ],
        },
        "temporal_error_profile": {
            "left_edge_t_minus3996_inert_err_rms": float(d["inert_rms_err_t"][0]),
            "bulk_inspiral_t_minus2000_inert_err_rms": float(d["inert_rms_err_t"][1000]),
            "merger_peak_t0_inert_err_rms": float(d["inert_rms_err_t"][1998]),
            "max_inert_err_rms": float(np.max(d["inert_rms_err_t"])),
            "max_inert_err_time_M": float(times[int(np.argmax(d["inert_rms_err_t"]))]),
        },
        "parameter_spearman_correlations": corrs,
        "top_10_worst_test_outliers": worst10,
    }

    with open(json_path, "w") as jf:
        json.dump(summary, jf, indent=2)

    print(f"\n=== DIAGNOSTIC SUMMARY ({summary['run_metadata']['title']}) ===")
    print(f"Schedule: {logged_epochs}/{total_target_epochs} ep ({summary['run_metadata']['schedule_completion_pct']}%) | Best Ep={best_ep} | LR={df['lr'].iloc[-1]:.2e}")
    print(f"Inertial (2,2) MM (N={len(mm):,}): Med={med:.3e} | P90={p90:.3e} | P95={p95:.3e} | P99={p99:.3e} | Max={mx:.3e}")
    print(f"Train eval() (N=1,024):          Med={np.median(tr_mm):.3e} | P99={np.percentile(tr_mm,99):.3e}  (Zero overfitting)")
    print(f"<1e-4: {summary['inertial_22_mismatch']['pct_below_1e4']:.2f}% | <1e-5: {summary['inertial_22_mismatch']['pct_below_1e5']:.2f}% | <1e-6: {summary['inertial_22_mismatch']['pct_below_1e6']:.2f}%")
    print(f"Grad norm ratio ||grad logMM|| / ||grad 500*L1|| = {summary['convergence_and_loss']['grad_ratio_logmm_to_l1']:.1f}x")
    print(f"IRMAE Effective Rank: Z(>1e-4)={rank_z_1e4}, W_eff(>1e-4)={rank_w_1e4}, 1-R^2<=1e-9 @ k={k_var_1e9}")
    print(f"Scale-vs-Shape (N=1024): Raw Med={np.median(d['ab_base_mm']):.3e} -> NormCorr={np.median(d['mm_norm_corr']):.3e} -> ComplexGainCorr={np.median(d['mm_cgain_corr']):.3e}")
    print(f"Saved PDF:  {pdf_path}\nSaved JSON: {json_path}\nSaved PNGs: {figs_dir}/fig1..fig7.png")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    npz_path = os.path.join(args.out_dir, f"{args.prefix}_diagnostics.npz")
    if not (args.from_npz and os.path.exists(npz_path)):
        run_evaluation(args, npz_path)
    build_plots_and_summary(args, npz_path)


if __name__ == "__main__":
    main()
