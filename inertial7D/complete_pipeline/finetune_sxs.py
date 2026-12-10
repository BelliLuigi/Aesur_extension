#!/usr/bin/env python3
"""
SXS Fine-Tuning with Stratified 7D Train / Val / Test Split (WIRMAE & IRMAE).

Replaces K-fold CV with a clean train / val / test split (default 70 / 15 / 15)
that preserves full 7D parameter-space coverage across all three splits via
recursive PCA-tree bisection on standardized (q, chi1_xyz, chi2_xyz).

  - Train split: optimizes both ResMapper and Decoder (unfrozen, SOAP + cosine).
  - Val split:   early-stopping checkpoint selection only (best_val_loss).
  - Test split:  strictly untouched holdout for final zero-shot vs fine-tuned evaluation.

Usage examples:
  python inertial7D/complete_pipeline/finetune_sxs.py --model irmae
  python inertial7D/complete_pipeline/finetune_sxs.py --model irmae --dataset datasets/sxs_dataset_prec.h5 --q_min 1.0 --q_max 3.5

Intended Log-Mismatch + SmoothL1 Training Run (both amp & phase branches):
  python inertial7D/complete_pipeline/finetune_sxs.py \\
    --title irmae_sxs_ft_mml1 --model irmae \\
    --irmae_amp_ckpt model_weights/mapper_amp_irmae_mml1_amp_mapper_best.pt \\
    --irmae_phase_ckpt model_weights/mapper_phase_irmae_mml1_phase_mapper_best.pt \\
    --loss l1mm --l1_weight 10.0 --l1_mode weighted --l1_beta 1e-5 --log_eps 1e-11 \\
    --epochs 3000 --batch_size 64 --lr 1e-4 --min_lr 1e-7 --weight_decay 1e-5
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

from models_mlp import NarrowDecoder, ResFull, WideDecoder
from utils_inertial7d import (
    PRECONDITION_FREQ,
    SOAP_EPS,
    L1LogAmplitudeMismatchLoss,
    L1LogPhaseMismatchLoss,
    LogWeightedPhaseMSELoss,
    RelativeAmplitudeRMSLoss,
    TasosOverlapTorch,
    compile_model,
    configure_precision,
    wave_to_phase,
)

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

DEFAULT_CHECKPOINTS = {
    "wirmae": {
        "amp": "model_weights/mapper_amp_wirmae_amp_mapper_best.pt",
        "phase": "model_weights/mapper_phase_wirmae_phase_mapper_best.pt",
        "display": "WIRMAE",
        "color": "#2ca02c",
    },
    "irmae": {
        "amp": "model_weights/mapper_amp_irmae_amp_mapper_best.pt",
        "phase": "model_weights/mapper_phase_irmae_phase_mapper_best.pt",
        "display": "IRMAE",
        "color": "#1f77b4",
    },
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="SXS fine-tuning with 7D-stratified train/val/test split (SOAP + CosineAnnealing, f64)."
    )
    p.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["wirmae", "irmae", "both"],
        help="Model family to fine-tune: 'wirmae', 'irmae', or 'both'",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default="datasets/sxs_waveforms.h5",
        help="Path to SXS HDF5 dataset (default: datasets/sxs_waveforms.h5)",
    )
    p.add_argument(
        "--no_filter",
        action="store_true",
        help="Disable NRSur7dq4 domain filtering when loading grouped SXS:BBH:* HDF5 files",
    )
    p.add_argument("--q_min", type=float, default=None, help="Optional minimum mass ratio q filter")
    p.add_argument("--q_max", type=float, default=None, help="Optional maximum mass ratio q filter")
    p.add_argument("--title", type=str, default=None, help="Run prefix for saved checkpoints/plots (default: auto)")
    p.add_argument("--out_dir", type=str, default="runs", help="Directory for plots, NPZ, and CSV (default: runs)")
    p.add_argument("--weights_dir", type=str, default="model_weights", help="Directory for checkpoints (default: model_weights)")

    # Checkpoint overrides
    p.add_argument("--amp_ckpt", type=str, default=None, help="Override pretrained amplitude ResFull checkpoint (.pt)")
    p.add_argument("--phase_ckpt", type=str, default=None, help="Override pretrained phase ResFull checkpoint (.pt)")
    p.add_argument("--wirmae_amp_ckpt", type=str, default=DEFAULT_CHECKPOINTS["wirmae"]["amp"])
    p.add_argument("--wirmae_phase_ckpt", type=str, default=DEFAULT_CHECKPOINTS["wirmae"]["phase"])
    p.add_argument("--irmae_amp_ckpt", type=str, default=DEFAULT_CHECKPOINTS["irmae"]["amp"])
    p.add_argument("--irmae_phase_ckpt", type=str, default=DEFAULT_CHECKPOINTS["irmae"]["phase"])

    # Stratified Train / Val / Test Split
    p.add_argument("--val_frac", type=float, default=0.15, help="Validation fraction for early stopping (default: 0.15)")
    p.add_argument("--test_frac", type=float, default=0.15, help="Untouched holdout test fraction (default: 0.15)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for stratified split & shuffling (default: 42)")
    p.add_argument("--batch_size", type=int, default=64, help="Mini-batch size (default: 64)")
    p.add_argument("--eval_batch_size", type=int, default=512, help="Evaluation batch size (default: 512)")

    # Optimization (SOAP + Cosine Annealing)
    p.add_argument("--epochs", type=int, default=3000, help="Fine-tuning epochs (default: 3000)")
    p.add_argument("--warmup_epochs", type=int, default=30, help="Linear LR warmup epochs (default: 30)")
    p.add_argument("--lr", type=float, default=1e-4, help="Peak LR for both mapper & decoder (default: 1e-4)")
    p.add_argument("--decoder_lr", type=float, default=None, help="Optional separate peak LR for decoder (default: --lr)")
    p.add_argument("--min_lr", type=float, default=1e-7, help="Cosine annealing minimum LR (default: 1e-7)")
    p.add_argument("--weight_decay", type=float, default=1e-5, help="SOAP weight decay (default: 1e-5)")
    p.add_argument("--grad_clip", type=float, default=1.0, help="Global gradient norm clip; <=0 disables (default: 1.0)")
    p.add_argument("--loss", type=str, default="default", choices=["default", "l1mm"],
                   help="Loss function: 'default' (RelRMS amp + LogMSE phase) or 'l1mm' (log mismatch + SmoothL1 for both)")
    p.add_argument("--l1_weight", type=float, default=10.0, help="Weight on SmoothL1 term when --loss=l1mm (default: 10.0)")
    p.add_argument("--l1_mode", type=str, default="weighted", choices=["weighted", "unweighted"],
                   help="Time weighting for L1 term when --loss=l1mm: 'weighted' (A^2/||A||^2, default) or 'unweighted'")
    p.add_argument("--l1_beta", type=float, default=1e-5, help="SmoothL1 beta when --loss=l1mm; 0.0 = exact L1 (default: 1e-5)")
    p.add_argument("--log_eps", type=float, default=None, help="Override log_eps (default: from phase ckpt or 1e-11)")
    p.add_argument("--overlap_eps", type=float, default=1e-30, help="eps for TasosOverlapTorch (default: 1e-30)")
    p.add_argument("--no_compile", action="store_true", help="Disable torch.compile")
    p.add_argument("--no_save_ckpt", action="store_true", help="Skip saving fine-tuned .pt checkpoints")
    return p.parse_args()


# Loss classes (LogWeightedPhaseMSELoss, L1LogPhaseMismatchLoss, L1LogAmplitudeMismatchLoss) imported from utils_inertial7d


# ---------------------------------------------------------------------------
# SXS Dataset Loader (supports both grouped SXS:BBH:* and flat HDF5 schemas)
# ---------------------------------------------------------------------------
def load_sxs_dataset(
    filepath: str,
    apply_filter: bool = True,
    q_min: float | None = None,
    q_max: float | None = None,
) -> dict:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"SXS dataset not found: {filepath}")

    print(f"Loading SXS dataset: {filepath}")
    with h5py.File(filepath, "r") as f:
        if "Waveforms" in f and "Parameters" in f:
            wf_np = f["Waveforms"][:].astype(np.complex128)
            params_np = f["Parameters"][:].astype(np.float64)
            if "Names" in f:
                raw_names = f["Names"][:]
                names = np.array([n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in raw_names])
            else:
                names = np.array([f"sim_{i:04d}" for i in range(len(params_np))])
            schema = "flat"
        else:
            waves, params, sim_names = [], [], []
            for sim_name in sorted(f.keys()):
                g = f[sim_name]
                if not isinstance(g, h5py.Group):
                    continue
                if "waveform" not in g or "(2,2)" not in g["waveform"]:
                    continue
                wf = g["waveform/(2,2)"][:]
                if len(wf) != 2048 or not np.all(np.isfinite(wf)):
                    continue
                q = float(g["metadata/mass_ratio"][()])
                s1 = g["metadata/dimensionless_spin1"][:]
                s2 = g["metadata/dimensionless_spin2"][:]
                ecc = float(g["metadata/eccentricity"][()])
                if apply_filter:
                    if not (
                        1.0 <= q <= 4.0
                        and np.linalg.norm(s1) <= 0.81
                        and np.linalg.norm(s2) <= 0.81
                        and abs(ecc) < 1e-2
                        and np.sum(np.abs(wf)) < 1000.0
                        and abs(wf[-1]) < 0.5
                    ):
                        continue
                waves.append(wf)
                params.append([q, float(s1[0]), float(s1[1]), float(s1[2]), float(s2[0]), float(s2[1]), float(s2[2])])
                sim_names.append(sim_name)
            if not waves:
                raise RuntimeError(f"No valid waveforms loaded from '{filepath}' (apply_filter={apply_filter}).")
            wf_np = np.stack(waves).astype(np.complex128)
            params_np = np.stack(params).astype(np.float64)
            names = np.array(sim_names)
            schema = f"grouped (7dq4_filter={apply_filter})"

    if q_min is not None or q_max is not None:
        q_vals = params_np[:, 0]
        q_mask = np.ones(len(q_vals), dtype=bool)
        if q_min is not None:
            q_mask &= q_vals >= q_min
        if q_max is not None:
            q_mask &= q_vals <= q_max
        n_before = len(q_vals)
        wf_np = wf_np[q_mask]
        params_np = params_np[q_mask]
        names = names[q_mask]
        if len(params_np) == 0:
            raise RuntimeError(f"No waveforms left in '{filepath}' after q filter [{q_min}, {q_max}].")
        schema += f", q in [{q_min if q_min is not None else '-inf'}, {q_max if q_max is not None else '+inf'}] ({len(params_np)}/{n_before})"

    n_samples, sample_len = wf_np.shape
    ampl_np = np.abs(wf_np).astype(np.float64)
    phase_np = wave_to_phase(wf_np).astype(np.float64)

    a2 = ampl_np ** 2
    w_energy_np = a2 / np.maximum(a2.sum(axis=-1, keepdims=True), 1e-30)

    h_true = torch.from_numpy(wf_np).to(torch.complex128)
    h_true = h_true * torch.exp(-1j * torch.angle(h_true[:, :1]))

    print(f"Loaded {n_samples:,} waveforms (len={sample_len}, params={params_np.shape[1]}, schema={schema}).")
    return {
        "n_samples": n_samples,
        "sample_len": sample_len,
        "params_np": params_np,
        "names": names,
        "ampl_t": torch.from_numpy(ampl_np),
        "phase_t": torch.from_numpy(phase_np),
        "w_energy_t": torch.from_numpy(w_energy_np),
        "h_true": h_true,
    }


# ---------------------------------------------------------------------------
# Stratified 7D Parameter-Space Train / Val / Test Split
# ---------------------------------------------------------------------------
def stratified_train_val_test_split(
    params_np: np.ndarray,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition N samples into (train, val, test) via recursive PCA-tree bisection
    in standardized 7D parameter space so every local parameter neighborhood
    contributes proportionally to all three splits."""
    n = len(params_np)
    if not (0.0 < val_frac < 1.0 and 0.0 < test_frac < 1.0 and val_frac + test_frac < 1.0):
        raise ValueError(f"val_frac ({val_frac}) and test_frac ({test_frac}) must be > 0 and sum to < 1.")

    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    n_train = n - n_val - n_test
    if n_train <= 0:
        raise ValueError(f"Not enough samples (N={n}) for val={n_val}, test={n_test}.")

    mu = params_np.mean(axis=0, keepdims=True)
    sd = np.maximum(params_np.std(axis=0, keepdims=True), 1e-8)
    z = (params_np - mu) / sd
    rng = np.random.RandomState(seed)

    def split_counts(counts: tuple[int, int, int], m_left: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        total = sum(counts)
        raw = [c * (m_left / total) for c in counts]
        left = [int(math.floor(x)) for x in raw]
        rem = m_left - sum(left)
        order = np.argsort([-(raw[i] - left[i]) + rng.uniform(-1e-12, 1e-12) for i in range(3)])
        for i in order[:rem]:
            left[i] += 1
        right = [counts[i] - left[i] for i in range(3)]
        return tuple(left), tuple(right)

    stack = [(np.arange(n, dtype=np.int64), (n_train, n_val, n_test))]
    tr_parts, va_parts, te_parts = [], [], []

    while stack:
        idxs, (ktr, kva, kte) = stack.pop()
        m = len(idxs)
        non_zero = (ktr > 0) + (kva > 0) + (kte > 0)
        if non_zero <= 1 or (kva <= 1 and kte <= 1):
            perm = rng.permutation(idxs)
            tr_parts.append(perm[:ktr])
            va_parts.append(perm[ktr : ktr + kva])
            te_parts.append(perm[ktr + kva :])
            continue

        pts = z[idxs]
        pts_c = pts - pts.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(pts_c, full_matrices=False)
        proj = pts_c @ vt[0]
        order = np.argsort(proj + rng.uniform(-1e-12, 1e-12, size=m))
        idxs_s = idxs[order]

        m_left = m // 2
        c_left, c_right = split_counts((ktr, kva, kte), m_left)
        stack.append((idxs_s[:m_left], c_left))
        stack.append((idxs_s[m_left:], c_right))

    tr_idx = np.sort(np.concatenate(tr_parts))
    va_idx = np.sort(np.concatenate(va_parts))
    te_idx = np.sort(np.concatenate(te_parts))
    return tr_idx, va_idx, te_idx


def print_parameter_coverage(params_np: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray):
    dim_names = ["q", "chi1_x", "chi1_y", "chi1_z", "chi2_x", "chi2_y", "chi2_z"]
    print(f"\n=== 7D Parameter Space Coverage (train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}) ===")
    print(f"{'Param':8s} | {'Train [min, med, max]':24s} | {'Val [min, med, max]':24s} | {'Test [min, med, max]':24s}")
    print("-" * 89)
    for j, name in enumerate(dim_names):
        def fmt(idx):
            v = params_np[idx, j]
            return f"[{v.min():6.3f}, {np.median(v):6.3f}, {v.max():6.3f}]"
        print(f"{name:8s} | {fmt(tr_idx):24s} | {fmt(va_idx):24s} | {fmt(te_idx):24s}")

    def aligned_pct(idx):
        p = params_np[idx]
        m = (np.hypot(p[:, 1], p[:, 2]) < 1e-3) & (np.hypot(p[:, 4], p[:, 5]) < 1e-3)
        return f"{100.0 * m.mean():5.1f}% ({int(m.sum())}/{len(idx)})"

    print(f"{'aligned':8s} | {aligned_pct(tr_idx):24s} | {aligned_pct(va_idx):24s} | {aligned_pct(te_idx):24s}\n")


# ---------------------------------------------------------------------------
# Checkpoint Loader & Model Builder
# ---------------------------------------------------------------------------
def load_resfull_checkpoint(ckpt_path: str, expected_ae_type: str, expected_branch: str) -> dict:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ae_type = str(ckpt["ae_type"])
    branch = str(ckpt.get("branch", expected_branch))
    if ae_type != expected_ae_type:
        raise ValueError(f"Checkpoint '{ckpt_path}' has ae_type='{ae_type}', expected '{expected_ae_type}'.")
    if branch != expected_branch:
        raise ValueError(f"Checkpoint '{ckpt_path}' has branch='{branch}', expected '{expected_branch}'.")
    return ckpt


def build_resfull_from_ckpt(ckpt: dict, device: torch.device, trainable_decoder: bool = True):
    ae_type = str(ckpt["ae_type"])
    sample_len = int(ckpt["sample_len"])
    latent_dim = int(ckpt["latent_dim"])
    labels = int(ckpt.get("labels", 7))
    width = int(ckpt.get("mapper_width", 384))
    layers = int(ckpt.get("mapper_layers", 4))
    dtype = torch.float64 if ckpt.get("f64", True) else torch.float32

    if ae_type == "wirmae":
        decoder = WideDecoder(sample_len, latent_dim)
    else:
        ae_neurons = int(ckpt["ae_neurons"])
        decoder = NarrowDecoder(sample_len, latent_dim, n=ae_neurons)

    model = ResFull(
        decoder=decoder,
        labels=labels,
        latent_dim=latent_dim,
        width=width,
        num_layers=layers,
        trainable_decoder=trainable_decoder,
    ).to(device=device, dtype=dtype)
    model.load_state_dict(ckpt["model"])
    return model, dtype


# ---------------------------------------------------------------------------
# LR Schedule & Single-Branch Fine-Tuning
# ---------------------------------------------------------------------------
def lr_at_step(step: int, warmup_steps: int, total_steps: int, peak_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    prog = min(max((step - warmup_steps) / denom, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def finetune_branch(
    branch: str,
    ckpt: dict,
    loss_fn: nn.Module,
    x_tr: torch.Tensor,
    y_tr: tuple[torch.Tensor, ...],
    x_va: torch.Tensor,
    y_va: tuple[torch.Tensor, ...],
    args,
    device: torch.device,
) -> dict:
    model, dtype = build_resfull_from_ckpt(ckpt, device=device, trainable_decoder=True)
    exec_model = model if args.no_compile else compile_model(model, f"{ckpt['ae_type']}_{branch}_ft")

    x_tr_d = x_tr.to(device=device, dtype=dtype)
    y_tr_d = tuple(t.to(device=device, dtype=torch.float64) for t in y_tr)
    x_va_d = x_va.to(device=device, dtype=dtype)
    y_va_d = tuple(t.to(device=device, dtype=torch.float64) for t in y_va)

    dec_peak_lr = args.lr if args.decoder_lr is None else args.decoder_lr
    mapper_params = list(model.mapper.parameters())
    decoder_params = list(model.decoder.parameters())

    opt = opt_add.SOAP(
        [
            {"params": mapper_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": decoder_params, "lr": dec_peak_lr, "weight_decay": args.weight_decay},
        ],
        lr=args.lr,
        betas=(0.95, 0.95),
        weight_decay=args.weight_decay,
        precondition_frequency=PRECONDITION_FREQ,
        eps=SOAP_EPS,
    )

    n_tr = len(x_tr_d)
    bs = min(args.batch_size, n_tr)
    steps_per_epoch = max(1, math.ceil(n_tr / bs))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    log_every = max(1, args.epochs // 10)

    exec_model.eval()
    with torch.no_grad():
        init_va_loss = float(loss_fn(exec_model(x_va_d), *y_va_d).item())

    best_val = init_va_loss
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    tr_hist, va_hist, lr_hist = [], [], []
    global_step = 0
    gen = torch.Generator(device=device).manual_seed(args.seed + (0 if branch == "amplitude" else 500))

    print(
        f"  [{branch.upper()}] n_tr={n_tr}, n_va={len(x_va_d)}, B={bs} | "
        f"epochs={args.epochs} (warmup={args.warmup_epochs}) | "
        f"lr={args.lr:.1e}->{args.min_lr:.1e} (dec={dec_peak_lr:.1e}) | init_val={init_va_loss:.4e}"
    )
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        exec_model.train()
        perm = torch.randperm(n_tr, device=device, generator=gen)
        tr_loss_sum = 0.0

        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            cur_lr = lr_at_step(global_step, warmup_steps, total_steps, args.lr, args.min_lr)
            cur_dec_lr = lr_at_step(global_step, warmup_steps, total_steps, dec_peak_lr, args.min_lr)
            opt.param_groups[0]["lr"] = cur_lr
            opt.param_groups[1]["lr"] = cur_dec_lr

            opt.zero_grad(set_to_none=True)
            pred = exec_model(x_tr_d[idx])
            yb = tuple(t[idx] for t in y_tr_d)
            loss = loss_fn(pred, *yb)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            tr_loss_sum += float(loss.item()) * len(idx)
            global_step += 1

        tr_loss = tr_loss_sum / n_tr
        exec_model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(exec_model(x_va_d), *y_va_d).item())

        tr_hist.append(tr_loss)
        va_hist.append(va_loss)
        lr_hist.append(cur_lr)

        if va_loss < best_val:
            best_val = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % log_every == 0 or epoch == args.epochs:
            print(
                f"    Ep {epoch:4d}/{args.epochs} | tr={tr_loss:.4e} | va={va_loss:.4e} | "
                f"best={best_val:.4e} (ep {best_epoch}) | lr={cur_lr:.2e}"
            )

    elapsed = time.time() - t0
    print(f"  [{branch.upper()}] done in {elapsed:.1f}s | val: {init_va_loss:.4e} -> {best_val:.4e} (best ep {best_epoch})")

    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "dtype": dtype,
        "best_state": best_state,
        "init_val_loss": init_va_loss,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "tr_hist": tr_hist,
        "va_hist": va_hist,
        "lr_hist": lr_hist,
    }


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_resfull(model: ResFull, x_t: torch.Tensor, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    model.eval()
    preds = []
    for s in range(0, len(x_t), batch_size):
        xb = x_t[s : s + batch_size].to(device=device, dtype=dtype)
        preds.append(model(xb).to(torch.float64).cpu())
    return torch.cat(preds, dim=0)


@torch.no_grad()
def compute_mismatches(
    pred_amp: torch.Tensor,
    pred_ph: torch.Tensor,
    true_amp: torch.Tensor,
    true_ph: torch.Tensor,
    h_true: torch.Tensor,
    batch_size: int,
    overlap_eps: float,
    device: torch.device,
) -> dict[str, np.ndarray]:
    n = len(h_true)
    mm_joint, mm_amp, mm_phase = [], [], []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        pa = torch.clamp(pred_amp[s:e].to(device=device, dtype=torch.float64), min=0.0)
        pp = pred_ph[s:e].to(device=device, dtype=torch.float64)
        ta = true_amp[s:e].to(device=device, dtype=torch.float64)
        tp = true_ph[s:e].to(device=device, dtype=torch.float64)
        ht = h_true[s:e].to(device=device, dtype=torch.complex128)

        mm_joint.append(torch.clamp(1.0 - TasosOverlapTorch(ht, torch.polar(pa, -pp), eps=overlap_eps), min=0.0).cpu().numpy())
        mm_amp.append(torch.clamp(1.0 - TasosOverlapTorch(ht, torch.polar(pa, -tp), eps=overlap_eps), min=0.0).cpu().numpy())
        mm_phase.append(torch.clamp(1.0 - TasosOverlapTorch(ht, torch.polar(ta, -pp), eps=overlap_eps), min=0.0).cpu().numpy())

    return {
        "joint": np.concatenate(mm_joint).astype(np.float64),
        "amp": np.concatenate(mm_amp).astype(np.float64),
        "phase": np.concatenate(mm_phase).astype(np.float64),
    }


def compute_stats(mm: np.ndarray) -> dict:
    return {
        "Min": float(np.min(mm)),
        "Mean": float(np.mean(mm)),
        "Median": float(np.median(mm)),
        "p90": float(np.percentile(mm, 90)),
        "p95": float(np.percentile(mm, 95)),
        "p99": float(np.percentile(mm, 99)),
        "Max": float(np.max(mm)),
        "< 1e-4": 100.0 * float(np.mean(mm < 1e-4)),
        "< 1e-3": 100.0 * float(np.mean(mm < 1e-3)),
        "< 1e-2": 100.0 * float(np.mean(mm < 1e-2)),
    }


def format_stats_table(entries: list[tuple[str, dict]]) -> str:
    col_w = 14
    metric_w = 8
    header = f"{'Metric':<{metric_w}}" + "".join(f" | {name:>{col_w}}" for name, _ in entries)
    sep = "-" * metric_w + "".join("-+-" + "-" * col_w for _ in entries)
    lines = [header, sep]
    for k in ["Min", "Mean", "Median", "p90", "p95", "p99", "Max"]:
        lines.append(f"{k:<{metric_w}}" + "".join(f" | {st[k]:>{col_w}.3e}" for _, st in entries))
    for k in ["< 1e-4", "< 1e-3", "< 1e-2"]:
        lines.append(f"{k:<{metric_w}}" + "".join(f" | {st[k]:>{col_w - 1}.1f}%" for _, st in entries))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Diagnostic PDF Report
# ---------------------------------------------------------------------------
def save_report_pdf(
    pdf_path: str,
    display_name: str,
    dataset_name: str,
    params_np: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    base_mm: dict[str, np.ndarray],
    ft_mm: dict[str, np.ndarray],
    amp_res: dict,
    phase_res: dict,
):
    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        # Page 1: Holdout Test Set Joint Mismatch (Zero-Shot vs Fine-Tuned)
        fig, ax = plt.subplots(figsize=(12.5, 6.8))
        zs_te = base_mm["joint"][te_idx]
        ft_te = ft_mm["joint"][te_idx]
        all_mm = np.concatenate([zs_te, ft_te])
        pos = all_mm[all_mm > 0]
        lo = max(float(np.min(pos)) * 0.7, 1e-12) if len(pos) > 0 else 1e-8
        hi = min(max(float(np.max(all_mm)) * 1.3, lo * 10.0), 2.5)
        bins = np.logspace(np.log10(lo), np.log10(hi), 36)

        for label, arr, color in [
            ("Pretrained (Zero-Shot Test)", zs_te, "#7f7f7f"),
            ("Fine-Tuned (Holdout Test)", ft_te, "#1f77b4"),
        ]:
            clipped = np.clip(arr, lo, hi)
            ax.hist(clipped, bins=bins, histtype="stepfilled", alpha=0.32, color=color, label=label)
            ax.hist(clipped, bins=bins, histtype="step", linewidth=1.8, color=color)
            med = float(np.median(arr))
            ax.axvline(med, color=color, linestyle="--", linewidth=1.6, label=f"{label} Med = {med:.2e}")

        ax.set_xscale("log")
        ax.set_xlabel("Joint Waveform Mismatch  (1 - Overlap)", fontsize=12)
        ax.set_ylabel(f"Count  (N_test = {len(te_idx):,} SXS waveforms)", fontsize=12)
        ax.set_title(f"{display_name} SXS Holdout Test Mismatch ({dataset_name})", fontsize=13, fontweight="bold")
        ax.grid(True, which="major", linestyle="--", alpha=0.45)
        ax.grid(True, which="minor", linestyle=":", alpha=0.25)
        ax.legend(loc="upper left", fontsize=9.5, framealpha=0.92)

        ax.text(
            0.985, 0.97,
            format_stats_table([("Zero-Shot", compute_stats(zs_te)), ("FT Test", compute_stats(ft_te))]),
            transform=ax.transAxes, fontsize=8.8, fontfamily="monospace",
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#bbbbbb", alpha=0.93),
        )
        plt.tight_layout()
        pdf.savefig(fig, dpi=220)
        plt.close(fig)

        # Page 2: Holdout Test Amp-Only & Phase-Only + Train/Val/Test Joint Comparison
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
        for ax, key, title in [
            (axes[0], "amp", "Test Amplitude-Only Mismatch"),
            (axes[1], "phase", "Test Phase-Only Mismatch"),
        ]:
            zs_k = base_mm[key][te_idx]
            ft_k = ft_mm[key][te_idx]
            comb = np.concatenate([zs_k, ft_k])
            pos_k = comb[comb > 0]
            lo_k = max(float(np.min(pos_k)) * 0.7, 1e-12) if len(pos_k) > 0 else 1e-8
            hi_k = min(max(float(np.max(comb)) * 1.3, lo_k * 10.0), 2.5)
            bins_k = np.logspace(np.log10(lo_k), np.log10(hi_k), 32)
            ax.hist(np.clip(zs_k, lo_k, hi_k), bins=bins_k, alpha=0.35, color="#7f7f7f", label=f"Zero-Shot (Med {np.median(zs_k):.2e})")
            ax.hist(np.clip(ft_k, lo_k, hi_k), bins=bins_k, alpha=0.45, color="#2ca02c" if key == "amp" else "#ff7f0e", label=f"FT Test (Med {np.median(ft_k):.2e})")
            ax.set_xscale("log")
            ax.set_xlabel("Mismatch (1 - Overlap)")
            ax.set_ylabel("Count")
            ax.set_title(title, fontweight="bold")
            ax.grid(True, which="major", linestyle="--", alpha=0.4)
            ax.legend(fontsize=8.5)

        ax_s = axes[2]
        split_names = [f"Train\n({len(tr_idx)})", f"Val\n({len(va_idx)})", f"Test\n({len(te_idx)})"]
        split_arrs = [ft_mm["joint"][tr_idx], ft_mm["joint"][va_idx], ft_mm["joint"][te_idx]]
        x = np.arange(3)
        w = 0.35
        ax_s.bar(x - w / 2, [np.median(a) for a in split_arrs], width=w, color="#1f77b4", label="Median")
        ax_s.bar(x + w / 2, [np.percentile(a, 95) for a in split_arrs], width=w, color="#d62728", alpha=0.82, label="p95")
        ax_s.set_yscale("log")
        ax_s.set_xticks(x)
        ax_s.set_xticklabels(split_names)
        ax_s.set_ylabel("Joint Mismatch")
        ax_s.set_title("Generalization Across Splits", fontweight="bold")
        ax_s.grid(True, which="major", axis="y", linestyle="--", alpha=0.4)
        ax_s.legend(fontsize=8.5)
        plt.tight_layout()
        pdf.savefig(fig, dpi=220)
        plt.close(fig)

        # Page 3: Training & Validation Curves
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
        for ax, res, title in [
            (axes[0], amp_res, f"Amplitude Fine-Tuning (Best Ep {amp_res['best_epoch']})"),
            (axes[1], phase_res, f"Phase Fine-Tuning (Best Ep {phase_res['best_epoch']})"),
        ]:
            epochs = np.arange(1, len(res["tr_hist"]) + 1)
            ax.plot(epochs, res["tr_hist"], color="#1f77b4", lw=1.4, label="Train Loss")
            ax.plot(epochs, res["va_hist"], color="#d62728", lw=1.4, label="Val Loss")
            if res["best_epoch"] > 0:
                ax.axvline(res["best_epoch"], color="black", ls=":", lw=1.2, label=f"Best ({res['best_val_loss']:.3e})")
            if res is amp_res and len(res["tr_hist"]) > 0 and min(res["tr_hist"]) > 0 and min(res["va_hist"]) > 0:
                ax.set_yscale("log")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_title(title, fontweight="bold")
            ax.grid(True, which="both", ls="--", alpha=0.35)
            ax.legend(fontsize=8.5)
        fig.suptitle(f"{display_name} SXS Fine-Tuning Loss Curves", fontweight="bold")
        plt.tight_layout()
        pdf.savefig(fig, dpi=220)
        plt.close(fig)

        # Page 4: Parameter Space Coverage Across Train / Val / Test
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
        chi1_mag = np.linalg.norm(params_np[:, 1:4], axis=1)
        chi2_mag = np.linalg.norm(params_np[:, 4:7], axis=1)
        chi_eff = (params_np[:, 0] * params_np[:, 3] + params_np[:, 6]) / (params_np[:, 0] + 1.0)
        feats = [
            (params_np[:, 0], "Mass Ratio q", np.linspace(params_np[:, 0].min(), params_np[:, 0].max(), 16)),
            (chi_eff, "Effective Aligned Spin chi_eff", np.linspace(chi_eff.min(), chi_eff.max(), 16)),
            (np.maximum(chi1_mag, chi2_mag), "Max Spin Magnitude max(|chi1|, |chi2|)", np.linspace(0.0, 0.82, 16)),
        ]
        for ax, (vals, xlabel, b_edges) in zip(axes, feats):
            for lbl, idx, col, ls in [
                (f"Train ({len(tr_idx)})", tr_idx, "#1f77b4", "-"),
                (f"Val ({len(va_idx)})", va_idx, "#ff7f0e", "--"),
                (f"Test ({len(te_idx)})", te_idx, "#2ca02c", "-."),
            ]:
                ax.hist(vals[idx], bins=b_edges, density=True, histtype="step", lw=1.8, ls=ls, color=col, label=lbl)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Normalized Density")
            ax.grid(True, ls="--", alpha=0.35)
            ax.legend(fontsize=8.0)
        fig.suptitle(f"Stratified 7D Split Parameter Coverage ({dataset_name})", fontweight="bold")
        plt.tight_layout()
        pdf.savefig(fig, dpi=220)
        plt.close(fig)


def run_model_split(
    model_key: str,
    amp_ckpt_path: str,
    phase_ckpt_path: str,
    sxs_data: dict,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    args,
    device: torch.device,
) -> dict:
    spec = DEFAULT_CHECKPOINTS[model_key]
    display_name = spec["display"]
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    title = args.title or f"{model_key}_sxs_ft_{ts}"
    if args.model == "both" and args.title:
        title = f"{args.title}_{model_key}"

    print("=" * 88)
    print(f"Running SXS Train/Val/Test Fine-Tuning for {display_name} ({title})")
    print(f"  Pretrained Amp:   {amp_ckpt_path}")
    print(f"  Pretrained Phase: {phase_ckpt_path}")
    print(f"  Split: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)} (seed={args.seed})")
    print("=" * 88)

    amp_ckpt = load_resfull_checkpoint(amp_ckpt_path, model_key, "amplitude")
    phase_ckpt = load_resfull_checkpoint(phase_ckpt_path, model_key, "phase")

    params_np = sxs_data["params_np"]
    ampl_t = sxs_data["ampl_t"]
    phase_t = sxs_data["phase_t"]
    w_energy_t = sxs_data["w_energy_t"]
    h_true = sxs_data["h_true"]
    n_samples = sxs_data["n_samples"]

    # Preserve each checkpoint's exact NRSur7dq4 parameter standardization
    p_mu_a = np.asarray(amp_ckpt["p_mu"], dtype=np.float64).reshape(1, -1)
    p_sd_a = np.asarray(amp_ckpt["p_sd"], dtype=np.float64).reshape(1, -1)
    x_amp_t = torch.from_numpy((params_np - p_mu_a) / p_sd_a)

    p_mu_p = np.asarray(phase_ckpt["p_mu"], dtype=np.float64).reshape(1, -1)
    p_sd_p = np.asarray(phase_ckpt["p_sd"], dtype=np.float64).reshape(1, -1)
    x_ph_t = torch.from_numpy((params_np - p_mu_p) / p_sd_p)

    rms_eps = float(amp_ckpt.get("rms_eps", 1e-12))
    mu_ph_t = torch.as_tensor(phase_ckpt["mu_ph"], dtype=torch.float64)
    sd_ph_t = torch.as_tensor(phase_ckpt["sd_ph"], dtype=torch.float64)
    log_eps = float(args.log_eps if args.log_eps is not None else phase_ckpt.get("log_eps", 1e-11))

    if args.loss == "l1mm":
        amp_loss_fn = L1LogAmplitudeMismatchLoss(
            l1_weight=args.l1_weight,
            l1_mode=args.l1_mode,
            l1_beta=args.l1_beta,
            log_eps=log_eps,
        ).to(device)
        phase_loss_fn = L1LogPhaseMismatchLoss(
            mu_ph=mu_ph_t,
            sd_ph=sd_ph_t,
            l1_weight=args.l1_weight,
            l1_mode=args.l1_mode,
            l1_beta=args.l1_beta,
            log_eps=log_eps,
        ).to(device)
        print(
            f"Fine-tuning losses: L1LogAmplitudeMismatchLoss + L1LogPhaseMismatchLoss "
            f"(l1_weight={args.l1_weight}, l1_mode={args.l1_mode}, l1_beta={args.l1_beta}, log_eps={log_eps})"
        )
    else:
        amp_loss_fn = RelativeAmplitudeRMSLoss(rms_eps=rms_eps).to(device)
        phase_loss_fn = LogWeightedPhaseMSELoss(mu_ph=mu_ph_t, sd_ph=sd_ph_t, log_eps=log_eps).to(device)
        print(f"Fine-tuning losses: RelativeAmplitudeRMSLoss (rms_eps={rms_eps}) + LogWeightedPhaseMSELoss (log_eps={log_eps})")

    # 1) Zero-shot baseline on all SXS samples
    base_amp_model, amp_dtype = build_resfull_from_ckpt(amp_ckpt, device=device, trainable_decoder=False)
    base_ph_model, ph_dtype = build_resfull_from_ckpt(phase_ckpt, device=device, trainable_decoder=False)
    base_pred_amp = predict_resfull(base_amp_model, x_amp_t, args.eval_batch_size, device, amp_dtype)
    base_pred_ph_raw = predict_resfull(base_ph_model, x_ph_t, args.eval_batch_size, device, ph_dtype)
    base_pred_ph = base_pred_ph_raw * sd_ph_t.view(1, -1) + mu_ph_t.view(1, -1)
    base_pred_ph = torch.cat([torch.zeros_like(base_pred_ph[:, :1]), base_pred_ph[:, 1:]], dim=-1)
    del base_amp_model, base_ph_model

    base_mm = compute_mismatches(
        base_pred_amp, base_pred_ph, ampl_t, phase_t, h_true, args.eval_batch_size, args.overlap_eps, device
    )
    print(f"\n[{display_name}] Zero-Shot Holdout Test Baseline (N_test={len(te_idx):,}):")
    print(format_stats_table([
        ("ZS Joint", compute_stats(base_mm["joint"][te_idx])),
        ("ZS Amp", compute_stats(base_mm["amp"][te_idx])),
        ("ZS Phase", compute_stats(base_mm["phase"][te_idx])),
    ]))

    # 2) Fine-Tune Amplitude and Phase on train split (early stopping on val split)
    print(f"\n--- {display_name} | Amplitude Branch ---")
    amp_res = finetune_branch(
        branch="amplitude",
        ckpt=amp_ckpt,
        loss_fn=amp_loss_fn,
        x_tr=x_amp_t[tr_idx],
        y_tr=(ampl_t[tr_idx],),
        x_va=x_amp_t[va_idx],
        y_va=(ampl_t[va_idx],),
        args=args,
        device=device,
    )

    print(f"\n--- {display_name} | Phase Branch ---")
    phase_res = finetune_branch(
        branch="phase",
        ckpt=phase_ckpt,
        loss_fn=phase_loss_fn,
        x_tr=x_ph_t[tr_idx],
        y_tr=(phase_t[tr_idx], w_energy_t[tr_idx]),
        x_va=x_ph_t[va_idx],
        y_va=(phase_t[va_idx], w_energy_t[va_idx]),
        args=args,
        device=device,
    )

    # 3) Evaluate fine-tuned models on all splits (reporting untouched holdout test prominently)
    ft_pred_amp = predict_resfull(amp_res["model"], x_amp_t, args.eval_batch_size, device, amp_res["dtype"])
    ft_pred_ph_raw = predict_resfull(phase_res["model"], x_ph_t, args.eval_batch_size, device, phase_res["dtype"])
    ft_pred_ph = ft_pred_ph_raw * sd_ph_t.view(1, -1) + mu_ph_t.view(1, -1)
    ft_pred_ph = torch.cat([torch.zeros_like(ft_pred_ph[:, :1]), ft_pred_ph[:, 1:]], dim=-1)

    ft_mm = compute_mismatches(
        ft_pred_amp, ft_pred_ph, ampl_t, phase_t, h_true, args.eval_batch_size, args.overlap_eps, device
    )

    print(f"\n=== {display_name} Untouched Holdout Test Summary (N_test = {len(te_idx):,}) ===")
    print(format_stats_table([
        ("ZS Test", compute_stats(base_mm["joint"][te_idx])),
        ("FT Test", compute_stats(ft_mm["joint"][te_idx])),
        ("FT Test Amp", compute_stats(ft_mm["amp"][te_idx])),
        ("FT Test Ph", compute_stats(ft_mm["phase"][te_idx])),
    ]))
    print(f"\n=== {display_name} Split Check (Joint Mismatch) ===")
    print(format_stats_table([
        ("Train", compute_stats(ft_mm["joint"][tr_idx])),
        ("Val", compute_stats(ft_mm["joint"][va_idx])),
        ("Test", compute_stats(ft_mm["joint"][te_idx])),
    ]))

    # 4) Save checkpoints, NPZ, CSV, PDF
    os.makedirs(args.weights_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    split_labels = np.zeros(n_samples, dtype=np.int64)
    split_labels[va_idx] = 1
    split_labels[te_idx] = 2

    if not args.no_save_ckpt:
        common_meta = {
            "title": title,
            "stage": "sxs_finetune_split",
            "sxs_dataset": args.dataset,
            "q_min": args.q_min,
            "q_max": args.q_max,
            "seed": args.seed,
            "val_frac": args.val_frac,
            "test_frac": args.test_frac,
            "train_indices": tr_idx,
            "val_indices": va_idx,
            "test_indices": te_idx,
            "ft_epochs": args.epochs,
            "ft_lr": args.lr,
            "ft_decoder_lr": args.lr if args.decoder_lr is None else args.decoder_lr,
            "ft_min_lr": args.min_lr,
            "ft_loss": args.loss,
            "l1_weight": args.l1_weight,
            "l1_mode": args.l1_mode,
            "l1_beta": args.l1_beta,
            "log_eps": log_eps,
        }
        torch.save(
            {
                **{k: v for k, v in amp_ckpt.items() if k != "model"},
                **common_meta,
                "pretrained_ckpt": amp_ckpt_path,
                "best_epoch": amp_res["best_epoch"],
                "init_val_loss": amp_res["init_val_loss"],
                "best_val_loss": amp_res["best_val_loss"],
                "model": amp_res["best_state"],
            },
            os.path.join(args.weights_dir, f"{title}_amp_best.pt"),
        )
        torch.save(
            {
                **{k: v for k, v in phase_ckpt.items() if k != "model"},
                **common_meta,
                "pretrained_ckpt": phase_ckpt_path,
                "best_epoch": phase_res["best_epoch"],
                "init_val_loss": phase_res["init_val_loss"],
                "best_val_loss": phase_res["best_val_loss"],
                "model": phase_res["best_state"],
            },
            os.path.join(args.weights_dir, f"{title}_phase_best.pt"),
        )

    npz_path = os.path.join(args.out_dir, f"{title}_mismatches.npz")
    csv_path = os.path.join(args.out_dir, f"{title}_history.csv")
    pdf_path = os.path.join(args.out_dir, f"{title}_summary.pdf")

    np.savez_compressed(
        npz_path,
        names=sxs_data["names"],
        params=params_np,
        split_labels=split_labels,
        train_indices=tr_idx,
        val_indices=va_idx,
        test_indices=te_idx,
        baseline_joint_mm=base_mm["joint"],
        baseline_amp_mm=base_mm["amp"],
        baseline_phase_mm=base_mm["phase"],
        ft_joint_mm=ft_mm["joint"],
        ft_amp_mm=ft_mm["amp"],
        ft_phase_mm=ft_mm["phase"],
        test_baseline_joint_mm=base_mm["joint"][te_idx],
        test_ft_joint_mm=ft_mm["joint"][te_idx],
        test_ft_amp_mm=ft_mm["amp"][te_idx],
        test_ft_phase_mm=ft_mm["phase"][te_idx],
    )

    history_rows = []
    for branch_name, res in [("amplitude", amp_res), ("phase", phase_res)]:
        for ep_i, (tr_l, va_l, lr_v) in enumerate(zip(res["tr_hist"], res["va_hist"], res["lr_hist"]), start=1):
            history_rows.append({"branch": branch_name, "epoch": ep_i, "train_loss": tr_l, "val_loss": va_l, "lr": lr_v})
    pd.DataFrame(history_rows).to_csv(csv_path, index=False)

    save_report_pdf(
        pdf_path=pdf_path,
        display_name=display_name,
        dataset_name=os.path.basename(args.dataset),
        params_np=params_np,
        tr_idx=tr_idx,
        va_idx=va_idx,
        te_idx=te_idx,
        base_mm=base_mm,
        ft_mm=ft_mm,
        amp_res=amp_res,
        phase_res=phase_res,
    )

    print(f"\nSaved {display_name} artifacts:")
    if not args.no_save_ckpt:
        print(f"  - {os.path.join(args.weights_dir, f'{title}_{{amp,phase}}_best.pt')}")
    print(f"  - {npz_path}")
    print(f"  - {csv_path}")
    print(f"  - {pdf_path}")

    return {
        "model_key": model_key,
        "display": display_name,
        "color": spec["color"],
        "title": title,
        "base_mm": base_mm,
        "ft_mm": ft_mm,
    }


def save_both_comparison_plot(results: list[dict], te_idx: np.ndarray, dataset_name: str, out_path: str):
    all_mm = np.concatenate(
        [r["ft_mm"]["joint"][te_idx] for r in results] + [r["base_mm"]["joint"][te_idx] for r in results]
    )
    pos = all_mm[all_mm > 0]
    lo = max(float(np.min(pos)) * 0.7, 1e-12) if len(pos) > 0 else 1e-8
    hi = min(max(float(np.max(all_mm)) * 1.3, lo * 10.0), 2.5)
    bins = np.logspace(np.log10(lo), np.log10(hi), 40)

    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    table_entries = []
    for r in results:
        for tag, mm_dict, ls, alpha in [
            ("ZS Test", r["base_mm"], ":", 0.14),
            ("FT Test", r["ft_mm"], "-", 0.30),
        ]:
            arr = mm_dict["joint"][te_idx]
            clipped = np.clip(arr, lo, hi)
            lbl = f"{r['display']} {tag} (Med {np.median(arr):.2e})"
            ax.hist(clipped, bins=bins, histtype="stepfilled", alpha=alpha, color=r["color"])
            ax.hist(clipped, bins=bins, histtype="step", linewidth=1.8 if tag == "FT Test" else 1.2, linestyle=ls, color=r["color"], label=lbl)
            table_entries.append((f"{r['display']} {tag}", compute_stats(arr)))

    ax.set_xscale("log")
    ax.set_xlabel("Joint Waveform Mismatch  (1 - Overlap)", fontsize=12)
    ax.set_ylabel(f"Count  (N_test = {len(te_idx):,} SXS waveforms)", fontsize=12)
    ax.set_title(f"SXS Holdout Test Comparison: WIRMAE vs IRMAE ({dataset_name})", fontsize=13, fontweight="bold")
    ax.grid(True, which="major", linestyle="--", alpha=0.45)
    ax.grid(True, which="minor", linestyle=":", alpha=0.25)
    ax.legend(loc="upper left", fontsize=9.2, framealpha=0.92)
    ax.text(
        0.985, 0.97, format_stats_table(table_entries),
        transform=ax.transAxes, fontsize=8.2, fontfamily="monospace",
        verticalalignment="top", horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#bbbbbb", alpha=0.93),
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved side-by-side holdout comparison plot: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    configure_precision()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    sxs_data = load_sxs_dataset(
        args.dataset,
        apply_filter=not args.no_filter,
        q_min=args.q_min,
        q_max=args.q_max,
    )

    tr_idx, va_idx, te_idx = stratified_train_val_test_split(
        sxs_data["params_np"],
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )
    print_parameter_coverage(sxs_data["params_np"], tr_idx, va_idx, te_idx)

    models_to_run = ["wirmae", "irmae"] if args.model == "both" else [args.model]
    results = []
    for mkey in models_to_run:
        if args.model != "both":
            amp_p = args.amp_ckpt or (args.wirmae_amp_ckpt if mkey == "wirmae" else args.irmae_amp_ckpt)
            ph_p = args.phase_ckpt or (args.wirmae_phase_ckpt if mkey == "wirmae" else args.irmae_phase_ckpt)
        else:
            amp_p = args.wirmae_amp_ckpt if mkey == "wirmae" else args.irmae_amp_ckpt
            ph_p = args.wirmae_phase_ckpt if mkey == "wirmae" else args.irmae_phase_ckpt

        res = run_model_split(
            model_key=mkey,
            amp_ckpt_path=amp_p,
            phase_ckpt_path=ph_p,
            sxs_data=sxs_data,
            tr_idx=tr_idx,
            va_idx=va_idx,
            te_idx=te_idx,
            args=args,
            device=device,
        )
        results.append(res)

    if len(results) == 2:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        comp_path = os.path.join(args.out_dir, f"sxs_ft_wirmae_vs_irmae_test_{ts}.png")
        save_both_comparison_plot(results, te_idx, os.path.basename(args.dataset), comp_path)


if __name__ == "__main__":
    main()
