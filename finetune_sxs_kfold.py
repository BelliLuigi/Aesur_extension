#!/usr/bin/env python3
"""
K-Fold Cross-Validation SXS Fine-Tuning for Stage 2 Full Models (WIRMAE & IRMAE).

Fine-tunes pretrained Stage 2 ResFull Amplitude and Phase models (both ResMapper
and Decoder unfrozen) on an SXS HDF5 dataset using K-fold cross-validation:
  - Default dataset: datasets/sxs_waveforms.h5 (auto-supports both grouped SXS:BBH:*
    schema with NRSur7dq4 domain filtering and flat Waveforms/Parameters schema).
  - Separate Amplitude (RelativeAmplitudeRMSLoss) and Phase (LogWeightedPhaseMSELoss)
    fine-tuning using the exact same K-fold splits, evaluated jointly out-of-fold (OOF)
    for leak-free waveform mismatch (1 - Overlap) across all N SXS waveforms.
  - Optimizer: SOAP + linear warmup -> cosine annealing (default: 1e-4 -> 1e-7,
    3000 epochs, both mapper & decoder unfrozen at the same LR).
  - Preserves each checkpoint's original NRSur normalization (p_mu, p_sd, mu_ph, sd_ph).

Usage examples:
  python finetune_sxs_kfold.py --model irmae
  python finetune_sxs_kfold.py --model wirmae
  python finetune_sxs_kfold.py --model both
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

from models_mlp import NarrowDecoder, ResFull, WideDecoder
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
        description="K-Fold SXS fine-tuning for WIRMAE and IRMAE Stage 2 full models (SOAP + CosineAnnealing, f64)."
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
    p.add_argument("--q_min", type=float, default=None, help="Optional minimum mass ratio q filter (applies to both flat and grouped datasets)")
    p.add_argument("--q_max", type=float, default=None, help="Optional maximum mass ratio q filter (applies to both flat and grouped datasets)")
    p.add_argument("--title", type=str, default=None, help="Run prefix for saved checkpoints/plots (default: auto)")
    p.add_argument("--out_dir", type=str, default="runs", help="Directory for plots, NPZ, and CSV (default: runs)")
    p.add_argument("--weights_dir", type=str, default="model_weights", help="Directory for fold checkpoints (default: model_weights)")

    # Checkpoint overrides (used when --model is wirmae or irmae; ignored for 'both' unless model-specific flags used)
    p.add_argument("--amp_ckpt", type=str, default=None, help="Override pretrained amplitude ResFull checkpoint (.pt)")
    p.add_argument("--phase_ckpt", type=str, default=None, help="Override pretrained phase ResFull checkpoint (.pt)")
    p.add_argument("--wirmae_amp_ckpt", type=str, default=DEFAULT_CHECKPOINTS["wirmae"]["amp"])
    p.add_argument("--wirmae_phase_ckpt", type=str, default=DEFAULT_CHECKPOINTS["wirmae"]["phase"])
    p.add_argument("--irmae_amp_ckpt", type=str, default=DEFAULT_CHECKPOINTS["irmae"]["amp"])
    p.add_argument("--irmae_phase_ckpt", type=str, default=DEFAULT_CHECKPOINTS["irmae"]["phase"])

    # K-Fold & Data
    p.add_argument("--folds", type=int, default=5, help="Number of CV folds (default: 5)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for K-fold split & shuffling (default: 42)")
    p.add_argument("--batch_size", type=int, default=64, help="Mini-batch size (default: 64)")
    p.add_argument("--eval_batch_size", type=int, default=512, help="Evaluation batch size (default: 512)")

    # Optimization (SOAP + Cosine Annealing)
    p.add_argument("--epochs", type=int, default=3000, help="Fine-tuning epochs per fold (default: 3000)")
    p.add_argument("--warmup_epochs", type=int, default=30, help="Linear LR warmup epochs (default: 30)")
    p.add_argument("--lr", type=float, default=1e-4, help="Peak LR for both mapper & decoder (default: 1e-4)")
    p.add_argument(
        "--decoder_lr",
        type=float,
        default=None,
        help="Optional separate peak LR for decoder (default: same as --lr)",
    )
    p.add_argument("--min_lr", type=float, default=1e-7, help="Cosine annealing minimum LR (default: 1e-7)")
    p.add_argument("--weight_decay", type=float, default=1e-5, help="SOAP weight decay (default: 1e-5)")
    p.add_argument("--grad_clip", type=float, default=1.0, help="Global gradient norm clip; <=0 disables (default: 1.0)")
    p.add_argument("--overlap_eps", type=float, default=1e-30, help="eps for TasosOverlapTorch (default: 1e-30)")
    p.add_argument("--no_compile", action="store_true", help="Disable torch.compile")
    p.add_argument("--no_save_folds", action="store_true", help="Skip saving per-fold .pt checkpoints")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Phase Loss (identical to train_mapper_phase.py)
# ---------------------------------------------------------------------------
class LogWeightedPhaseMSELoss(nn.Module):
    def __init__(self, mu_ph: torch.Tensor, sd_ph: torch.Tensor, log_eps: float = 1e-11):
        super().__init__()
        self.register_buffer("mu_ph", mu_ph.detach().to(torch.float64).view(1, -1))
        self.register_buffer("sd_ph", sd_ph.detach().to(torch.float64).view(1, -1))
        self.log_eps = float(log_eps)

    def denorm_phase(self, ph_norm: torch.Tensor) -> torch.Tensor:
        ph = ph_norm.to(torch.float64) * self.sd_ph + self.mu_ph
        return torch.cat([torch.zeros_like(ph[:, :1]), ph[:, 1:]], dim=-1)

    def forward(self, pred_norm: torch.Tensor, true_ph: torch.Tensor, w_energy: torch.Tensor) -> torch.Tensor:
        pred_ph = self.denorm_phase(pred_norm)
        diff = pred_ph - true_ph.to(torch.float64)
        mm_approx = 0.5 * (w_energy.to(torch.float64) * diff.pow(2)).sum(dim=-1)
        return torch.log(mm_approx + self.log_eps).mean()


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
# Checkpoint Loader & Model Builder
# ---------------------------------------------------------------------------
def load_resfull_checkpoint(ckpt_path: str, expected_ae_type: str, expected_branch: str) -> dict:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ae_type = str(ckpt["ae_type"])
    branch = str(ckpt.get("branch", expected_branch))
    if ae_type != expected_ae_type:
        raise ValueError(
            f"Checkpoint '{ckpt_path}' has ae_type='{ae_type}', expected '{expected_ae_type}'."
        )
    if branch != expected_branch:
        raise ValueError(
            f"Checkpoint '{ckpt_path}' has branch='{branch}', expected '{expected_branch}'."
        )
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
# LR Schedule: Linear Warmup -> Cosine Annealing
# ---------------------------------------------------------------------------
def lr_at_step(step: int, warmup_steps: int, total_steps: int, peak_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    prog = min(max((step - warmup_steps) / denom, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


# ---------------------------------------------------------------------------
# Per-Fold Fine-Tuning (In-Memory GPU/CPU Tensor Batching for Fast 3000-Epoch Runs)
# ---------------------------------------------------------------------------
def finetune_branch_fold(
    branch: str,
    fold_idx: int,
    n_folds: int,
    ckpt: dict,
    loss_fn: nn.Module,
    x_tr: torch.Tensor,
    y_tr: tuple[torch.Tensor, ...],
    x_va: torch.Tensor,
    y_va: tuple[torch.Tensor, ...],
    args,
    device: torch.device,
):
    model, dtype = build_resfull_from_ckpt(ckpt, device=device, trainable_decoder=True)
    exec_model = model if args.no_compile else compile_model(model, f"{ckpt['ae_type']}_{branch}_f{fold_idx}")

    x_tr_d = x_tr.to(device=device, dtype=dtype)
    y_tr_d = tuple(t.to(device=device, dtype=torch.float64) for t in y_tr)
    x_va_d = x_va.to(device=device, dtype=dtype)
    y_va_d = tuple(t.to(device=device, dtype=torch.float64) for t in y_va)

    n_tr = len(x_tr_d)
    bs = min(args.batch_size, n_tr)
    steps_per_ep = math.ceil(n_tr / bs)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(args.warmup_epochs, max(args.epochs - 1, 0)) * steps_per_ep
    log_every = max(1, args.epochs // 10)

    dec_peak_lr = args.lr if args.decoder_lr is None else args.decoder_lr
    optimizer = opt_add.SOAP(
        [
            {"params": list(model.mapper.parameters()), "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": list(model.decoder.parameters()), "lr": dec_peak_lr, "weight_decay": args.weight_decay},
        ],
        lr=args.lr,
        betas=(0.95, 0.95),
        shampoo_beta=0.99,
        weight_decay=args.weight_decay,
        precondition_frequency=PRECONDITION_FREQ,
        merge_dims=False,
        eps=SOAP_EPS,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    # Initial (epoch 0) validation loss from pretrained weights
    exec_model.eval()
    with torch.no_grad():
        init_va_loss = float(loss_fn(exec_model(x_va_d), *y_va_d).item())

    best_val = init_va_loss
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    tr_hist, va_hist, lr_hist = [], [], []
    global_step = 0
    gen = torch.Generator(device=device).manual_seed(args.seed + 1000 * fold_idx + (0 if branch == "amplitude" else 500))

    print(
        f"  [{branch.upper()} Fold {fold_idx}/{n_folds}] n_tr={n_tr}, n_va={len(x_va_d)}, B={bs} | "
        f"epochs={args.epochs} (warmup={args.warmup_epochs}) | "
        f"lr={args.lr:.1e}->{args.min_lr:.1e} (dec={dec_peak_lr:.1e}) | init_val={init_va_loss:.4e}"
    )
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        exec_model.train(True)
        perm = torch.randperm(n_tr, generator=gen, device=device)
        tr_sum = 0.0
        cur_lr = args.lr

        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            cur_lr = lr_at_step(global_step, warmup_steps, total_steps, args.lr, args.min_lr)
            cur_dec_lr = lr_at_step(global_step, warmup_steps, total_steps, dec_peak_lr, args.min_lr)
            optimizer.param_groups[0]["lr"] = cur_lr
            optimizer.param_groups[1]["lr"] = cur_dec_lr
            optimizer.zero_grad(set_to_none=True)

            pred = exec_model(x_tr_d[idx])
            loss = loss_fn(pred, *(t[idx] for t in y_tr_d))
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()

            tr_sum += float(loss.item()) * len(idx)
            global_step += 1

        tr_loss = tr_sum / n_tr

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
    print(
        f"  [{branch.upper()} Fold {fold_idx}/{n_folds}] done in {elapsed:.1f}s | "
        f"val: {init_va_loss:.4e} -> {best_val:.4e} (best ep {best_epoch})"
    )

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = model(x_va_d).detach().to(torch.float64).cpu()

    return {
        "best_state": best_state,
        "init_val_loss": init_va_loss,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "tr_hist": tr_hist,
        "va_hist": va_hist,
        "lr_hist": lr_hist,
        "val_pred": val_pred,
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

        h_joint = torch.polar(pa, -pp)
        h_amp_only = torch.polar(pa, -tp)
        h_ph_only = torch.polar(ta, -pp)

        mm_joint.append(torch.clamp(1.0 - TasosOverlapTorch(ht, h_joint, eps=overlap_eps), min=0.0).cpu().numpy())
        mm_amp.append(torch.clamp(1.0 - TasosOverlapTorch(ht, h_amp_only, eps=overlap_eps), min=0.0).cpu().numpy())
        mm_phase.append(torch.clamp(1.0 - TasosOverlapTorch(ht, h_ph_only, eps=overlap_eps), min=0.0).cpu().numpy())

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
def save_kfold_pdf(
    pdf_path: str,
    display_name: str,
    dataset_name: str,
    n_samples: int,
    n_folds: int,
    base_mm: dict[str, np.ndarray],
    oof_mm: dict[str, np.ndarray],
    fold_ids: np.ndarray,
    amp_histories: list[dict],
    phase_histories: list[dict],
):
    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        # Page 1: Joint Mismatch Before vs After (OOF)
        fig, ax = plt.subplots(figsize=(12.5, 6.8))
        all_mm = np.concatenate([base_mm["joint"], oof_mm["joint"]])
        pos = all_mm[all_mm > 0]
        lo = max(float(np.min(pos)) * 0.7, 1e-12) if len(pos) > 0 else 1e-8
        hi = min(max(float(np.max(all_mm)) * 1.3, lo * 10.0), 2.5)
        bins = np.logspace(np.log10(lo), np.log10(hi), 51)

        for label, arr, color in [
            ("Pretrained (Zero-Shot SXS)", base_mm["joint"], "#7f7f7f"),
            (f"Fine-Tuned ({n_folds}-Fold OOF)", oof_mm["joint"], "#1f77b4"),
        ]:
            clipped = np.clip(arr, lo, hi)
            ax.hist(clipped, bins=bins, histtype="stepfilled", alpha=0.30, color=color, label=label)
            ax.hist(clipped, bins=bins, histtype="step", linewidth=1.8, color=color)
            med = float(np.median(arr))
            ax.axvline(med, color=color, linestyle="--", linewidth=1.6, label=f"{label} Med = {med:.2e}")

        ax.set_xscale("log")
        ax.set_xlabel("Joint Waveform Mismatch  (1 - Overlap)", fontsize=12)
        ax.set_ylabel(f"Count  (N = {n_samples:,} SXS waveforms)", fontsize=12)
        ax.set_title(f"{display_name} SXS {n_folds}-Fold Fine-Tuning: Joint Mismatch ({dataset_name})", fontsize=13, fontweight="bold")
        ax.grid(True, which="major", linestyle="--", alpha=0.45)
        ax.grid(True, which="minor", linestyle=":", alpha=0.25)
        ax.legend(loc="upper left", fontsize=9.5, framealpha=0.92)

        table_text = format_stats_table([
            ("Zero-Shot", compute_stats(base_mm["joint"])),
            ("OOF Finetuned", compute_stats(oof_mm["joint"])),
        ])
        ax.text(
            0.985, 0.97, table_text,
            transform=ax.transAxes, fontsize=8.8, fontfamily="monospace",
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#bbbbbb", alpha=0.93),
        )
        plt.tight_layout()
        pdf.savefig(fig, dpi=220)
        plt.close(fig)

        # Page 2: Amp-Only & Phase-Only Mismatch Breakdown + Per-Fold Median/p95
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
        for ax, key, title in [
            (axes[0], "amp", "Amplitude-Only Mismatch"),
            (axes[1], "phase", "Phase-Only Mismatch"),
        ]:
            comb = np.concatenate([base_mm[key], oof_mm[key]])
            pos_k = comb[comb > 0]
            lo_k = max(float(np.min(pos_k)) * 0.7, 1e-12) if len(pos_k) > 0 else 1e-8
            hi_k = min(max(float(np.max(comb)) * 1.3, lo_k * 10.0), 2.5)
            bins_k = np.logspace(np.log10(lo_k), np.log10(hi_k), 45)
            ax.hist(np.clip(base_mm[key], lo_k, hi_k), bins=bins_k, alpha=0.35, color="#7f7f7f", label=f"Zero-Shot (Med {np.median(base_mm[key]):.2e})")
            ax.hist(np.clip(oof_mm[key], lo_k, hi_k), bins=bins_k, alpha=0.45, color="#2ca02c" if key == "amp" else "#ff7f0e", label=f"OOF FT (Med {np.median(oof_mm[key]):.2e})")
            ax.set_xscale("log")
            ax.set_xlabel("Mismatch (1 - Overlap)")
            ax.set_ylabel("Count")
            ax.set_title(title, fontweight="bold")
            ax.grid(True, which="major", linestyle="--", alpha=0.4)
            ax.legend(fontsize=8.5)

        ax_f = axes[2]
        folds = np.arange(1, n_folds + 1)
        base_meds = [float(np.median(base_mm["joint"][fold_ids == k])) for k in folds]
        oof_meds = [float(np.median(oof_mm["joint"][fold_ids == k])) for k in folds]
        oof_p95s = [float(np.percentile(oof_mm["joint"][fold_ids == k], 95)) for k in folds]
        w = 0.28
        ax_f.bar(folds - w, base_meds, width=w, color="#7f7f7f", alpha=0.75, label="Zero-Shot Med")
        ax_f.bar(folds, oof_meds, width=w, color="#1f77b4", alpha=0.85, label="OOF FT Med")
        ax_f.bar(folds + w, oof_p95s, width=w, color="#d62728", alpha=0.75, label="OOF FT p95")
        ax_f.set_yscale("log")
        ax_f.set_xticks(folds)
        ax_f.set_xlabel("Fold")
        ax_f.set_ylabel("Joint Mismatch")
        ax_f.set_title("Per-Fold Joint Mismatch", fontweight="bold")
        ax_f.grid(True, which="both", axis="y", linestyle="--", alpha=0.35)
        ax_f.legend(fontsize=8.5)

        plt.tight_layout()
        pdf.savefig(fig, dpi=220)
        plt.close(fig)

        # Page 3: Training & Validation Loss Curves across Folds
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
        colors = plt.cm.tab10(np.linspace(0, 0.9, max(n_folds, 2)))

        ax_a = axes[0]
        for k, h in enumerate(amp_histories, start=1):
            ep = np.arange(1, len(h["tr_hist"]) + 1)
            ax_a.plot(ep, h["tr_hist"], color=colors[k - 1], alpha=0.35, linewidth=1.0)
            ax_a.plot(ep, h["va_hist"], color=colors[k - 1], linewidth=1.5, label=f"Fold {k} val (best {h['best_val_loss']:.2e})")
        ax_a.set_yscale("log")
        ax_a.set_xlabel("Epoch")
        ax_a.set_ylabel("RelativeAmplitudeRMSLoss")
        ax_a.set_title(f"{display_name} Amplitude Loss (solid=val, faint=train)", fontweight="bold")
        ax_a.grid(True, which="both", linestyle="--", alpha=0.35)
        ax_a.legend(fontsize=8.0)

        ax_p = axes[1]
        for k, h in enumerate(phase_histories, start=1):
            ep = np.arange(1, len(h["tr_hist"]) + 1)
            ax_p.plot(ep, h["tr_hist"], color=colors[k - 1], alpha=0.35, linewidth=1.0)
            ax_p.plot(ep, h["va_hist"], color=colors[k - 1], linewidth=1.5, label=f"Fold {k} val (best {h['best_val_loss']:.2f})")
        ax_p.set_xlabel("Epoch")
        ax_p.set_ylabel("LogWeightedPhaseMSELoss")
        ax_p.set_title(f"{display_name} Phase Loss (solid=val, faint=train)", fontweight="bold")
        ax_p.grid(True, which="both", linestyle="--", alpha=0.35)
        ax_p.legend(fontsize=8.0)

        plt.tight_layout()
        pdf.savefig(fig, dpi=220)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Run K-Fold Fine-Tuning for One Model Family (wirmae or irmae)
# ---------------------------------------------------------------------------
def run_model_kfold(
    model_key: str,
    amp_ckpt_path: str,
    phase_ckpt_path: str,
    sxs_data: dict,
    folds_indices: list[np.ndarray],
    args,
    device: torch.device,
) -> dict:
    spec = DEFAULT_CHECKPOINTS[model_key]
    display_name = spec["display"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    title = args.title if (args.title and args.model != "both") else (
        f"{args.title}_{model_key}" if args.title else f"sxs_ft_{model_key}_k{args.folds}_{timestamp}"
    )

    print("\n" + "=" * 78)
    print(f"SXS {args.folds}-Fold Fine-Tuning: {display_name} (title={title})")
    print(f"  Amp ckpt:   {amp_ckpt_path}")
    print(f"  Phase ckpt: {phase_ckpt_path}")
    print("=" * 78)

    amp_ckpt = load_resfull_checkpoint(amp_ckpt_path, expected_ae_type=model_key, expected_branch="amplitude")
    phase_ckpt = load_resfull_checkpoint(phase_ckpt_path, expected_ae_type=model_key, expected_branch="phase")

    params_np = sxs_data["params_np"]
    n_samples = sxs_data["n_samples"]
    ampl_t = sxs_data["ampl_t"]
    phase_t = sxs_data["phase_t"]
    w_energy_t = sxs_data["w_energy_t"]
    h_true = sxs_data["h_true"]

    # Reuse exact pretrained NRSur parameter normalization
    p_mu_a = np.asarray(amp_ckpt["p_mu"], dtype=np.float64)
    p_sd_a = np.asarray(amp_ckpt["p_sd"], dtype=np.float64)
    x_amp_t = torch.from_numpy((params_np - p_mu_a) / p_sd_a)

    p_mu_p = np.asarray(phase_ckpt["p_mu"], dtype=np.float64)
    p_sd_p = np.asarray(phase_ckpt["p_sd"], dtype=np.float64)
    x_ph_t = torch.from_numpy((params_np - p_mu_p) / p_sd_p)

    # Losses (matching pretrained Stage 2 checkpoints)
    rms_eps = float(amp_ckpt.get("rms_eps", 1e-12))
    amp_loss_fn = RelativeAmplitudeRMSLoss(rms_eps=rms_eps).to(device)

    mu_ph_t = torch.as_tensor(phase_ckpt["mu_ph"], dtype=torch.float64)
    sd_ph_t = torch.as_tensor(phase_ckpt["sd_ph"], dtype=torch.float64)
    log_eps = float(phase_ckpt.get("log_eps", 1e-11))
    phase_loss_fn = LogWeightedPhaseMSELoss(mu_ph=mu_ph_t, sd_ph=sd_ph_t, log_eps=log_eps).to(device)

    # 1) Zero-shot pretrained baseline on all SXS samples
    base_amp_model, amp_dtype = build_resfull_from_ckpt(amp_ckpt, device=device, trainable_decoder=False)
    base_ph_model, ph_dtype = build_resfull_from_ckpt(phase_ckpt, device=device, trainable_decoder=False)
    base_pred_amp = predict_resfull(base_amp_model, x_amp_t, args.eval_batch_size, device, amp_dtype)
    base_pred_ph_norm = predict_resfull(base_ph_model, x_ph_t, args.eval_batch_size, device, ph_dtype)
    base_pred_ph = base_pred_ph_norm * sd_ph_t.view(1, -1) + mu_ph_t.view(1, -1)
    base_pred_ph = torch.cat([torch.zeros_like(base_pred_ph[:, :1]), base_pred_ph[:, 1:]], dim=-1)
    del base_amp_model, base_ph_model

    base_mm = compute_mismatches(
        base_pred_amp, base_pred_ph, ampl_t, phase_t, h_true, args.eval_batch_size, args.overlap_eps, device
    )
    print(f"\n[{display_name}] Zero-Shot SXS Baseline (N={n_samples:,}):")
    print(format_stats_table([
        ("Joint", compute_stats(base_mm["joint"])),
        ("Amp-Only", compute_stats(base_mm["amp"])),
        ("Phase-Only", compute_stats(base_mm["phase"])),
    ]))

    # 2) K-Fold Fine-Tuning
    oof_pred_amp = torch.empty((n_samples, sxs_data["sample_len"]), dtype=torch.float64)
    oof_pred_ph = torch.empty((n_samples, sxs_data["sample_len"]), dtype=torch.float64)
    fold_ids = np.zeros(n_samples, dtype=np.int64)

    amp_histories, phase_histories = [], []
    history_rows = []
    os.makedirs(args.weights_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    all_idx = np.arange(n_samples)
    for k, val_idx in enumerate(folds_indices, start=1):
        val_mask = np.zeros(n_samples, dtype=bool)
        val_mask[val_idx] = True
        tr_idx = all_idx[~val_mask]
        fold_ids[val_idx] = k

        print(f"\n--- {display_name} | Fold {k}/{args.folds} (train={len(tr_idx)}, val={len(val_idx)}) ---")

        # Amplitude fold
        amp_res = finetune_branch_fold(
            branch="amplitude",
            fold_idx=k,
            n_folds=args.folds,
            ckpt=amp_ckpt,
            loss_fn=amp_loss_fn,
            x_tr=x_amp_t[tr_idx],
            y_tr=(ampl_t[tr_idx],),
            x_va=x_amp_t[val_idx],
            y_va=(ampl_t[val_idx],),
            args=args,
            device=device,
        )
        oof_pred_amp[val_idx] = amp_res["val_pred"]
        amp_histories.append(amp_res)

        # Phase fold
        phase_res = finetune_branch_fold(
            branch="phase",
            fold_idx=k,
            n_folds=args.folds,
            ckpt=phase_ckpt,
            loss_fn=phase_loss_fn,
            x_tr=x_ph_t[tr_idx],
            y_tr=(phase_t[tr_idx], w_energy_t[tr_idx]),
            x_va=x_ph_t[val_idx],
            y_va=(phase_t[val_idx], w_energy_t[val_idx]),
            args=args,
            device=device,
        )
        val_ph = phase_res["val_pred"] * sd_ph_t.view(1, -1) + mu_ph_t.view(1, -1)
        val_ph = torch.cat([torch.zeros_like(val_ph[:, :1]), val_ph[:, 1:]], dim=-1)
        oof_pred_ph[val_idx] = val_ph
        phase_histories.append(phase_res)

        # Fold OOF joint mismatch
        fold_mm = compute_mismatches(
            oof_pred_amp[val_idx], oof_pred_ph[val_idx],
            ampl_t[val_idx], phase_t[val_idx], h_true[val_idx],
            args.eval_batch_size, args.overlap_eps, device,
        )
        print(
            f"  [Fold {k} OOF Joint MM] "
            f"Zero-Shot Med={np.median(base_mm['joint'][val_idx]):.3e} -> "
            f"FT Med={np.median(fold_mm['joint']):.3e} | "
            f"p95={np.percentile(fold_mm['joint'], 95):.3e} | Max={np.max(fold_mm['joint']):.3e}"
        )

        # Save fold checkpoints (compatible with eval_mappers_sxs_mismatch.py)
        if not args.no_save_folds:
            amp_meta = {
                **{key: val for key, val in amp_ckpt.items() if key != "model"},
                "title": title,
                "stage": "sxs_finetune_kfold",
                "pretrained_ckpt": amp_ckpt_path,
                "sxs_dataset": args.dataset,
                "q_min": args.q_min,
                "q_max": args.q_max,
                "fold": k,
                "n_folds": args.folds,
                "seed": args.seed,
                "val_indices": val_idx,
                "ft_epochs": args.epochs,
                "ft_lr": args.lr,
                "ft_decoder_lr": args.lr if args.decoder_lr is None else args.decoder_lr,
                "ft_min_lr": args.min_lr,
                "best_epoch": amp_res["best_epoch"],
                "init_val_loss": amp_res["init_val_loss"],
                "best_val_loss": amp_res["best_val_loss"],
                "model": amp_res["best_state"],
            }
            ph_meta = {
                **{key: val for key, val in phase_ckpt.items() if key != "model"},
                "title": title,
                "stage": "sxs_finetune_kfold",
                "pretrained_ckpt": phase_ckpt_path,
                "sxs_dataset": args.dataset,
                "q_min": args.q_min,
                "q_max": args.q_max,
                "fold": k,
                "n_folds": args.folds,
                "seed": args.seed,
                "val_indices": val_idx,
                "ft_epochs": args.epochs,
                "ft_lr": args.lr,
                "ft_decoder_lr": args.lr if args.decoder_lr is None else args.decoder_lr,
                "ft_min_lr": args.min_lr,
                "best_epoch": phase_res["best_epoch"],
                "init_val_loss": phase_res["init_val_loss"],
                "best_val_loss": phase_res["best_val_loss"],
                "model": phase_res["best_state"],
            }
            torch.save(amp_meta, os.path.join(args.weights_dir, f"{title}_fold{k}_amp_best.pt"))
            torch.save(ph_meta, os.path.join(args.weights_dir, f"{title}_fold{k}_phase_best.pt"))

        for ep_i, (tr, va, lr) in enumerate(zip(amp_res["tr_hist"], amp_res["va_hist"], amp_res["lr_hist"]), start=1):
            history_rows.append({"fold": k, "branch": "amplitude", "epoch": ep_i, "train_loss": tr, "val_loss": va, "lr": lr})
        for ep_i, (tr, va, lr) in enumerate(zip(phase_res["tr_hist"], phase_res["va_hist"], phase_res["lr_hist"]), start=1):
            history_rows.append({"fold": k, "branch": "phase", "epoch": ep_i, "train_loss": tr, "val_loss": va, "lr": lr})

    # 3) Full Out-of-Fold Evaluation across all N SXS waveforms
    oof_mm = compute_mismatches(
        oof_pred_amp, oof_pred_ph, ampl_t, phase_t, h_true, args.eval_batch_size, args.overlap_eps, device
    )

    print(f"\n=== {display_name} SXS {args.folds}-Fold OOF Summary (N = {n_samples:,}) ===")
    print(format_stats_table([
        ("ZS Joint", compute_stats(base_mm["joint"])),
        ("FT Joint", compute_stats(oof_mm["joint"])),
        ("FT Amp-Only", compute_stats(oof_mm["amp"])),
        ("FT Phase-Only", compute_stats(oof_mm["phase"])),
    ]))

    # 4) Save NPZ, CSV, PDF
    npz_path = os.path.join(args.out_dir, f"{title}_oof_mismatches.npz")
    csv_path = os.path.join(args.out_dir, f"{title}_kfold_history.csv")
    pdf_path = os.path.join(args.out_dir, f"{title}_kfold_summary.pdf")

    np.savez_compressed(
        npz_path,
        names=sxs_data["names"],
        fold_ids=fold_ids,
        baseline_joint_mm=base_mm["joint"],
        baseline_amp_mm=base_mm["amp"],
        baseline_phase_mm=base_mm["phase"],
        oof_joint_mm=oof_mm["joint"],
        oof_amp_mm=oof_mm["amp"],
        oof_phase_mm=oof_mm["phase"],
    )
    pd.DataFrame(history_rows).to_csv(csv_path, index=False)
    save_kfold_pdf(
        pdf_path=pdf_path,
        display_name=display_name,
        dataset_name=os.path.basename(args.dataset),
        n_samples=n_samples,
        n_folds=args.folds,
        base_mm=base_mm,
        oof_mm=oof_mm,
        fold_ids=fold_ids,
        amp_histories=amp_histories,
        phase_histories=phase_histories,
    )

    print(f"\nSaved {display_name} artifacts:")
    if not args.no_save_folds:
        print(f"  - {os.path.join(args.weights_dir, f'{title}_fold{{1..{args.folds}}}_{{amp,phase}}_best.pt')}")
    print(f"  - {npz_path}")
    print(f"  - {csv_path}")
    print(f"  - {pdf_path}")

    return {
        "model_key": model_key,
        "display": display_name,
        "color": spec["color"],
        "title": title,
        "base_mm": base_mm,
        "oof_mm": oof_mm,
    }


def save_both_comparison_plot(results: list[dict], n_samples: int, dataset_name: str, n_folds: int, out_path: str):
    all_mm = np.concatenate([r["oof_mm"]["joint"] for r in results] + [r["base_mm"]["joint"] for r in results])
    pos = all_mm[all_mm > 0]
    lo = max(float(np.min(pos)) * 0.7, 1e-12) if len(pos) > 0 else 1e-8
    hi = min(max(float(np.max(all_mm)) * 1.3, lo * 10.0), 2.5)
    bins = np.logspace(np.log10(lo), np.log10(hi), 55)

    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    table_entries = []
    for r in results:
        for tag, arr, ls, alpha in [
            ("ZS", r["base_mm"]["joint"], ":", 0.14),
            ("OOF FT", r["oof_mm"]["joint"], "-", 0.30),
        ]:
            clipped = np.clip(arr, lo, hi)
            lbl = f"{r['display']} {tag} (Med {np.median(arr):.2e})"
            ax.hist(clipped, bins=bins, histtype="stepfilled", alpha=alpha, color=r["color"])
            ax.hist(clipped, bins=bins, histtype="step", linewidth=1.8 if tag == "OOF FT" else 1.2, linestyle=ls, color=r["color"], label=lbl)
            table_entries.append((f"{r['display']} {tag}", compute_stats(arr)))

    ax.set_xscale("log")
    ax.set_xlabel("Joint Waveform Mismatch  (1 - Overlap)", fontsize=12)
    ax.set_ylabel(f"Count  (N = {n_samples:,} SXS waveforms)", fontsize=12)
    ax.set_title(f"SXS {n_folds}-Fold Fine-Tuning Comparison: WIRMAE vs IRMAE ({dataset_name})", fontsize=13, fontweight="bold")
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
    print(f"\nSaved side-by-side comparison plot: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be >= 2 for K-fold cross-validation.")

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
    n_samples = sxs_data["n_samples"]
    if args.folds > n_samples:
        raise ValueError(f"--folds ({args.folds}) cannot exceed number of samples ({n_samples}).")

    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n_samples)
    folds_indices = [np.sort(chunk) for chunk in np.array_split(perm, args.folds)]
    print(f"Prepared {args.folds} folds (sizes: {[len(f) for f in folds_indices]}, seed={args.seed}).")

    models_to_run = ["wirmae", "irmae"] if args.model == "both" else [args.model]
    results = []
    for mkey in models_to_run:
        if args.model != "both":
            amp_p = args.amp_ckpt or (args.wirmae_amp_ckpt if mkey == "wirmae" else args.irmae_amp_ckpt)
            ph_p = args.phase_ckpt or (args.wirmae_phase_ckpt if mkey == "wirmae" else args.irmae_phase_ckpt)
        else:
            amp_p = args.wirmae_amp_ckpt if mkey == "wirmae" else args.irmae_amp_ckpt
            ph_p = args.wirmae_phase_ckpt if mkey == "wirmae" else args.irmae_phase_ckpt

        res = run_model_kfold(
            model_key=mkey,
            amp_ckpt_path=amp_p,
            phase_ckpt_path=ph_p,
            sxs_data=sxs_data,
            folds_indices=folds_indices,
            args=args,
            device=device,
        )
        results.append(res)

    if len(results) == 2:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        comp_path = os.path.join(args.out_dir, f"sxs_ft_wirmae_vs_irmae_k{args.folds}_{ts}.png")
        save_both_comparison_plot(results, n_samples, os.path.basename(args.dataset), args.folds, comp_path)


if __name__ == "__main__":
    main()
