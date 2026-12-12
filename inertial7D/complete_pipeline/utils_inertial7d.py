"""Consolidated utilities for the inertial7D complete pipeline."""

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PRECONDITION_FREQ = 15
SOAP_EPS = 1e-14


def configure_precision():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_default_dtype(torch.float64)
    print("Precision: float64 (TF32 & reduced-precision reductions disabled).")


def wave_to_phase(w: np.ndarray) -> np.ndarray:
    ph = -np.unwrap(np.angle(w), axis=-1)
    return ph - ph[:, :1]


def TasosOverlapTorch(h1, h2, dt=2 * 4.925794970773135e-06, eps: float = 1e-12):
    """
    dt is 2M_odot in seconds.
    df is the frequency resolution.
    Promotes FFT and inner product to complex128/float64 so 1.0 - match does not
    suffer from float32 precision loss (~1e-7) when computing mismatches down to 1e-12.
    Output belongs to [-1, 1]: 1 is perfect match, 0 is orthogonal, -1 is phase-inverted.
    """
    h1_d = h1.to(torch.complex128)
    h2_d = h2.to(torch.complex128)
    h1_f = torch.fft.fft(h1_d, dim=-1) * dt
    h2_f = torch.fft.fft(h2_d, dim=-1) * dt
    df = 1.0 / (h1.shape[-1] * dt)
    sig_norm = 4.0 * df
    sig1 = torch.sqrt(torch.sum((h1_f.conj() * h1_f).real, dim=-1) * sig_norm + eps)
    sig2 = torch.sqrt(torch.sum((h2_f.conj() * h2_f).real, dim=-1) * sig_norm + eps)
    norm = 1.0 / (sig1 * sig2 + eps)
    inner = torch.sum((h1_f.conj() * h2_f).real, dim=-1)
    overl = 4.0 * df * inner * norm
    return torch.clamp(overl, min=-1.0, max=1.0)


class RelativeAmplitudeRMSLoss(nn.Module):
    """Per-sample relative L2 RMS loss on amplitude: sqrt(sum(dA^2) / sum(A^2) + eps).

    Directly matches the amplitude term of small-error waveform mismatch while keeping
    gradients well-scaled below 1e-4.
    """

    def __init__(self, rms_eps: float = 1e-12):
        super().__init__()
        self.rms_eps = rms_eps

    def forward(self, pred_amp: torch.Tensor, true_amp: torch.Tensor) -> torch.Tensor:
        pred_d = pred_amp.to(torch.float64)
        true_d = true_amp.to(torch.float64)
        num = (pred_d - true_d).pow(2).sum(dim=-1)
        den = true_d.pow(2).sum(dim=-1).clamp(min=1e-30)
        return torch.sqrt(num / den + self.rms_eps).mean()


class L1LogAmplitudeMismatchLoss(nn.Module):
    """Exact amplitude-only log-mismatch + SmoothL1/L1 amplitude error.

    Uses the cancellation-free identity for unit-normalized amplitudes u = A_pred/||A_pred||,
    v = A_true/||A_true||:
        MM_amp_i = 1 - <u_i, v_i> = 0.5 * ||u_i - v_i||_2^2
    combined with a SmoothL1 (or L1) term that anchors the overall amplitude scale:
        L = mean_i log(MM_amp_i + log_eps) + l1_weight * L1_term(A_pred - A_true)
    """

    def __init__(
        self,
        l1_weight: float = 10.0,
        l1_mode: str = "weighted",
        l1_beta: float = 1e-5,
        log_eps: float = 1e-11,
    ):
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.l1_mode = str(l1_mode)
        self.l1_beta = float(l1_beta)
        self.log_eps = float(log_eps)

    def forward(self, pred_amp: torch.Tensor, true_amp: torch.Tensor) -> torch.Tensor:
        pred_d = pred_amp.to(torch.float64)
        true_d = true_amp.to(torch.float64)

        pred_norm = torch.linalg.vector_norm(pred_d, dim=-1, keepdim=True).clamp(min=1e-15)
        true_norm = torch.linalg.vector_norm(true_d, dim=-1, keepdim=True).clamp(min=1e-15)
        u = pred_d / pred_norm
        v = true_d / true_norm

        mm_exact = 0.5 * (u - v).pow(2).sum(dim=-1)
        log_mm = torch.log(mm_exact + self.log_eps).mean()

        if self.l1_beta > 0.0:
            elem_l1 = F.smooth_l1_loss(pred_d, true_d, beta=self.l1_beta, reduction="none")
        else:
            elem_l1 = (pred_d - true_d).abs()

        if self.l1_mode == "weighted":
            w = true_d.pow(2) / true_d.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-30)
            l1_term = (w * elem_l1).sum(dim=-1).mean()
        else:
            l1_term = elem_l1.mean()

        return log_mm + self.l1_weight * l1_term


class LogWeightedPhaseMSELoss(nn.Module):
    """Smooth log-scale amplitude-weighted phase MSE loss."""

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


class L1LogPhaseMismatchLoss(nn.Module):
    """Exact phase-only log-mismatch (using GT amplitude) + SmoothL1/L1 phase error.

    Exact phase-only mismatch:
        MM_phase_i = 2 * sum_t w_{i,t} sin^2((phi_pred - phi_true) / 2)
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
        return torch.cat([torch.zeros_like(ph[:, :1]), ph[:, 1:]], dim=-1)

    def forward(self, pred_norm: torch.Tensor, true_ph: torch.Tensor, w_energy: torch.Tensor) -> torch.Tensor:
        pred_ph = self.denorm_phase(pred_norm)
        dphi = pred_ph - true_ph.to(torch.float64)
        w = w_energy.to(torch.float64)

        mm_exact = 2.0 * (w * torch.sin(0.5 * dphi).pow(2)).sum(dim=-1)
        log_mm = torch.log(mm_exact + self.log_eps).mean()

        if self.l1_beta > 0.0:
            elem_l1 = F.smooth_l1_loss(pred_ph, true_ph.to(torch.float64), beta=self.l1_beta, reduction="none")
        else:
            elem_l1 = dphi.abs()

        if self.l1_mode == "weighted":
            l1_term = (w * elem_l1).sum(dim=-1).mean()
        else:
            l1_term = elem_l1.mean()

        return log_mm + self.l1_weight * l1_term


def extract_latents(
    lat_fn: nn.Module,
    x_t: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Extract float64 latent representations (N, d) from a Stage 1 encoder+LM."""
    lat_fn.eval()
    zs = []
    with torch.no_grad():
        for s in range(0, len(x_t), batch_size):
            xb = x_t[s:s + batch_size].to(device)
            zs.append(lat_fn(xb).cpu().numpy().astype(np.float64))
    return np.concatenate(zs, axis=0)


def prune_decoder_svd(
    decoder: nn.Module,
    z_train: np.ndarray,
    prune_rank: int | None = None,
    prune_sv_tol: float | None = None,
) -> tuple[nn.Module, dict]:
    """Prune & whiten an IRMAE decoder bottleneck via train-only SVD folded into decoder.zD.

    Fits PCA/SVD on centered z_train (N, d):
        z_train - mu_z = U diag(S) V^T,   sigma = S / sqrt(N)
    Keeps top-r modes and replaces decoder.zD: Linear(d, n) -> Linear(r, n) with:
        W_new = W_old @ V_r @ diag(sigma_r),   b_new = b_old + W_old @ mu_z
    so the new r-dim latent target u = (z - mu_z) @ V_r / sigma_r is zero-mean,
    unit-variance, and mathematically identical to passing z_hat through decoder.zD.
    """
    z_train = np.asarray(z_train, dtype=np.float64)
    n_samples, orig_dim = z_train.shape
    mu_z = z_train.mean(axis=0)
    zc = z_train - mu_z[None, :]
    _, s_vals, vt = np.linalg.svd(zc, full_matrices=False)
    sigma = s_vals / np.sqrt(max(n_samples, 1))
    sv_ratio = sigma / max(float(sigma[0]), 1e-30)

    if prune_rank is not None:
        r = int(prune_rank)
        if r < 1 or r > orig_dim:
            raise ValueError(f"--prune_rank={r} out of valid range [1, {orig_dim}]")
    elif prune_sv_tol is not None:
        r = max(1, int(np.sum(sv_ratio > float(prune_sv_tol))))
    else:
        raise ValueError("prune_decoder_svd requires either prune_rank or prune_sv_tol.")

    v_r = vt[:r].T  # (d, r)
    sigma_r = np.maximum(sigma[:r], 1e-12)  # (r,)

    old_layer = decoder.zD
    device = old_layer.weight.device
    dtype = old_layer.weight.dtype
    w_old = old_layer.weight.detach().to(torch.float64).cpu().numpy()  # (n, d)
    b_old = old_layer.bias.detach().to(torch.float64).cpu().numpy()    # (n,)

    w_new = (w_old @ v_r) * sigma_r[None, :]  # (n, r)
    b_new = b_old + (w_old @ mu_z)            # (n,)

    new_layer = nn.Linear(r, old_layer.out_features, bias=True, device=device, dtype=dtype)
    with torch.no_grad():
        new_layer.weight.copy_(torch.from_numpy(w_new).to(device=device, dtype=dtype))
        new_layer.bias.copy_(torch.from_numpy(b_new).to(device=device, dtype=dtype))
    decoder.zD = new_layer

    var_total = float(np.sum(sigma ** 2))
    var_kept = float(np.sum(sigma[:r] ** 2))
    explained_var = var_kept / max(var_total, 1e-30)

    info = {
        "orig_dim": orig_dim,
        "pruned_dim": r,
        "mu_z": mu_z,
        "v_r": v_r,
        "sigma_r": sigma_r,
        "sv_ratio": sv_ratio,
        "explained_var": explained_var,
        "discarded_sv_ratio_max": float(sv_ratio[r]) if r < orig_dim else 0.0,
    }
    return decoder, info


def project_latents_svd(z: np.ndarray, svd_info: dict) -> np.ndarray:
    """Project raw Stage 1 latents (N, d) into the pruned whitened basis (N, r)."""
    return ((np.asarray(z, dtype=np.float64) - svd_info["mu_z"][None, :]) @ svd_info["v_r"]) / svd_info["sigma_r"][None, :]


def compile_model(model: nn.Module, label: str) -> nn.Module:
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
