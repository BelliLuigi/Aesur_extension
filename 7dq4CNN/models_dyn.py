"""
Shared PyTorch models and exact differentiable loss for orbital phase (orbphase)
and coprecessing quaternion (q_copr) autoencoders paired with COOAE_3.

Contents:
  - reconstruct_inertial_22_torch: Exact Cayley-Klein Wigner-D^(2) rotation in
    float64/complex128 matching gwsurrogate.new.precessing_surrogate.rotateWaveform
    to machine precision (~8.4e-16).
  - exact_mismatch_torch: Cancellation-free 0.5 * ||h_hat_p - h_hat_t||^2 in float64.
  - LogMismatchL1Loss: Exact log(MM_exact + log_eps) + lambda_l1 * L1(pred, target).
    No proxies, no approximations, no extra regularization terms.
  - OrbPhaseNarrowIRMAE: Reuses NarrowEncoder/LinearMatrices/NarrowDecoder from
    inertial7D/complete_pipeline/models_mlp.py (default latent_dim=96, n=256, l=4).
  - QuatCNNIRMAE: Scaled-down 4-channel mirror of COOAE with unit-quaternion
    output projection onto S^3 (default latent_channels=4, latent_length=32 -> z=128, l=4).
"""

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS_MLP_DIR = os.path.join(_REPO_ROOT, "inertial7D", "complete_pipeline")
if _MODELS_MLP_DIR not in sys.path:
    sys.path.insert(0, _MODELS_MLP_DIR)

from models_mlp import LinearMatrices, NarrowDecoder, NarrowEncoder, irmae  # noqa: E402


# =============================================================================
# Exact Differentiable Inertial (2, 2) Rotation & Loss
# =============================================================================

def reconstruct_inertial_22_torch(
    coorb_modes: torch.Tensor,
    orbphase: torch.Tensor,
    q_copr: torch.Tensor,
) -> torch.Tensor:
    """
    Compute exact inertial (2, 2) mode from all 5 co-orbital l=2 modes, orbital phase,
    and coprecessing quaternion in differentiable float64/complex128 PyTorch.

    Matches gwsurrogate.new.precessing_surrogate.rotateWaveform(q_full, h)[4]
    with q_full = multiplyQuats(q_copr, [cos(orbphase/2), 0, 0, sin(orbphase/2)])
    to ~8.4e-16 (verified against NRSur7dq4v2_dataset.hdf).

    Args:
        coorb_modes: (B, 5, L) complex128 tensor [m = -2, -1, 0, +1, +2].
        orbphase:    (B, L) float64 tensor in radians.
        q_copr:      (B, 4, L) float64 unit quaternion tensor.

    Returns:
        (B, L) complex128 inertial (2, 2) waveform.
    """
    if orbphase.ndim == 3 and orbphase.shape[1] == 1:
        orbphase = orbphase.squeeze(1)

    half = 0.5 * orbphase
    c = torch.cos(half)
    s = torch.sin(half)

    q0, q1, q2, q3 = q_copr[:, 0], q_copr[:, 1], q_copr[:, 2], q_copr[:, 3]
    qf0 = q0 * c - q3 * s
    qf1 = q2 * s + q1 * c
    qf2 = -q1 * s + q2 * c
    qf3 = q0 * s + q3 * c

    inv_norm = torch.rsqrt(qf0 * qf0 + qf1 * qf1 + qf2 * qf2 + qf3 * qf3 + 1e-30)
    qf0 = qf0 * inv_norm
    qf1 = qf1 * inv_norm
    qf2 = qf2 * inv_norm
    qf3 = qf3 * inv_norm

    # Boyle (2013) Cayley-Klein parameters for quatInv(q_full)
    ra = torch.complex(qf0, -qf3)
    rb = torch.complex(-qf2, -qf1)
    ra2 = ra * ra
    rb2 = rb * rb

    d_m2 = rb2 * rb2
    d_m1 = 2.0 * ra * (rb2 * rb)
    d_0 = math.sqrt(6.0) * ra2 * rb2
    d_p1 = 2.0 * (ra2 * ra) * rb
    d_p2 = ra2 * ra2

    return (
        d_m2 * coorb_modes[:, 0]
        + d_m1 * coorb_modes[:, 1]
        + d_0 * coorb_modes[:, 2]
        + d_p1 * coorb_modes[:, 3]
        + d_p2 * coorb_modes[:, 4]
    )


def exact_mismatch_torch(
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    norm_eps: float = 1e-30,
) -> torch.Tensor:
    """
    Cancellation-free exact waveform mismatch (strictly >= 0 in float64/complex128):
        MM = 0.5 * ||h_pred/||h_pred|| - h_true/||h_true||||^2 = 1 - Re<h_hat_p, h_hat_t>.
    Returns shape (B,) float64.
    """
    hp = h_pred.to(torch.complex128)
    ht = h_true.to(torch.complex128)
    hp_hat = hp / torch.sqrt((hp.real * hp.real + hp.imag * hp.imag).sum(dim=-1, keepdim=True) + norm_eps)
    ht_hat = ht / torch.sqrt((ht.real * ht.real + ht.imag * ht.imag).sum(dim=-1, keepdim=True) + norm_eps)
    diff = hp_hat - ht_hat
    return 0.5 * (diff.real * diff.real + diff.imag * diff.imag).sum(dim=-1)


class LogMismatchL1Loss(nn.Module):
    """
    Pure log(MM_exact + log_eps) + lambda_l1 * L1(pred, target).

    No proxy terms, no weighting heuristics, no extra regularizers.
    """

    def __init__(
        self,
        lambda_mm: float = 1.0,
        lambda_l1: float = 10.0,
        log_eps: float = 1e-11,
        l1_beta: float = 0.0,
        norm_eps: float = 1e-30,
    ):
        super().__init__()
        self.lambda_mm = float(lambda_mm)
        self.lambda_l1 = float(lambda_l1)
        self.log_eps = float(log_eps)
        self.l1_beta = float(l1_beta)
        self.norm_eps = float(norm_eps)

    def forward(
        self,
        h_pred: torch.Tensor,
        h_true: torch.Tensor,
        x_pred: torch.Tensor,
        x_true: torch.Tensor,
    ):
        mm = exact_mismatch_torch(h_pred, h_true, norm_eps=self.norm_eps)
        loss_log_mm = torch.log(mm + self.log_eps).mean()

        if self.l1_beta > 0.0:
            loss_l1 = F.smooth_l1_loss(x_pred, x_true, beta=self.l1_beta, reduction="mean")
        else:
            loss_l1 = torch.abs(x_pred - x_true).mean()

        total = self.lambda_mm * loss_log_mm + self.lambda_l1 * loss_l1
        return total, mm.mean().detach(), loss_l1.detach()


# =============================================================================
# 1. Orbital Phase Narrow IRMAE
# =============================================================================

class OrbPhaseNarrowIRMAE(irmae):
    """
    Narrow MLP IRMAE for orbital phase (B, 2048) -> (B, latent_dim) -> (B, 2048).
    Identical building blocks to inertial7D/complete_pipeline/models_mlp.py.
    """

    def __init__(
        self,
        input_dim: int = 2048,
        latent_dim: int = 96,
        n: int = 256,
        lm_layers: int = 4,
    ):
        enc = NarrowEncoder(input_dim=input_dim, latent_dim=latent_dim, n=n)
        lm = LinearMatrices(latent_dim=latent_dim, layers=lm_layers)
        dec = NarrowDecoder(input_dim=input_dim, latent_dim=latent_dim, n=n)
        super().__init__(enc, lm, dec)
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n = n
        self.lm_layers = lm_layers

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm(self.e(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.d(z)


# =============================================================================
# 2. Coprecessing Quaternion 4-Channel CNN IRMAE
# =============================================================================

class QuatEncoder(nn.Module):
    """
    Scaled-down 4-channel mirror of COOEncoder.
    Input: (B, 4, 2048) -> (B, latent_channels, 32).
    """

    def __init__(self, latent_channels: int = 4):
        super().__init__()
        self.in_channels = 4
        self.in_length = 2048
        self.latent_channels = latent_channels
        self.latent_length = 32
        self.latent_dim = latent_channels * self.latent_length

        self.c1 = nn.Conv1d(4, 16, kernel_size=33, stride=3, padding=48, dilation=3, padding_mode="replicate")   # -> 683
        self.c2 = nn.Conv1d(16, 32, kernel_size=31, stride=2, padding=45, dilation=3, padding_mode="replicate")  # -> 342
        self.c3 = nn.Conv1d(32, 64, kernel_size=21, stride=2, padding=40, dilation=4, padding_mode="replicate")  # -> 171
        self.c4 = nn.Conv1d(64, 96, kernel_size=13, stride=2, padding=18, dilation=3, padding_mode="replicate")  # -> 86
        self.c5 = nn.Conv1d(96, latent_channels, kernel_size=9, stride=3, padding=20, dilation=4, padding_mode="replicate")  # -> 32
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.c1(x))
        x = self.act(self.c2(x))
        x = self.act(self.c3(x))
        x = self.act(self.c4(x))
        return self.c5(x)


class QuatDecoder(nn.Module):
    """
    Scaled-down 4-channel mirror of COODecoder with unit-quaternion projection onto S^3.
    Input: (B, latent_channels, 32) or (B, latent_dim) -> (B, 4, 2048) unit quaternions.
    """

    def __init__(self, latent_channels: int = 4, norm_eps: float = 1e-24):
        super().__init__()
        self.latent_channels = latent_channels
        self.latent_length = 32
        self.norm_eps = float(norm_eps)

        self.u5 = nn.Upsample(size=86, mode="linear", align_corners=False)
        self.c5 = nn.Conv1d(latent_channels, 96, kernel_size=9, padding="same", padding_mode="replicate")
        self.u4 = nn.Upsample(size=171, mode="linear", align_corners=False)
        self.c4 = nn.Conv1d(96, 64, kernel_size=13, padding="same", padding_mode="replicate")
        self.u3 = nn.Upsample(size=342, mode="linear", align_corners=False)
        self.c3 = nn.Conv1d(64, 32, kernel_size=21, padding="same", padding_mode="replicate")
        self.u2 = nn.Upsample(size=683, mode="linear", align_corners=False)
        self.c2 = nn.Conv1d(32, 16, kernel_size=31, padding="same", padding_mode="replicate")
        self.u1 = nn.Upsample(size=2048, mode="linear", align_corners=False)
        self.c1 = nn.Conv1d(16, 16, kernel_size=33, padding="same", padding_mode="replicate")
        self.head = nn.Conv1d(16, 4, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 2:
            z = z.view(-1, self.latent_channels, self.latent_length)
        x = self.act(self.c5(self.u5(z)))
        x = self.act(self.c4(self.u4(x)))
        x = self.act(self.c3(self.u3(x)))
        x = self.act(self.c2(self.u2(x)))
        x = self.act(self.c1(self.u1(x)))
        raw = self.head(x)
        return raw / torch.sqrt((raw * raw).sum(dim=1, keepdim=True) + self.norm_eps)


class QuatCNNIRMAE(nn.Module):
    """4-channel CNN IRMAE for coprecessing quaternions (B, 4, 2048)."""

    def __init__(self, latent_channels: int = 4, lm_layers: int = 4):
        super().__init__()
        self.encoder = QuatEncoder(latent_channels=latent_channels)
        self.flattener = nn.Flatten(start_dim=1)
        self.latent_dim = self.encoder.latent_dim
        self.latent_matrices = LinearMatrices(latent_dim=self.latent_dim, layers=lm_layers)
        self.decoder = QuatDecoder(latent_channels=latent_channels)
        self.lm_layers = lm_layers

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def lm(self, xz: torch.Tensor) -> torch.Tensor:
        if xz.ndim > 2:
            xz = self.flattener(xz)
        return self.latent_matrices(xz)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.lm(self.encode(x)))


def init_kaiming_weights(model: nn.Module):
    """Kaiming normal on GELU Conv1d layers; Xavier normal on linear projections & IRMAE stack."""
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
            is_linear_proj = name.endswith("head") or ("encoder" in name and name.endswith("c5"))
            if is_linear_proj:
                nn.init.xavier_normal_(m.weight)
            else:
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
