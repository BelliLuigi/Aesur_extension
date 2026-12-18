"""
Batched and single-point Bilby time-domain waveforms for:
  1. finetuned_sxs  (finetune_l1mm_definitive_QR_pr_ep1000, native PyTorch batching on CPU/GPU)
  2. nrsur7dq4v2    (gwsurrogate NRSur7dq4v2, multiprocessing fork pool)
  3. nrsur7dq4      (gwsurrogate NRSur7dq4, multiprocessing fork pool)

All three models use the exact same (2,2)-only conjugate-symmetric mode convention:
    H_{+2}(t) = h0 * _{-2}Y_{2,+2}(theta_jn, pi/2) * h_{22}(t)
    H_{-2}(t) = h0 * _{-2}Y_{2,-2}(theta_jn, pi/2) * conj(h_{22}(t))
    h_+(t) - i h_x(t) = H_{+2}(t) exp(-2 i phase) + H_{-2}(t) exp(+2 i phase)
with merger (t = 0) placed at time_array[0] (Bilby / bilby_batched time-domain convention).

This guarantees:
  - Apples-to-apples (2,2)-only comparison across all 3 models
  - Exact orbital_phase_marginalization=True in bilby_batched.BatchedLikelihood
  - Machine-precision agreement between single-point Bilby and batched PyTorch likelihoods
"""

import os
import sys

import h5py
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SXS_H5_PATH = os.path.join(REPO_ROOT, "datasets", "sxs_dataset_prec.h5")
SXS_REF_NPZ = os.path.join(
    REPO_ROOT, "runs", "finetune_l1mm_definitive_QR_pr_ep1000_mismatches.npz"
)
FT_AMP_CKPT = os.path.join(
    REPO_ROOT, "model_weights", "finetune_l1mm_definitive_QR_pr_ep1000_amp_best.pt"
)
FT_PHASE_CKPT = os.path.join(
    REPO_ROOT, "model_weights", "finetune_l1mm_definitive_QR_pr_ep1000_phase_best.pt"
)

for _cand in (
    os.path.join(REPO_ROOT, "complete_pipeline"),
    os.path.join(REPO_ROOT, "inertial7D", "complete_pipeline"),
    REPO_ROOT,
):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)
from models_mlp import NarrowDecoder, ResFull  # noqa: E402

MTSUN_SI = 4.925490947641267e-6       # G * M_sun / c^3 [s]
MRSUN_SI = 1476.625038050125          # G * M_sun / c^2 [m]
MPC_SI = 3.085677581491367e22         # 1 Mpc [m]
STRAIN_PREFACTOR = MRSUN_SI / MPC_SI  # h0 = STRAIN_PREFACTOR * M_tot / d_L_Mpc
Y22_PREF = np.sqrt(5.0 / (64.0 * np.pi))

# Module-level global for forked gwsurrogate worker processes
_FORK_SUR = None
_FORK_TIMES_M = None
_FORK_TAPER_FRACTION = 0.05


def load_sxs_time_grid():
    """Load the uniform dimensionless time grid [-3996, ..., 98] (dt = 2 M, N = 2048)."""
    with h5py.File(SXS_H5_PATH, "r") as f:
        return f["Times"][:].astype(np.float64)


def cartesian_to_spherical_spin(chi):
    """Convert Cartesian spin [cx, cy, cz] -> (a, tilt, phi) with a >= 0, tilt in [0, pi], phi in [0, 2pi)."""
    cx, cy, cz = float(chi[0]), float(chi[1]), float(chi[2])
    a = float(np.sqrt(cx * cx + cy * cy + cz * cz))
    if a < 1e-15:
        return 0.0, 0.0, 0.0
    tilt = float(np.arccos(np.clip(cz / a, -1.0, 1.0)))
    phi = float(np.mod(np.arctan2(cy, cx), 2.0 * np.pi))
    return a, tilt, phi


def convert_precessing_bbh_parameters(parameters):
    """
    Parameter conversion for both scalar dicts (Bilby) and batched array dicts (bilby_batched).

    Supports:
      - (chirp_mass, mass_ratio) <-> (mass_1, mass_2, total_mass)
      - spherical spins (a_1, tilt_1, phi_1, a_2, tilt_2, phi_2) -> Cartesian (chi_1x..chi_2z)
      - aligned spins (chi_1, chi_2) -> Cartesian (0, 0, chi_i)
    """
    p = dict(parameters)
    added = []

    if "mass_1" not in p or "mass_2" not in p:
        if "chirp_mass" in p and "mass_ratio" in p:
            mc = p["chirp_mass"]
            q_b = p["mass_ratio"]  # Bilby convention: m2 / m1 <= 1
            m1 = mc * (1.0 + q_b) ** 0.2 / (q_b ** 0.6)
            m2 = m1 * q_b
            p["mass_1"] = m1
            p["mass_2"] = m2
            added.extend(["mass_1", "mass_2"])
    if "total_mass" not in p and "mass_1" in p and "mass_2" in p:
        p["total_mass"] = p["mass_1"] + p["mass_2"]
        added.append("total_mass")

    for i in (1, 2):
        cx_k, cy_k, cz_k = f"chi_{i}x", f"chi_{i}y", f"chi_{i}z"
        if cx_k not in p or cy_k not in p or cz_k not in p:
            if f"a_{i}" in p and f"tilt_{i}" in p:
                a = p[f"a_{i}"]
                tilt = p[f"tilt_{i}"]
                phi = p.get(f"phi_{i}", 0.0)
                p[cx_k] = a * np.sin(tilt) * np.cos(phi)
                p[cy_k] = a * np.sin(tilt) * np.sin(phi)
                p[cz_k] = a * np.cos(tilt)
                added.extend([cx_k, cy_k, cz_k])
            elif f"chi_{i}" in p:
                zeros = np.zeros_like(p[f"chi_{i}"]) if np.ndim(p[f"chi_{i}"]) > 0 else 0.0
                p[cx_k] = zeros
                p[cy_k] = zeros
                p[cz_k] = p[f"chi_{i}"]
                added.extend([cx_k, cy_k, cz_k])
    return p, added


def _start_taper_window(n_samples, taper_fraction=0.05):
    """Smooth raised-cosine rise over the first taper_fraction of the dimensionless waveform."""
    n_taper = max(8, int(taper_fraction * n_samples))
    win = np.ones(n_samples, dtype=np.float64)
    win[:n_taper] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_taper, dtype=np.float64) / n_taper))
    return win


def h22_batch_to_modes_torch(
    h22,
    times_M_t,
    bilby_times,
    total_mass,
    luminosity_distance,
    theta_jn,
    taper_win_t,
):
    """
    Vectorized PyTorch conversion from dimensionless h_{22}(t/M) of shape (B, N_M)
    to Bilby time-domain mode dict {2: H_2, -2: H_-2}, each complex128 of shape (B, T),
    with merger (t = 0) placed at index 0 (wrapped around the segment).

    Uses exact uniform-grid linear interpolation (identical to np.interp to ~1e-15).
    """
    device = h22.device
    dtype_real = torch.float64

    n_time = len(bilby_times)
    dt = float(bilby_times[1] - bilby_times[0])
    # Centered grid tau in [-duration/2, +duration/2), with tau = 0 at index n_time // 2
    tau = (torch.arange(n_time, device=device, dtype=dtype_real) - (n_time // 2)) * dt  # (T,)

    m_tot = torch.as_tensor(total_mass, device=device, dtype=dtype_real).reshape(-1, 1)  # (B, 1)
    d_l = torch.as_tensor(luminosity_distance, device=device, dtype=dtype_real).reshape(-1, 1)
    th = torch.as_tensor(theta_jn, device=device, dtype=dtype_real).reshape(-1, 1)

    # Taper start of h22 on dimensionless grid
    h22_tap = h22.to(torch.complex128) * taper_win_t.unsqueeze(0)  # (B, N_M)

    # Uniform dimensionless grid interpolation: times_M = t0 + k * dt_M
    n_m = times_M_t.shape[0]
    t0 = times_M_t[0]
    dt_m = times_M_t[1] - times_M_t[0]

    u_m = tau.unsqueeze(0) / (m_tot * MTSUN_SI)  # (B, T)
    idx_f = (u_m - t0) / dt_m
    valid = (idx_f >= 0.0) & (idx_f <= float(n_m - 1))

    i0 = idx_f.floor().long().clamp(0, n_m - 2)
    w = (idx_f - i0.to(dtype_real)).clamp(0.0, 1.0)
    i1 = i0 + 1

    # Gather real and imaginary parts separately (fast on both CPU and CUDA)
    re0 = torch.gather(h22_tap.real, 1, i0)
    re1 = torch.gather(h22_tap.real, 1, i1)
    im0 = torch.gather(h22_tap.imag, 1, i0)
    im1 = torch.gather(h22_tap.imag, 1, i1)

    re_interp = torch.where(valid, re0 + w * (re1 - re0), torch.zeros_like(re0))
    im_interp = torch.where(valid, im0 + w * (im1 - im0), torch.zeros_like(im0))
    h22_td = torch.complex(re_interp, im_interp)  # (B, T), peak at n_time // 2

    # Shift merger (t = 0) from index n_time // 2 to index 0 (Bilby convention)
    h22_td = torch.fft.ifftshift(h22_td, dim=-1)

    # Strain amplitude + _{-2}Y_{2, +-2}(theta_jn, pi/2)
    # Note: e^{+/- 2i (pi/2)} = -1 for both m = +2 and m = -2
    h0 = STRAIN_PREFACTOR * m_tot / d_l
    cos_i = torch.cos(th)
    y22 = -Y22_PREF * (1.0 + cos_i) ** 2
    y2m2 = -Y22_PREF * (1.0 - cos_i) ** 2

    h_pos2 = (h0 * y22) * h22_td
    h_neg2 = (h0 * y2m2) * torch.conj(h22_td)
    return {2: h_pos2, -2: h_neg2}


def modes_to_bilby_polarisations(modes, phase):
    """Combine {m: H_m} at scalar `phase` into Bilby {'plus': ..., 'cross': ...} numpy arrays."""
    h = 0.0
    for m, hm in modes.items():
        h = h + hm.squeeze(0).detach().cpu().numpy() * np.exp(-1j * m * float(phase))
    return {"plus": h.real, "cross": -h.imag}


# ---------------------------------------------------------------------------
# Model 1: Finetuned SXS ep1000 (native PyTorch batched evaluation)
# ---------------------------------------------------------------------------
class FinetunedSXSModel:
    """Native PyTorch batched waveform for finetune_l1mm_definitive_QR_pr_ep1000."""

    def __init__(
        self,
        device="cpu",
        amp_ckpt=FT_AMP_CKPT,
        phase_ckpt=FT_PHASE_CKPT,
        taper_fraction=0.05,
        dtype=torch.float64,
    ):
        self.name = "finetuned_sxs"
        self.device = torch.device(device)
        self.dtype = dtype
        self.times_M = load_sxs_time_grid()
        self.times_M_t = torch.as_tensor(self.times_M, device=self.device, dtype=torch.float64)
        self.taper_win_t = torch.as_tensor(
            _start_taper_window(len(self.times_M), taper_fraction),
            device=self.device,
            dtype=torch.float64,
        )

        ck_a = torch.load(amp_ckpt, map_location=self.device, weights_only=False)
        ck_p = torch.load(phase_ckpt, map_location=self.device, weights_only=False)
        sample_len = int(ck_a["sample_len"])
        assert sample_len == len(self.times_M), (
            f"Checkpoint sample_len={sample_len} != len(times_M)={len(self.times_M)}"
        )

        self.m_a = ResFull(
            NarrowDecoder(sample_len, int(ck_a["latent_dim"]), n=int(ck_a["ae_neurons"])),
            labels=int(ck_a["labels"]),
            latent_dim=int(ck_a["latent_dim"]),
            width=int(ck_a["mapper_width"]),
            num_layers=int(ck_a["mapper_layers"]),
        ).to(device=self.device, dtype=self.dtype)
        self.m_a.load_state_dict(ck_a["model"])
        self.m_a.eval()

        self.m_p = ResFull(
            NarrowDecoder(sample_len, int(ck_p["latent_dim"]), n=int(ck_p["ae_neurons"])),
            labels=int(ck_p["labels"]),
            latent_dim=int(ck_p["latent_dim"]),
            width=int(ck_p["mapper_width"]),
            num_layers=int(ck_p["mapper_layers"]),
        ).to(device=self.device, dtype=self.dtype)
        self.m_p.load_state_dict(ck_p["model"])
        self.m_p.eval()

        if hasattr(torch, "compile"):
            try:
                self.m_a = torch.compile(self.m_a, dynamic=True)
                self.m_p = torch.compile(self.m_p, dynamic=True)
            except Exception as exc:
                print(f"[finetuned_sxs] torch.compile skipped ({exc}); using eager mode")

        self.p_mu_a = torch.as_tensor(
            np.asarray(ck_a["p_mu"], dtype=np.float64).reshape(1, -1),
            device=self.device, dtype=self.dtype,
        )
        self.p_sd_a = torch.as_tensor(
            np.asarray(ck_a["p_sd"], dtype=np.float64).reshape(1, -1),
            device=self.device, dtype=self.dtype,
        )
        self.p_mu_p = torch.as_tensor(
            np.asarray(ck_p["p_mu"], dtype=np.float64).reshape(1, -1),
            device=self.device, dtype=self.dtype,
        )
        self.p_sd_p = torch.as_tensor(
            np.asarray(ck_p["p_sd"], dtype=np.float64).reshape(1, -1),
            device=self.device, dtype=self.dtype,
        )
        self.mu_ph = torch.as_tensor(
            np.asarray(ck_p["mu_ph"], dtype=np.float64).reshape(1, -1),
            device=self.device, dtype=self.dtype,
        )
        self.sd_ph = torch.as_tensor(
            np.asarray(ck_p["sd_ph"], dtype=np.float64).reshape(1, -1),
            device=self.device, dtype=self.dtype,
        )

    @torch.inference_mode()
    def eval_h22_batch(self, q_sur, chi_1x, chi_1y, chi_1z, chi_2x, chi_2y, chi_2z):
        """Evaluate dimensionless h_{22}(t/M) for a batch of B points -> complex128 (B, 2048)."""
        arr = np.column_stack([
            np.atleast_1d(np.asarray(q_sur, dtype=np.float64)),
            np.atleast_1d(np.asarray(chi_1x, dtype=np.float64)),
            np.atleast_1d(np.asarray(chi_1y, dtype=np.float64)),
            np.atleast_1d(np.asarray(chi_1z, dtype=np.float64)),
            np.atleast_1d(np.asarray(chi_2x, dtype=np.float64)),
            np.atleast_1d(np.asarray(chi_2y, dtype=np.float64)),
            np.atleast_1d(np.asarray(chi_2z, dtype=np.float64)),
        ])
        x = torch.as_tensor(arr, device=self.device, dtype=self.dtype)
        pred_amp = self.m_a((x - self.p_mu_a) / self.p_sd_a).to(torch.float64)
        pred_ph = (self.m_p((x - self.p_mu_p) / self.p_sd_p) * self.sd_ph + self.mu_ph).to(torch.float64)
        pred_ph = torch.cat([torch.zeros_like(pred_ph[:, :1]), pred_ph[:, 1:]], dim=-1)
        return pred_amp * torch.exp(-1j * pred_ph)

    @torch.inference_mode()
    def batched_modes(self, parameters, times):
        """bilby_batched waveform callable: (parameters, times) -> {2: H_2, -2: H_-2}."""
        m1 = np.atleast_1d(np.asarray(parameters["mass_1"], dtype=np.float64))
        m2 = np.atleast_1d(np.asarray(parameters["mass_2"], dtype=np.float64))
        q_sur = m1 / m2
        h22 = self.eval_h22_batch(
            q_sur,
            parameters["chi_1x"], parameters["chi_1y"], parameters["chi_1z"],
            parameters["chi_2x"], parameters["chi_2y"], parameters["chi_2z"],
        )
        return h22_batch_to_modes_torch(
            h22=h22,
            times_M_t=self.times_M_t,
            bilby_times=times,
            total_mass=m1 + m2,
            luminosity_distance=parameters["luminosity_distance"],
            theta_jn=parameters["theta_jn"],
            taper_win_t=self.taper_win_t,
        )

    def as_bilby_source(self):
        """Return a plain Bilby time_domain_source_model function for injection & selfcheck."""
        def finetuned_sxs_source(
            time_array,
            mass_1,
            mass_2,
            chi_1x,
            chi_1y,
            chi_1z,
            chi_2x,
            chi_2y,
            chi_2z,
            luminosity_distance,
            theta_jn,
            phase,
            **kwargs,
        ):
            params = dict(
                mass_1=mass_1, mass_2=mass_2,
                chi_1x=chi_1x, chi_1y=chi_1y, chi_1z=chi_1z,
                chi_2x=chi_2x, chi_2y=chi_2y, chi_2z=chi_2z,
                luminosity_distance=luminosity_distance,
                theta_jn=theta_jn,
            )
            modes = self.batched_modes(params, time_array)
            return modes_to_bilby_polarisations(modes, phase)

        return finetuned_sxs_source


# ---------------------------------------------------------------------------
# Models 2 & 3: gwsurrogate NRSur7dq4 & NRSur7dq4v2 (multiprocessing fork pool)
# ---------------------------------------------------------------------------
def _fork_eval_one_h22(q, c1x, c1y, c1z, c2x, c2y, c2z):
    """Worker function executed inside a forked multiprocessing pool."""
    chi1 = np.array([c1x, c1y, c1z], dtype=np.float64)
    chi2 = np.array([c2x, c2y, c2z], dtype=np.float64)
    _, h_dict, _ = _FORK_SUR(float(q), chi1, chi2, times=_FORK_TIMES_M, f_low=0, ellMax=2)
    h22 = h_dict[(2, 2)].astype(np.complex128)
    # Match initial-phase alignment convention of finetuned_sxs
    return h22 * np.exp(-1j * np.angle(h22[0]))


class SurrogateModel:
    """
    gwsurrogate NRSur7dq4 / NRSur7dq4v2 wrapper following bilby-batched's
    examples/nrhybsur_injection.py multiprocessing fork-pool pattern.
    """

    def __init__(self, sur_name, device="cpu", taper_fraction=0.05):
        import gwsurrogate  # local import so OMP_NUM_THREADS can be set first

        self.name = sur_name.lower()
        self.sur_name = sur_name
        self.device = torch.device(device)
        self.taper_fraction = taper_fraction
        self.times_M = load_sxs_time_grid()
        # Keep tensors on CPU until after mp.get_context('fork').Pool() to avoid CUDA-before-fork errors
        self.times_M_t = None
        self.taper_win_t = None
        try:
            self.sur = gwsurrogate.LoadSurrogate(sur_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load gwsurrogate '{sur_name}'. Download or repair it via:\n"
                f"  .venv/bin/python -c \"import gwsurrogate; gwsurrogate.catalog.pull('{sur_name}')\"\n"
                f"Original error: {exc}"
            ) from exc

        # Bind module globals so a subsequent mp.get_context('fork').Pool inherits them zero-copy
        global _FORK_SUR, _FORK_TIMES_M, _FORK_TAPER_FRACTION
        _FORK_SUR = self.sur
        _FORK_TIMES_M = self.times_M
        _FORK_TAPER_FRACTION = taper_fraction

    def _ensure_device_tensors(self):
        if self.times_M_t is None:
            self.times_M_t = torch.as_tensor(self.times_M, device=self.device, dtype=torch.float64)
            self.taper_win_t = torch.as_tensor(
                _start_taper_window(len(self.times_M), self.taper_fraction),
                device=self.device,
                dtype=torch.float64,
            )

    def eval_h22_single(self, q, c1x, c1y, c1z, c2x, c2y, c2z):
        chi1 = np.array([c1x, c1y, c1z], dtype=np.float64)
        chi2 = np.array([c2x, c2y, c2z], dtype=np.float64)
        _, h_dict, _ = self.sur(float(q), chi1, chi2, times=self.times_M, f_low=0, ellMax=2)
        h22 = h_dict[(2, 2)].astype(np.complex128)
        return h22 * np.exp(-1j * np.angle(h22[0]))

    def make_batched_waveform(self, pool=None):
        """Return batched_modes(parameters, times) spreading gwsurrogate calls across `pool`."""
        @torch.inference_mode()
        def batched_modes(parameters, times):
            m1 = np.atleast_1d(np.asarray(parameters["mass_1"], dtype=np.float64))
            m2 = np.atleast_1d(np.asarray(parameters["mass_2"], dtype=np.float64))
            q_sur = m1 / m2
            rows = list(zip(
                q_sur,
                np.broadcast_to(np.asarray(parameters["chi_1x"], dtype=np.float64), q_sur.shape),
                np.broadcast_to(np.asarray(parameters["chi_1y"], dtype=np.float64), q_sur.shape),
                np.broadcast_to(np.asarray(parameters["chi_1z"], dtype=np.float64), q_sur.shape),
                np.broadcast_to(np.asarray(parameters["chi_2x"], dtype=np.float64), q_sur.shape),
                np.broadcast_to(np.asarray(parameters["chi_2y"], dtype=np.float64), q_sur.shape),
                np.broadcast_to(np.asarray(parameters["chi_2z"], dtype=np.float64), q_sur.shape),
            ))
            if pool is not None and len(rows) > 1:
                chunksize = max(1, len(rows) // (4 * pool._processes))
                h22_list = pool.starmap(_fork_eval_one_h22, rows, chunksize=chunksize)
            else:
                h22_list = [self.eval_h22_single(*r) for r in rows]
            h22 = torch.as_tensor(np.stack(h22_list, axis=0), device=self.device, dtype=torch.complex128)
            self._ensure_device_tensors()
            return h22_batch_to_modes_torch(
                h22=h22,
                times_M_t=self.times_M_t,
                bilby_times=times,
                total_mass=m1 + m2,
                luminosity_distance=parameters["luminosity_distance"],
                theta_jn=parameters["theta_jn"],
                taper_win_t=self.taper_win_t,
            )

        return batched_modes

    def as_bilby_source(self):
        """Return a plain Bilby time_domain_source_model function for injection & selfcheck."""
        batched_single = self.make_batched_waveform(pool=None)

        def surrogate_source(
            time_array,
            mass_1,
            mass_2,
            chi_1x,
            chi_1y,
            chi_1z,
            chi_2x,
            chi_2y,
            chi_2z,
            luminosity_distance,
            theta_jn,
            phase,
            **kwargs,
        ):
            params = dict(
                mass_1=mass_1, mass_2=mass_2,
                chi_1x=chi_1x, chi_1y=chi_1y, chi_1z=chi_1z,
                chi_2x=chi_2x, chi_2y=chi_2y, chi_2z=chi_2z,
                luminosity_distance=luminosity_distance,
                theta_jn=theta_jn,
            )
            modes = batched_single(params, time_array)
            return modes_to_bilby_polarisations(modes, phase)

        return surrogate_source


# ---------------------------------------------------------------------------
# SXS Holdout NR Injection Helper
# ---------------------------------------------------------------------------
def load_sxs_test_waveform(sxs_test_idx):
    """Load one untouched SXS NR test waveform (q in [1, 3.5]) + its 7 intrinsic parameters."""
    ref_npz = np.load(SXS_REF_NPZ, allow_pickle=True)
    te_idx = np.asarray(ref_npz["test_indices"], dtype=np.int64)
    if sxs_test_idx < 0 or sxs_test_idx >= len(te_idx):
        raise IndexError(f"sxs_test_idx={sxs_test_idx} out of range [0, {len(te_idx) - 1}]")

    with h5py.File(SXS_H5_PATH, "r") as f:
        times = f["Times"][:].astype(np.float64)
        params_all = f["Parameters"][:].astype(np.float64)
        waves_all = f["Waveforms"][:]
        names_all = f["Names"][:]

    mask = (params_all[:, 0] >= 1.0) & (params_all[:, 0] <= 3.5)
    params_filt = params_all[mask]
    waves_filt = waves_all[mask]
    names_filt = names_all[mask]

    idx = int(te_idx[sxs_test_idx])
    p = params_filt[idx]
    w = waves_filt[idx]
    h22 = w.astype(np.complex128) if np.iscomplexobj(w) else (w[0] + 1j * w[1]).astype(np.complex128)
    h22 = h22 * np.exp(-1j * np.angle(h22[0]))
    name = names_filt[idx].decode() if isinstance(names_filt[idx], bytes) else str(names_filt[idx])
    return name, times, p, h22


SXS_5MODES_H5_PATH = os.path.join(REPO_ROOT, "PE", "data", "sxs_5modes.h5")


def _ylm_l2_at_pi_over_2(theta_jn):
    """Exact _{-2}Y_{2,m}(theta_jn, pi/2) for m in (-2, -1, 0, +1, +2), verified against LAL."""
    c = float(np.cos(theta_jn))
    s = float(np.sin(theta_jn))
    return {
        2:  -np.sqrt(5.0 / (64.0 * np.pi)) * (1.0 + c) ** 2,
        1:   1j * np.sqrt(5.0 / (16.0 * np.pi)) * s * (1.0 + c),
        0:   np.sqrt(15.0 / (32.0 * np.pi)) * s ** 2,
        -1: -1j * np.sqrt(5.0 / (16.0 * np.pi)) * s * (1.0 - c),
        -2: -np.sqrt(5.0 / (64.0 * np.pi)) * (1.0 - c) ** 2,
    }


def load_sxs_test_l2_modes(sxs_test_idx, h5_path=SXS_5MODES_H5_PATH):
    """Load all 5 frame-aligned l=2 modes (m=-2..+2) for an untouched SXS test waveform."""
    sxs_name, times_M, ref_params, _ = load_sxs_test_waveform(sxs_test_idx)
    if not os.path.exists(h5_path):
        raise FileNotFoundError(
            f"Missing 5-mode SXS file '{h5_path}'.\n"
            f"Run 'uv run python PE/prepare_sxs_5modes.py' on the target machine first."
        )
    with h5py.File(h5_path, "r") as f:
        if sxs_name not in f:
            raise KeyError(
                f"{sxs_name} (sxs_test_idx={sxs_test_idx}) not found in {h5_path}. "
                f"Available: {[k for k in f.keys() if k.startswith('SXS:')]}."
            )
        modes_m = [int(m) for m in f["ModesM"][:]]
        modes_arr = np.asarray(f[sxs_name]["Modes"][:], dtype=np.complex128)
        file_times = np.asarray(f["Times"][:], dtype=np.float64)

    assert len(file_times) == len(times_M) and np.allclose(file_times, times_M), (
        "Time grid mismatch between sxs_5modes.h5 and sxs_dataset_prec.h5"
    )
    h2m = {m: modes_arr[i].copy() for i, m in enumerate(modes_m)}
    # Apply a physical orbital-phase rotation delta_phi0 = 0.5 * arg(h_{2,2}[0]) consistently across m
    delta_phi0 = 0.5 * float(np.angle(h2m[2][0]))
    for m in list(h2m.keys()):
        h2m[m] = h2m[m] * np.exp(-1j * m * delta_phi0)
    return sxs_name, times_M, ref_params, h2m


def make_fixed_h22_bilby_source(h22_nr, times_M, taper_fraction=0.05):
    """Create a Bilby time_domain_source_model that injects an exact fixed SXS NR h_{22} waveform."""
    h22_t = torch.as_tensor(h22_nr, dtype=torch.complex128).unsqueeze(0)
    times_M_t = torch.as_tensor(times_M, dtype=torch.float64)
    taper_t = torch.as_tensor(_start_taper_window(len(times_M), taper_fraction), dtype=torch.float64)

    def sxs_nr_source(time_array, mass_1, mass_2, luminosity_distance, theta_jn, phase, **kwargs):
        modes = h22_batch_to_modes_torch(
            h22=h22_t,
            times_M_t=times_M_t,
            bilby_times=time_array,
            total_mass=mass_1 + mass_2,
            luminosity_distance=luminosity_distance,
            theta_jn=theta_jn,
            taper_win_t=taper_t,
        )
        return modes_to_bilby_polarisations(modes, phase)

    return sxs_nr_source


def make_fixed_l2_bilby_source(h2m_dict, times_M, taper_fraction=0.05):
    """Create a Bilby time_domain_source_model injecting all 5 l=2 modes (m=-2..+2)."""
    times_M_t = torch.as_tensor(times_M, dtype=torch.float64)
    taper_t = torch.as_tensor(_start_taper_window(len(times_M), taper_fraction), dtype=torch.float64)
    modes_t = {
        int(m): torch.as_tensor(arr, dtype=torch.complex128) * taper_t
        for m, arr in h2m_dict.items()
    }
    n_m = times_M_t.shape[0]
    t0 = times_M_t[0]
    dt_m = times_M_t[1] - times_M_t[0]

    def sxs_nr_l2_source(time_array, mass_1, mass_2, luminosity_distance, theta_jn, phase, **kwargs):
        n_time = len(time_array)
        dt = float(time_array[1] - time_array[0])
        tau = (torch.arange(n_time, dtype=torch.float64) - (n_time // 2)) * dt
        m_tot = float(mass_1 + mass_2)
        d_l = float(luminosity_distance)

        u_m = tau / (m_tot * MTSUN_SI)
        idx_f = (u_m - t0) / dt_m
        valid = (idx_f >= 0.0) & (idx_f <= float(n_m - 1))
        i0 = idx_f.floor().long().clamp(0, n_m - 2)
        w = (idx_f - i0.to(torch.float64)).clamp(0.0, 1.0)
        i1 = i0 + 1

        h0 = STRAIN_PREFACTOR * m_tot / d_l
        ylm = _ylm_l2_at_pi_over_2(float(theta_jn))
        zero = torch.zeros(n_time, dtype=torch.float64)

        out_modes = {}
        for m, hm_tap in modes_t.items():
            re = torch.where(valid, hm_tap.real[i0] + w * (hm_tap.real[i1] - hm_tap.real[i0]), zero)
            im = torch.where(valid, hm_tap.imag[i0] + w * (hm_tap.imag[i1] - hm_tap.imag[i0]), zero)
            hm_td = torch.fft.ifftshift(torch.complex(re, im), dim=-1)
            out_modes[m] = (h0 * ylm[m]) * hm_td.unsqueeze(0)
        return modes_to_bilby_polarisations(out_modes, phase)

    return sxs_nr_l2_source
