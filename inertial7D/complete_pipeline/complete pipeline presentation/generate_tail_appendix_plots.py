#!/usr/bin/env python3
"""Generate 5 backup/appendix figures explaining the q <= 3.5 cut:
  1. appendix_ae_vs_mapper_tail.pdf  — Stage 1 AE (irmae_L1MM) vs Unrestricted Mapper (N=10,240)
  2. appendix_tail_population.pdf    — Tail population (M >= 1e-3) in (q, chi_1z) & (q, chi_p)
  3-5. appendix_tail_rank_{1,70,150}.pdf — Rank #1, #70, #150 worst tail waveforms (Re[h], dphi, dA)
"""

import os
import sys
import h5py
import numpy as np
import torch
from torch.utils.data import random_split

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

REPO_ROOT = "/home/wiz/Aesur_ext"
PIPELINE_DIR = os.path.join(REPO_ROOT, "inertial7D", "complete_pipeline")
OUT_DIR = os.path.join(PIPELINE_DIR, "complete pipeline presentation")
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, PIPELINE_DIR)
from models_mlp import LinearMatrices, NarrowDecoder, NarrowEncoder, irmae
from utils_inertial7d import wave_to_phase

JQ_DARK = "#121212"
JQ_GRAY = "#757575"
JQ_BLUE = "#4A90E2"
JQ_BLUE_DARK = "#1F4E8C"
JQ_ORANGE = "#E67E22"
JQ_ORANGE_DARK = "#A04000"
JQ_GREEN = "#27AE60"
JQ_RED = "#C0392B"
JQ_LIGHT = "#F4F6F8"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
    "axes.edgecolor": JQ_DARK,
    "axes.linewidth": 0.85,
    "axes.labelcolor": JQ_DARK,
    "xtick.color": JQ_DARK,
    "ytick.color": JQ_DARK,
    "text.color": JQ_DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#D9D9D9",
    "grid.linewidth": 0.55,
    "grid.linestyle": "--",
})


def fmt_sci(v):
    exp = int(np.floor(np.log10(max(v, 1e-30))))
    mant = v / (10.0 ** exp)
    return rf"{mant:.2f}\times 10^{{{exp}}}"


def compute_chi_p(params):
    q = params[:, 0]
    c1 = params[:, 1:4]
    c2 = params[:, 4:7]
    b_factor = (4.0 + 3.0 * q) / (q * (4.0 * q + 3.0))
    return np.maximum(np.hypot(c1[:, 0], c1[:, 1]), b_factor * np.hypot(c2[:, 0], c2[:, 1]))


def plot_ae_vs_mapper_tail(ae_mm, mapper_mm):
    ae_c = np.clip(ae_mm, 1e-10, 1.0)
    mp_c = np.clip(mapper_mm, 1e-10, 1.0)
    bins = np.logspace(-8.5, 0.0, 54)

    fig, ax = plt.subplots(figsize=(10.4, 4.45), dpi=220)
    ax.hist(ae_c, bins=bins, histtype="stepfilled", alpha=0.30, color=JQ_BLUE, edgecolor="none")
    ax.hist(ae_c, bins=bins, histtype="step", lw=2.1, color=JQ_BLUE_DARK,
            label=rf"IRMAE: med $= {fmt_sci(np.median(ae_c))}$, tail $= {(ae_c >= 1e-3).sum()}$")

    ax.hist(mp_c, bins=bins, histtype="stepfilled", alpha=0.22, color=JQ_ORANGE, edgecolor="none")
    ax.hist(mp_c, bins=bins, histtype="step", lw=2.0, ls="--", color=JQ_ORANGE_DARK,
            label=rf"MAPPER: med $= {fmt_sci(np.median(mp_c))}$, tail $= {(mp_c >= 1e-3).sum()}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-8, 1.0)
    ax.set_ylim(0.7, 12000)
    ax.set_xticks([10.0 ** e for e in range(-8, 1)])
    ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(y):,}" if y >= 1 else ""))
    ax.grid(True, which="major", alpha=0.6)
    ax.tick_params(axis="both", labelsize=10.2)

    ax.set_xlabel(r"Joint test-set mismatch $\mathcal{M}$ ($q \in [1, 4]$, $N = 10{,}240$)", fontsize=11.2, labelpad=5)
    ax.set_ylabel("Waveform count (log scale)", fontsize=11.2, labelpad=5)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"appendix_ae_vs_mapper_tail.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("Saved appendix_ae_vs_mapper_tail.pdf/.png")


def plot_tail_population(params_test, ae_mm, mapper_mm):
    q = params_test[:, 0]
    chi1z = params_test[:, 3]
    chi_p = compute_chi_p(params_test)

    models = [
        ("IRMAE", ae_mm),
        ("MAPPER", mapper_mm),
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 5.15), dpi=220, sharex=True,
        gridspec_kw={"wspace": 0.16, "hspace": 0.22},
    )

    cmap = plt.get_cmap("inferno_r")
    vmin, vmax = -3.0, -0.5

    for r, (label, mm) in enumerate(models):
        tail = mm >= 1e-3
        bulk = ~tail
        n_tail = int(tail.sum())
        log_mm_tail = np.log10(np.clip(mm[tail], 1e-3, 1.0))

        # Left: q vs chi_1z
        ax = axes[r, 0]
        ax.scatter(q[bulk], chi1z[bulk], s=5, color="#CFD4DA", alpha=0.35, edgecolors="none", rasterized=True, label=r"Bulk ($\mathcal{M}<10^{-3}$)")
        sc = ax.scatter(q[tail], chi1z[tail], c=log_mm_tail, cmap=cmap, vmin=vmin, vmax=vmax,
                        s=26, edgecolors="#121212", linewidths=0.35, zorder=4, label=rf"Tail ($N={n_tail}$)")
        ax.axvline(3.5, color=JQ_RED, ls="--", lw=1.2, zorder=5)
        ax.axhline(0.0, color=JQ_GRAY, ls=":", lw=0.7)
        ax.set_xlim(0.95, 4.05)
        ax.set_ylim(-0.85, 0.85)
        ax.set_ylabel(r"$\chi_{1z}$", fontsize=10.2)
        ax.set_title(rf"{label}: $q$ vs $\chi_{{1z}}$ ($N={n_tail}$)", fontsize=10.0, fontweight="bold", pad=4)
        ax.grid(True, alpha=0.45)
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.0, markerscale=1.1)

        # Right: q vs chi_p
        ax = axes[r, 1]
        ax.scatter(q[bulk], chi_p[bulk], s=5, color="#CFD4DA", alpha=0.35, edgecolors="none", rasterized=True)
        ax.scatter(q[tail], chi_p[tail], c=log_mm_tail, cmap=cmap, vmin=vmin, vmax=vmax,
                   s=26, edgecolors="#121212", linewidths=0.35, zorder=4)
        ax.axvline(3.5, color=JQ_RED, ls="--", lw=1.2, zorder=5)
        ax.set_xlim(0.95, 4.05)
        ax.set_ylim(-0.02, 0.84)
        ax.set_ylabel(r"$\chi_p$", fontsize=10.2)
        ax.set_title(rf"{label}: $q$ vs $\chi_p$ ($N={n_tail}$)", fontsize=10.0, fontweight="bold", pad=4)
        ax.grid(True, alpha=0.45)

        if r == 1:
            axes[r, 0].set_xlabel(r"Mass ratio $q$", fontsize=10.2)
            axes[r, 1].set_xlabel(r"Mass ratio $q$", fontsize=10.2)

    for ax in axes.ravel():
        ax.tick_params(axis="both", labelsize=8.8)

    fig.subplots_adjust(left=0.075, right=0.895, bottom=0.10, top=0.93)
    cax = fig.add_axes([0.912, 0.10, 0.017, 0.83])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label(r"$\log_{10}(\mathcal{M})$ for $\mathcal{M} \geq 10^{-3}$", fontsize=9.8, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.8)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"appendix_tail_population.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("Saved appendix_tail_population.pdf/.png")


def plot_tail_rank_slides(h5_test, params_test, ae_joint_mm, ae_amp_mm, ae_ph_mm, ranks=(1, 70, 150)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    order_desc = np.argsort(ae_joint_mm)[::-1]
    selected_test_pos = [int(order_desc[r - 1]) for r in ranks]
    selected_h5_idx = [int(h5_test[p]) for p in selected_test_pos]

    # Load only the 3 selected waveforms + times
    h5_path = os.path.join(REPO_ROOT, "datasets", "NRSur7dq4v2_dataset.hdf")
    with h5py.File(h5_path, "r") as f:
        times = f["Times"][:].astype(np.float64)
        sample_len = len(times)
        wf_sel = np.stack([f["Waveforms"][idx] for idx in selected_h5_idx], axis=0)

    amp_true = np.abs(wf_sel).astype(np.float64)
    ph_true = wave_to_phase(wf_sel).astype(np.float64)

    # Load Stage 1 unrestricted IRMAE models
    ck_a = torch.load(os.path.join(REPO_ROOT, "model_weights", "irmAE_amp_l1mm_definitive_amp_irmae_best.pt"), map_location=device, weights_only=False)
    ck_p = torch.load(os.path.join(REPO_ROOT, "model_weights", "irmAE_phase_l1mm_definitive_phase_irmae_best.pt"), map_location=device, weights_only=False)
    norm_p = np.load(os.path.join(REPO_ROOT, ck_p["norm_path"]))
    mu_ph = norm_p["mu_ph"].astype(np.float64)
    sd_ph = norm_p["sd_ph"].astype(np.float64)

    ae_amp = irmae(
        NarrowEncoder(sample_len, int(ck_a["latent_dim"]), n=int(ck_a["ae_neurons"])),
        LinearMatrices(int(ck_a["latent_dim"]), int(ck_a["lm_layers"])),
        NarrowDecoder(sample_len, int(ck_a["latent_dim"]), n=int(ck_a["ae_neurons"])),
    ).to(device=device, dtype=torch.float64)
    ae_amp.load_state_dict(ck_a["ae_amp"])
    ae_amp.eval()

    ae_ph = irmae(
        NarrowEncoder(sample_len, int(ck_p["latent_dim"]), n=int(ck_p["ae_neurons"])),
        LinearMatrices(int(ck_p["latent_dim"]), int(ck_p["lm_layers"])),
        NarrowDecoder(sample_len, int(ck_p["latent_dim"]), n=int(ck_p["ae_neurons"])),
    ).to(device=device, dtype=torch.float64)
    ae_ph.load_state_dict(ck_p["ae_phase"])
    ae_ph.eval()

    ph_in = (ph_true - mu_ph[None, :]) / sd_ph[None, :]
    with torch.no_grad():
        amp_pred = ae_amp(torch.from_numpy(amp_true).to(device)).cpu().numpy()
        ph_pred = ae_ph(torch.from_numpy(ph_in).to(device)).cpu().numpy() * sd_ph[None, :] + mu_ph[None, :]
        ph_pred[:, 0] = 0.0

    h_true = amp_true * np.exp(-1j * ph_true)
    h_pred = amp_pred * np.exp(-1j * ph_pred)
    chi_p_all = compute_chi_p(params_test)

    # Window [-500, max] for all 3 panels
    zoom_mask = times >= -500.0
    t_zoom = times[zoom_mask]

    for k, (rank, pos) in enumerate(zip(ranks, selected_test_pos)):
        q_val = params_test[pos, 0]
        chi1z_val = params_test[pos, 3]
        chip_val = chi_p_all[pos]
        mm_j = ae_joint_mm[pos]
        mm_a = ae_amp_mm[pos]

        dphi = ph_pred[k, zoom_mask] - ph_true[k, zoom_mask]
        damp = (amp_pred[k, zoom_mask] - amp_true[k, zoom_mask]) * 1e3  # in 1e-3 units

        fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.25), dpi=220, gridspec_kw={"wspace": 0.28})

        # Panel 1: Re[h(t)] on [-500, max]
        ax = axes[0]
        ax.plot(t_zoom, np.real(h_true[k, zoom_mask]), color=JQ_DARK, lw=1.35, label=r"True $\mathrm{Re}[h(t)]$")
        ax.plot(t_zoom, np.real(h_pred[k, zoom_mask]), color=JQ_RED, lw=1.15, ls="--", alpha=0.92, label=r"AE $\mathrm{Re}[\hat{h}(t)]$")
        ax.set_xlim(-500.0, t_zoom[-1])
        ax.set_xlabel(r"Time $t\,[M]$", fontsize=10.0)
        ax.set_ylabel(r"$\mathrm{Re}[h(t)]$", fontsize=10.0)
        ax.set_title("1. Waveform", fontsize=10.0, fontweight="bold", pad=6)
        ax.grid(True, alpha=0.5)
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.2)

        # Panel 2: Phase difference on [-500, max]
        ax = axes[1]
        ax.plot(t_zoom, dphi, color=JQ_RED, lw=1.15, label=r"$\hat{\phi}(t)-\phi(t)$")
        ax.axhline(0.0, color=JQ_GRAY, lw=0.7, ls=":")
        if np.max(np.abs(dphi)) < 15.0:
            ax.axhline(np.pi, color=JQ_GRAY, lw=0.8, ls="--")
            ax.axhline(-np.pi, color=JQ_GRAY, lw=0.8, ls="--")
        ax.set_xlim(-500.0, t_zoom[-1])
        ax.set_xlabel(r"Time $t\,[M]$", fontsize=10.0)
        ax.set_ylabel(r"$\hat{\phi}(t) - \phi(t)$ (rad)", fontsize=10.0)
        ax.set_title("2. Phase Error", fontsize=10.0, fontweight="bold", pad=6)
        ax.grid(True, alpha=0.5)
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.2)

        # Panel 3: Amplitude difference on [-500, max]
        ax = axes[2]
        ax.plot(t_zoom, damp, color=JQ_DARK, lw=1.0)
        ax.fill_between(t_zoom, 0, damp, where=damp >= 0, color=JQ_GREEN, alpha=0.30)
        ax.fill_between(t_zoom, 0, damp, where=damp < 0, color=JQ_BLUE, alpha=0.30)
        ax.axhline(0.0, color=JQ_GRAY, lw=0.7, ls=":")
        ax.set_xlim(-500.0, t_zoom[-1])
        ax.set_xlabel(r"Time $t\,[M]$", fontsize=10.0)
        ax.set_ylabel(r"$\hat{A}(t) - A(t)\ (\times 10^{-3})$", fontsize=10.0)
        ax.set_title("3. Amplitude Error", fontsize=10.0, fontweight="bold", pad=6)
        ax.grid(True, alpha=0.5)
        ax.text(
            0.03, 0.96,
            rf"$\mathcal{{M}}_A = {fmt_sci(mm_a)}$" + "\n" + rf"$\max|\Delta A| = {np.max(np.abs(amp_pred[k, zoom_mask]-amp_true[k, zoom_mask])):.4f}$",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=JQ_GREEN, lw=0.8),
        )

        for ax in axes:
            ax.tick_params(axis="both", labelsize=8.8)

        fig.suptitle(
            rf"$q = {q_val:.2f},\quad \chi_{{1z}} = {chi1z_val:+.2f},\quad \chi_p = {chip_val:.2f}$",
            fontsize=11.0, fontweight="bold", y=0.98,
        )
        fig.subplots_adjust(top=0.85, bottom=0.14, left=0.07, right=0.99)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FIG_DIR, f"appendix_tail_rank_{rank}.{ext}"), bbox_inches="tight")
        plt.close(fig)
        print(f"Saved appendix_tail_rank_{rank}.pdf/.png (q={q_val:.2f}, chi1z={chi1z_val:+.2f}, chip={chip_val:.2f}, M={mm_j:.2e}, M_A={mm_a:.2e})")


if __name__ == "__main__":
    # Load Stage 1 cached test mismatches + unrestricted Stage 2 mapper mismatches
    s1 = np.load(os.path.join(OUT_DIR, "computed_test_mismatches.npz"), allow_pickle=True)
    mp = np.load(os.path.join(REPO_ROOT, "runs", "compare_irmae_pruned_vs_b512_joint_mismatches.npz"), allow_pickle=True)

    ae_joint = s1["s1_joint_mm"]
    ae_amp = s1["s1_amp_mm"]
    ae_ph = s1["s1_phase_mm"]
    mapper_joint = mp["mm_joint_unpruned"]

    # Load test parameters (exact seed=42 80/10/10 split)
    with h5py.File(os.path.join(REPO_ROOT, "datasets", "NRSur7dq4v2_dataset.hdf"), "r") as f:
        n_base = f["Waveforms"].shape[0]
        gen = torch.Generator().manual_seed(42)
        _, _, te_sub = random_split(np.arange(n_base), [0.8, 0.1, 0.1], generator=gen)
        h5_test = np.array(te_sub.indices)
        params_test = f["Parameters"][:][h5_test].astype(np.float64)

    plot_ae_vs_mapper_tail(ae_joint, mapper_joint)
    plot_tail_population(params_test, ae_joint, mapper_joint)
    plot_tail_rank_slides(h5_test, params_test, ae_joint, ae_amp, ae_ph, ranks=(1, 70, 150))
