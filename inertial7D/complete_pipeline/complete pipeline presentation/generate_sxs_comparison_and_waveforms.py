#!/usr/bin/env python3
"""Compare NRSur7dq4v2 vs finetune ep1000 on the SXS holdout test set (N=86)
and plot count histogram + median, worst, and random waveform reconstructions & errors."""

import os
import sys
import h5py
import numpy as np
import torch
import gwsurrogate

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm

REPO_ROOT = "/home/wiz/Aesur_ext"
PIPELINE_DIR = os.path.join(REPO_ROOT, "inertial7D", "complete_pipeline")
OUT_DIR = os.path.join(PIPELINE_DIR, "complete pipeline presentation")
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, PIPELINE_DIR)
from models_mlp import NarrowDecoder, ResFull
from utils_inertial7d import TasosOverlapTorch, wave_to_phase
from finetune_sxs import load_sxs_dataset

# Jacquenetta theme palette
JQ_DARK = "#121212"
JQ_GRAY = "#757575"
JQ_BLUE = "#4A90E2"
JQ_BLUE_DARK = "#2B6CB0"
JQ_ORANGE = "#E67E22"
JQ_GREEN = "#27AE60"
JQ_RED = "#C0392B"
JQ_LIGHT = "#F4F6F8"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
    "axes.edgecolor": JQ_DARK,
    "axes.linewidth": 0.9,
    "axes.labelcolor": JQ_DARK,
    "xtick.color": JQ_DARK,
    "ytick.color": JQ_DARK,
    "text.color": JQ_DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#D9D9D9",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
})


def fmt_sci(v):
    exp = int(np.floor(np.log10(max(v, 1e-30))))
    mant = v / (10.0 ** exp)
    return rf"{mant:.2f}\times 10^{{{exp}}}"


def chi_eff_and_chi_p(params_row):
    q = float(params_row[0])
    chi1 = np.asarray(params_row[1:4], dtype=np.float64)
    chi2 = np.asarray(params_row[4:7], dtype=np.float64)
    m1 = q / (1.0 + q)
    m2 = 1.0 / (1.0 + q)
    chi_eff = m1 * chi1[2] + m2 * chi2[2]
    b1 = 2.0 + 1.5 / q
    b2 = 2.0 + 1.5 * q
    chi1_perp = np.hypot(chi1[0], chi1[1])
    chi2_perp = np.hypot(chi2[0], chi2[1])
    chi_p = max(chi1_perp, (b2 / b1) * (m2 / m1) ** 2 * chi2_perp)
    return q, chi_eff, chi_p


def compute_all():
    cache_path = os.path.join(OUT_DIR, "computed_sxs_nrsur_vs_ep1000.npz")
    if os.path.exists(cache_path):
        print(f"Loading cached SXS comparison from {cache_path}")
        return dict(np.load(cache_path, allow_pickle=True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    sxs_path = os.path.join(REPO_ROOT, "datasets", "sxs_dataset_prec.h5")
    ref_npz = np.load(
        os.path.join(REPO_ROOT, "runs", "finetune_l1mm_definitive_QR_pr_ep1000_mismatches.npz"),
        allow_pickle=True,
    )
    te_idx = np.asarray(ref_npz["test_indices"], dtype=np.int64)

    data = load_sxs_dataset(sxs_path, apply_filter=True, q_min=1.0, q_max=3.5)
    with h5py.File(sxs_path, "r") as f:
        times = f["Times"][:].astype(np.float64)

    params_te = data["params_np"][te_idx]
    names_te = np.asarray(data["names"][te_idx], dtype=str)
    ampl_te = data["ampl_t"][te_idx].to(torch.float64)
    phase_te = data["phase_t"][te_idx].to(torch.float64)
    h_true_te = data["h_true"][te_idx].to(torch.complex128)
    n_test = len(te_idx)
    print(f"Loaded SXS test set: N_test = {n_test}, times=[{times[0]}, {times[-1]}]")

    # 1. Evaluate NRSur7dq4v2 on the exact 86 SXS test waveforms
    print("Evaluating NRSur7dq4v2 via gwsurrogate...")
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4v2")
    nrsur_waves = np.empty((n_test, len(times)), dtype=np.complex128)
    for k in range(n_test):
        q = float(params_te[k, 0])
        chi1 = params_te[k, 1:4]
        chi2 = params_te[k, 4:7]
        _, h_dict, _ = sur(q, chi1, chi2, times=times, f_low=0, ellMax=2)
        nrsur_waves[k] = h_dict[(2, 2)].astype(np.complex128)

    h_nrsur_te = torch.from_numpy(nrsur_waves).to(torch.complex128)
    h_nrsur_te = h_nrsur_te * torch.exp(-1j * torch.angle(h_nrsur_te[:, :1]))
    nrsur_joint_mm = (1.0 - TasosOverlapTorch(h_true_te.to(device), h_nrsur_te.to(device), eps=1e-30)).cpu().numpy()

    # 2. Evaluate finetune_l1mm_definitive_QR_pr_ep1000
    ck_a = torch.load(
        os.path.join(REPO_ROOT, "model_weights", "finetune_l1mm_definitive_QR_pr_ep1000_amp_best.pt"),
        map_location=device, weights_only=False,
    )
    ck_p = torch.load(
        os.path.join(REPO_ROOT, "model_weights", "finetune_l1mm_definitive_QR_pr_ep1000_phase_best.pt"),
        map_location=device, weights_only=False,
    )
    sample_len = int(ck_a["sample_len"])

    m_a = ResFull(
        NarrowDecoder(sample_len, int(ck_a["latent_dim"]), n=int(ck_a["ae_neurons"])),
        labels=int(ck_a["labels"]), latent_dim=int(ck_a["latent_dim"]),
        width=int(ck_a["mapper_width"]), num_layers=int(ck_a["mapper_layers"]),
    ).to(device=device, dtype=torch.float64)
    m_a.load_state_dict(ck_a["model"])
    m_a.eval()

    m_p = ResFull(
        NarrowDecoder(sample_len, int(ck_p["latent_dim"]), n=int(ck_p["ae_neurons"])),
        labels=int(ck_p["labels"]), latent_dim=int(ck_p["latent_dim"]),
        width=int(ck_p["mapper_width"]), num_layers=int(ck_p["mapper_layers"]),
    ).to(device=device, dtype=torch.float64)
    m_p.load_state_dict(ck_p["model"])
    m_p.eval()

    x_a = torch.from_numpy((params_te - ck_a["p_mu"]) / ck_a["p_sd"]).to(device=device, dtype=torch.float64)
    x_p = torch.from_numpy((params_te - ck_p["p_mu"]) / ck_p["p_sd"]).to(device=device, dtype=torch.float64)
    mu_ph_t = torch.from_numpy(np.asarray(ck_p["mu_ph"], dtype=np.float64)).to(device=device).view(1, -1)
    sd_ph_t = torch.from_numpy(np.asarray(ck_p["sd_ph"], dtype=np.float64)).to(device=device).view(1, -1)

    with torch.no_grad():
        pred_amp = m_a(x_a)
        pred_ph = m_p(x_p) * sd_ph_t + mu_ph_t
        pred_ph = torch.cat([torch.zeros_like(pred_ph[:, :1]), pred_ph[:, 1:]], dim=-1)
        h_ft_te = pred_amp * torch.exp(-1j * pred_ph)

        ft_joint_mm = (1.0 - TasosOverlapTorch(h_true_te.to(device), h_ft_te, eps=1e-30)).cpu().numpy()
        ft_amp_mm = (1.0 - TasosOverlapTorch(h_true_te.to(device), pred_amp * torch.exp(-1j * phase_te.to(device)), eps=1e-30)).cpu().numpy()
        ft_ph_mm = (1.0 - TasosOverlapTorch(h_true_te.to(device), ampl_te.to(device) * torch.exp(-1j * pred_ph), eps=1e-30)).cpu().numpy()

    diff_ft = float(np.max(np.abs(ft_joint_mm - ref_npz["test_ft_joint_mm"])))
    print(f"Verification vs saved ep1000 NPZ: max|diff| = {diff_ft:.3e}")

    res = {
        "times": times,
        "names": names_te,
        "params": params_te,
        "h_true": h_true_te.cpu().numpy(),
        "h_ft": h_ft_te.cpu().numpy(),
        "h_nrsur": h_nrsur_te.cpu().numpy(),
        "nrsur_joint_mm": nrsur_joint_mm,
        "ft_joint_mm": ft_joint_mm,
        "ft_amp_mm": ft_amp_mm,
        "ft_phase_mm": ft_ph_mm,
    }
    np.savez(cache_path, **res)
    print(f"Saved cache to {cache_path}")
    return res


def plot_nrsur_vs_ft(res):
    nrsur = np.clip(res["nrsur_joint_mm"], 1e-8, 1.0)
    ft = np.clip(res["ft_joint_mm"], 1e-8, 1.0)

    bins = np.logspace(-6.0, -1.2, 22)
    fig, ax = plt.subplots(figsize=(10.2, 4.35), dpi=220)

    ax.hist(nrsur, bins=bins, histtype="stepfilled", alpha=0.22, color=JQ_ORANGE, edgecolor="none")
    ax.hist(nrsur, bins=bins, histtype="step", lw=2.0, ls="--", color=JQ_ORANGE,
            label=rf"NRSur7dq4v2 (med $= {fmt_sci(np.median(nrsur))}$, p90 $= {fmt_sci(np.percentile(nrsur, 90))}$)")

    ax.hist(ft, bins=bins, histtype="stepfilled", alpha=0.35, color=JQ_BLUE, edgecolor="none")
    ax.hist(ft, bins=bins, histtype="step", lw=2.2, color=JQ_BLUE_DARK,
            label=rf"Finetune ep1000 (med $= {fmt_sci(np.median(ft))}$, p90 $= {fmt_sci(np.percentile(ft, 90))}$)")

    ax.axvline(np.median(nrsur), color=JQ_ORANGE, ls=":", lw=1.6)
    ax.axvline(np.median(ft), color=JQ_BLUE_DARK, ls=":", lw=1.6)

    ax.set_xscale("log")
    ax.set_xlim(1e-6, 1e-1)
    ax.set_xticks([10.0 ** e for e in range(-6, 0)])
    ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_ylim(0, 21)
    ax.grid(True, which="major", axis="both", alpha=0.65)
    ax.tick_params(axis="both", labelsize=10.5)

    ax.set_xlabel(r"Test-set joint mismatch $\mathcal{M} = 1 - \mathcal{O}(h_{\mathrm{SXS}}, h_{\mathrm{pred}})$", fontsize=11.5, labelpad=6)
    ax.set_ylabel("Waveform count", fontsize=11.5, labelpad=6)
    ax.set_title(r"NRSur7dq4v2 vs Finetune ep1000 — Untouched SXS Test Set ($N = 86$, $q \in [1, 3.5]$)", fontsize=12.0, fontweight="bold", pad=10)

    info = (
        f"N = {len(ft)} SXS test waveforms\n"
        f"Model       Med       p90       Max\n"
        f"NRSur7dq4v2 {np.median(nrsur):.2e}  {np.percentile(nrsur,90):.2e}  {np.max(nrsur):.2e}\n"
        f"FT ep1000   {np.median(ft):.2e}  {np.percentile(ft,90):.2e}  {np.max(ft):.2e}"
    )
    ax.text(
        0.015, 0.96, info, transform=ax.transAxes, va="top", ha="left", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=JQ_LIGHT, edgecolor=JQ_GRAY, lw=0.8),
        family="monospace",
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"stage3_nrsur_vs_ft_counts.{ext}"), bbox_inches="tight")
    plt.close(fig)


def plot_waveform_case(res, idx, tag, label_title):
    t = res["times"]
    h_true = res["h_true"][idx]
    h_ft = res["h_ft"][idx]
    name = str(res["names"][idx])
    q, chi_eff, chi_p = chi_eff_and_chi_p(res["params"][idx])
    mm_j = float(res["ft_joint_mm"][idx])
    mm_a = float(res["ft_amp_mm"][idx])
    mm_p = float(res["ft_phase_mm"][idx])
    mm_nr = float(res["nrsur_joint_mm"][idx])

    re_true = np.real(h_true)
    re_ft = np.real(h_ft)
    re_err = re_ft - re_true
    abs_err = np.abs(h_ft - h_true)

    zoom_mask = (t >= -250.0) & (t <= 98.0)

    fig = plt.figure(figsize=(10.5, 4.65), dpi=220)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.45, 1.0], hspace=0.12, wspace=0.20)

    ax_wf = fig.add_subplot(gs[0, 0])
    ax_wf_z = fig.add_subplot(gs[0, 1])
    ax_er = fig.add_subplot(gs[1, 0], sharex=ax_wf)
    ax_er_z = fig.add_subplot(gs[1, 1], sharex=ax_wf_z)

    # Top-left: Full waveform
    ax_wf.plot(t, re_true, color=JQ_DARK, lw=1.05, label="SXS truth", alpha=0.92)
    ax_wf.plot(t, re_ft, color=JQ_BLUE, lw=0.95, ls="--", label="Finetune ep1000", alpha=0.95)
    ax_wf.axvspan(-250, 98, color=JQ_BLUE, alpha=0.07)
    ax_wf.set_ylabel(r"$\mathrm{Re}(h_{22})$", fontsize=10.5)
    ax_wf.set_title("Full Waveform ($t \in [-3996, 98]\\,M$)", fontsize=10.5, fontweight="bold", pad=5)
    ax_wf.grid(True, alpha=0.55)
    ax_wf.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.6, ncol=2)
    plt.setp(ax_wf.get_xticklabels(), visible=False)

    # Top-right: Merger-ringdown zoom
    ax_wf_z.plot(t[zoom_mask], re_true[zoom_mask], color=JQ_DARK, lw=1.35, label="SXS truth")
    ax_wf_z.plot(t[zoom_mask], re_ft[zoom_mask], color=JQ_BLUE, lw=1.25, ls="--", label="Finetune ep1000")
    ax_wf_z.set_xlim(-250, 98)
    ax_wf_z.set_title("Merger–Ringdown Zoom ($t \in [-250, 98]\\,M$)", fontsize=10.5, fontweight="bold", pad=5)
    ax_wf_z.grid(True, alpha=0.55)
    plt.setp(ax_wf_z.get_xticklabels(), visible=False)

    # Bottom-left: Full error
    ax_er.plot(t, re_err, color=JQ_ORANGE, lw=0.85, alpha=0.85, label=r"$\mathrm{Re}(\hat{h}_{22}-h_{22})$")
    ax_er.plot(t, abs_err, color=JQ_RED, lw=1.05, alpha=0.9, label=r"$|\hat{h}_{22}-h_{22}|$")
    ax_er.axhline(0.0, color=JQ_GRAY, lw=0.7, ls=":")
    ax_er.axvspan(-250, 98, color=JQ_BLUE, alpha=0.07)
    ax_er.set_xlim(t[0], t[-1])
    ax_er.set_xlabel(r"Time $t\,[M]$", fontsize=10.5)
    ax_er.set_ylabel("Error", fontsize=10.5)
    ax_er.grid(True, alpha=0.55)
    ax_er.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.3, ncol=2)

    # Bottom-right: Zoomed error
    ax_er_z.plot(t[zoom_mask], re_err[zoom_mask], color=JQ_ORANGE, lw=1.05, alpha=0.9)
    ax_er_z.plot(t[zoom_mask], abs_err[zoom_mask], color=JQ_RED, lw=1.2, alpha=0.95)
    ax_er_z.axhline(0.0, color=JQ_GRAY, lw=0.7, ls=":")
    ax_er_z.set_xlim(-250, 98)
    ax_er_z.set_xlabel(r"Time $t\,[M]$", fontsize=10.5)
    ax_er_z.grid(True, alpha=0.55)

    for ax in (ax_wf, ax_wf_z, ax_er, ax_er_z):
        ax.tick_params(axis="both", labelsize=9.2)

    fig.suptitle(
        f"{label_title}: {name}  |  $q={q:.2f},\\ \\chi_{{\\mathrm{{eff}}}}={chi_eff:+.2f},\\ \\chi_p={chi_p:.2f}$  |  "
        f"$\\mathcal{{M}}_{{\\mathrm{{FT}}}}={fmt_sci(mm_j)}$ ($\\mathcal{{M}}_A={fmt_sci(mm_a)}$, $\\mathcal{{M}}_\\phi={fmt_sci(mm_p)}$)",
        fontsize=10.2, fontweight="bold", y=0.99,
    )
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.08, right=0.98)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"wf_{tag}.{ext}"), bbox_inches="tight")
    plt.close(fig)

    print(f"Case [{tag}]: idx={idx}, name={name}, q={q:.3f}, chi_eff={chi_eff:+.3f}, chi_p={chi_p:.3f}, "
          f"FT_joint={mm_j:.3e}, FT_amp={mm_a:.3e}, FT_ph={mm_p:.3e}, NRSur_joint={mm_nr:.3e}, max|err|={abs_err.max():.3e}")


def plot_param_heatmaps_gt5e3(res):
    params = res["params"]
    q = params[:, 0]
    chi1 = params[:, 1:4]
    chi2 = params[:, 4:7]
    chi1_mag = np.linalg.norm(chi1, axis=1)
    chi2_mag = np.linalg.norm(chi2, axis=1)
    chi1_perp = np.hypot(chi1[:, 0], chi1[:, 1])
    chi2_perp = np.hypot(chi2[:, 0], chi2[:, 1])
    b_factor = (4.0 + 3.0 * q) / (q * (4.0 * q + 3.0))
    chi_p = np.maximum(chi1_perp, b_factor * chi2_perp)

    n_test = len(q)
    models = [
        ("NRSur7dq4v2", res["nrsur_joint_mm"]),
        ("Finetune ep1000", res["ft_joint_mm"]),
    ]
    y_specs = [
        (chi1_mag, r"Primary spin $|\vec{\chi}_1|$"),
        (chi2_mag, r"Secondary spin $|\vec{\chi}_2|$"),
        (chi_p, r"Effective precessing spin $\chi_p$"),
    ]

    all_mm = np.concatenate([m for _, m in models])
    vmin = max(float(np.percentile(all_mm, 1)), 1e-6)
    vmax = float(np.max(all_mm))
    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("rainbow")
    thresh = 5e-3

    fig, axes = plt.subplots(
        2, 3, figsize=(10.8, 5.05), dpi=220, sharex=True, sharey=True,
        gridspec_kw={"wspace": 0.08, "hspace": 0.18},
    )

    for r, (model_name, mm) in enumerate(models):
        high_mask = mm > thresh
        low_mask = ~high_mask
        n_high = int(high_mask.sum())
        for c, (y_vals, y_label) in enumerate(y_specs):
            ax = axes[r, c]
            ax.scatter(
                q[low_mask], y_vals[low_mask], c=mm[low_mask], cmap=cmap, norm=norm,
                marker="o", s=34, edgecolors="#444444", linewidths=0.45, alpha=0.88, zorder=2,
            )
            ax.scatter(
                q[high_mask], y_vals[high_mask], c=mm[high_mask], cmap=cmap, norm=norm,
                marker="s", s=72, edgecolors="#000000", linewidths=0.85, zorder=4,
            )
            if r == 0:
                ax.set_title(y_label, fontsize=10.6, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(
                    f"{model_name}\nmed = {np.median(mm):.2e}\n>5e-3: {n_high}/{n_test}",
                    fontsize=8.8, fontweight="bold",
                )
            if r == 1:
                ax.set_xlabel(r"Mass ratio $q = m_1 / m_2$", fontsize=10.2)
            ax.set_xlim(0.92, 3.58)
            ax.set_ylim(-0.03, 0.86)
            ax.grid(True, alpha=0.28, linestyle="--", linewidth=0.6)
            ax.tick_params(axis="both", labelsize=9.2)

    fig.subplots_adjust(top=0.83, bottom=0.11, left=0.10, right=0.895)
    cax = fig.add_axes([0.912, 0.11, 0.017, 0.72])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="vertical")
    cbar.set_label(r"Joint Mismatch $\mathcal{M}$", fontsize=10.2, fontweight="bold")
    cbar.ax.axhline(thresh, color="#000000", linewidth=2.0)
    cbar.ax.tick_params(labelsize=9.0)

    fig.suptitle(
        f"SXS Holdout Test Set (N = {n_test}, $q \\in [1, 3.5]$) — Worst Signals ($\\mathcal{{M}} > 5\\times 10^{{-3}}$)\n"
        r"Circles: $\mathcal{M} \leq 5\times 10^{-3}$   |   Black-bordered squares: $\mathcal{M} > 5\times 10^{-3}$",
        fontsize=10.8, fontweight="bold", y=0.98,
    )
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"sxs_param_heatmaps_gt5e3.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res = compute_all()

    nrsur = res["nrsur_joint_mm"]
    ft = res["ft_joint_mm"]
    print("\n=== SXS Test Comparison (N=86) ===")
    print(f"NRSur7dq4v2: med={np.median(nrsur):.3e}, p90={np.percentile(nrsur,90):.3e}, max={np.max(nrsur):.3e}, >1e-3={(nrsur>1e-3).sum()}, >1e-2={(nrsur>1e-2).sum()}")
    print(f"FT ep1000:   med={np.median(ft):.3e}, p90={np.percentile(ft,90):.3e}, max={np.max(ft):.3e}, >1e-3={(ft>1e-3).sum()}, >1e-2={(ft>1e-2).sum()}")

    plot_nrsur_vs_ft(res)
    plot_param_heatmaps_gt5e3(res)

    order = np.argsort(ft)
    best_idx = int(order[0])
    med_idx = int(order[len(order) // 2])
    worst_idx = int(order[-1])
    rng = np.random.default_rng(2026)
    candidates = [i for i in range(len(ft)) if i not in (best_idx, med_idx, worst_idx)]
    rand_idx = int(rng.choice(candidates))

    plot_waveform_case(res, best_idx, "best", "Best SXS Test Waveform")
    plot_waveform_case(res, med_idx, "median", "Median SXS Test Waveform")
    plot_waveform_case(res, worst_idx, "worst", "Worst SXS Test Waveform")
    plot_waveform_case(res, rand_idx, "random", "Random SXS Test Waveform")
    print(f"\nSaved all 5 figures in {FIG_DIR}")
