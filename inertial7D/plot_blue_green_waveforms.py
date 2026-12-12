"""Plot reconstructed Re(h_22), amplitude, amplitude residual, phase, and phase residual
across all stages for 7 waveforms from the Blue group and 7 from the Green group:
  - Blue  (NRSur >1e-3 -> improved, still >1e-3): top 7 by NRSur mismatch
  - Green (NRSur >1e-3 -> FT <=1e-3, recovered):  top 7 by NRSur mismatch

Outputs:
  - runs/blue_group_waveforms_amp_phase.png / .pdf
  - runs/green_group_waveforms_amp_phase.png / .pdf
"""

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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from utils_mlp import wave_to_phase
from finetune_sxs import (
    load_sxs_dataset,
    load_resfull_checkpoint,
    build_resfull_from_ckpt,
    predict_resfull,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sxs_path = os.path.join(REPO_ROOT, "datasets/sxs_dataset_prec.h5")
    npz_path = os.path.join(REPO_ROOT, "runs/compare_sxs_prec_test_mismatches.npz")
    base_amp_ckpt = os.path.join(REPO_ROOT, "model_weights/mapper_amp_irmae_amp_mapper_best.pt")
    base_ph_ckpt = os.path.join(REPO_ROOT, "model_weights/mapper_phase_irmae_phase_mapper_best.pt")
    ft_amp_ckpt = os.path.join(REPO_ROOT, "model_weights/2irmae_sxs_finetune_amp_best.pt")
    ft_ph_ckpt = os.path.join(REPO_ROOT, "model_weights/2irmae_sxs_finetune_phase_best.pt")

    d = np.load(npz_path, allow_pickle=True)
    te_idx = d["test_indices"]
    m_nrsur = d["nrsur_joint_mm"]
    m_ft = d["ft_joint_mm"]
    thresh = 1e-3

    gt1 = m_nrsur > thresh
    gt3 = m_ft > thresh

    blue_all = np.where(gt1 & gt3 & (m_ft < m_nrsur))[0]
    blue_sel = blue_all[np.argsort(m_nrsur[blue_all])[::-1][:7]]

    green_all = np.where(gt1 & (~gt3))[0]
    green_sel = green_all[np.argsort(m_nrsur[green_all])[::-1][:7]]

    data = load_sxs_dataset(sxs_path, apply_filter=True)
    with h5py.File(sxs_path, "r") as f:
        times = f["Times"][:].astype(np.float64)

    sur = gwsurrogate.LoadSurrogate("NRSur7dq4v2")

    # Pre-load both model pairs once
    def load_pair(amp_path: str, ph_path: str):
        amp_ckpt = load_resfull_checkpoint(amp_path, "irmae", "amplitude")
        ph_ckpt = load_resfull_checkpoint(ph_path, "irmae", "phase")
        amp_model, amp_dtype = build_resfull_from_ckpt(amp_ckpt, device, trainable_decoder=False)
        ph_model, ph_dtype = build_resfull_from_ckpt(ph_ckpt, device, trainable_decoder=False)
        return amp_ckpt, ph_ckpt, amp_model, amp_dtype, ph_model, ph_dtype

    base_pair = load_pair(base_amp_ckpt, base_ph_ckpt)
    ft_pair = load_pair(ft_amp_ckpt, ft_ph_ckpt)

    def predict_pair(pair, params_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        amp_ckpt, ph_ckpt, amp_model, amp_dtype, ph_model, ph_dtype = pair
        x_amp = torch.from_numpy((params_sub - np.asarray(amp_ckpt["p_mu"], dtype=np.float64)) / np.asarray(amp_ckpt["p_sd"], dtype=np.float64)).to(torch.float64)
        x_ph = torch.from_numpy((params_sub - np.asarray(ph_ckpt["p_mu"], dtype=np.float64)) / np.asarray(ph_ckpt["p_sd"], dtype=np.float64)).to(torch.float64)
        pred_amp = torch.clamp(predict_resfull(amp_model, x_amp, 32, device, amp_dtype), min=0.0).numpy()
        pred_ph_raw = predict_resfull(ph_model, x_ph, 32, device, ph_dtype)
        mu_ph_t = torch.from_numpy(np.asarray(ph_ckpt["mu_ph"], dtype=np.float64))
        sd_ph_t = torch.from_numpy(np.asarray(ph_ckpt["sd_ph"], dtype=np.float64))
        pred_ph = pred_ph_raw * sd_ph_t.view(1, -1) + mu_ph_t.view(1, -1)
        pred_ph = torch.cat([torch.zeros_like(pred_ph[:, :1]), pred_ph[:, 1:]], dim=-1).numpy()
        return pred_amp, pred_ph

    styles = [
        ("SXS (true)",             "#111111", "-",  1.7, 0.95),
        ("NRSur7dq4v2",            "#1f77b4", "-",  1.2, 0.85),
        ("IRMAE Mappers (pre-FT)", "#ff7f0e", "--", 1.2, 0.85),
        ("2irmae_sxs_finetune",    "#2ca02c", "-",  1.3, 0.90),
    ]
    col_titles = [
        r"Reconstructed $\mathrm{Re}(h_{22})$",
        r"Amplitude $A(t)$",
        r"Amplitude Residual $\Delta A(t) = A_{\mathrm{model}} - A_{\mathrm{SXS}}$",
        r"Unwrapped Phase $\phi(t)$ [rad]",
        r"Phase Residual $\Delta \phi(t) = \phi_{\mathrm{model}} - \phi_{\mathrm{SXS}}$ [rad]",
    ]
    im_mask = times <= 20.0

    def plot_group(sel_local: np.ndarray, group_title: str, label_color: str, out_stem: str):
        sel_global = te_idx[sel_local]
        n_sel = len(sel_local)
        params_sub = data["params_np"][sel_global]
        names_sub = data["names"][sel_global]
        true_amp = data["ampl_t"][sel_global].numpy()
        true_ph = data["phase_t"][sel_global].numpy()

        nrsur_waves = np.empty((n_sel, len(times)), dtype=np.complex128)
        for k in range(n_sel):
            q = float(params_sub[k, 0])
            chi1 = params_sub[k, 1:4]
            chi2 = params_sub[k, 4:7]
            _, h_dict, _ = sur(q, chi1, chi2, times=times, f_low=0, ellMax=2)
            nrsur_waves[k] = h_dict[(2, 2)].astype(np.complex128)
        nrsur_amp = np.abs(nrsur_waves)
        nrsur_ph = wave_to_phase(nrsur_waves).astype(np.float64)

        base_amp, base_ph = predict_pair(base_pair, params_sub)
        ft_amp, ft_ph = predict_pair(ft_pair, params_sub)

        print(f"\n{group_title}:")
        print(f"{'Name':<13s} | {'NRSur (J/A/P)':<28s} | {'IRMAE (J/A/P)':<28s} | {'FT (J/A/P)':<28s}")
        print("-" * 106)
        for k, loc in enumerate(sel_local):
            print(
                f"{names_sub[k]:<13s} | "
                f"{d['nrsur_joint_mm'][loc]:.2e} / {d['nrsur_amp_mm'][loc]:.2e} / {d['nrsur_phase_mm'][loc]:.2e} | "
                f"{d['base_joint_mm'][loc]:.2e} / {d['base_amp_mm'][loc]:.2e} / {d['base_phase_mm'][loc]:.2e} | "
                f"{d['ft_joint_mm'][loc]:.2e} / {d['ft_amp_mm'][loc]:.2e} / {d['ft_phase_mm'][loc]:.2e}"
            )

        fig, axes = plt.subplots(
            n_sel, 5, figsize=(22.5, 2.75 * n_sel),
            gridspec_kw={"wspace": 0.24, "hspace": 0.34, "top": 0.935},
        )

        for k, loc in enumerate(sel_local):
            amps = [true_amp[k], nrsur_amp[k], base_amp[k], ft_amp[k]]
            phs = [true_ph[k], nrsur_ph[k], base_ph[k], ft_ph[k]]
            h_re = [a * np.cos(p) for a, p in zip(amps, phs)]

            ax_w, ax_a, ax_da, ax_p, ax_dp = axes[k]

            for (lbl, col, ls, lw, alp), arr in zip(styles, h_re):
                ax_w.plot(times, arr, color=col, linestyle=ls, linewidth=lw * 0.7, alpha=alp, label=lbl if k == 0 else None)

            for (lbl, col, ls, lw, alp), arr in zip(styles, amps):
                ax_a.plot(times, arr, color=col, linestyle=ls, linewidth=lw, alpha=alp)

            ax_da.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
            for (lbl, col, ls, lw, alp), arr in zip(styles[1:], amps[1:]):
                ax_da.plot(times, arr - true_amp[k], color=col, linestyle=ls, linewidth=lw, alpha=alp)

            for (lbl, col, ls, lw, alp), arr in zip(styles, phs):
                ax_p.plot(times, arr, color=col, linestyle=ls, linewidth=lw, alpha=alp)

            ax_dp.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
            dp_im_max = 0.0
            for (lbl, col, ls, lw, alp), arr in zip(styles[1:], phs[1:]):
                diff = arr - true_ph[k]
                ax_dp.plot(times, diff, color=col, linestyle=ls, linewidth=lw, alpha=alp)
                dp_im_max = max(dp_im_max, float(np.max(np.abs(diff[im_mask]))))
            pad = max(dp_im_max * 1.25, 0.05)
            ax_dp.set_ylim(-pad, pad)

            q_val = params_sub[k, 0]
            ax_w.set_ylabel(
                f"{names_sub[k]}\n"
                f"q={q_val:.2f}\n"
                f"NR:{m_nrsur[loc]:.1e}\n"
                f"FT:{m_ft[loc]:.1e}",
                fontsize=8.6, fontweight="bold", color=label_color,
            )

            ax_da.text(
                0.02, 0.92,
                f"amp mm  NR:{d['nrsur_amp_mm'][loc]:.1e} | IR:{d['base_amp_mm'][loc]:.1e} | FT:{d['ft_amp_mm'][loc]:.1e}",
                transform=ax_da.transAxes, fontsize=7.4, va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#cccccc"),
            )
            ax_dp.text(
                0.02, 0.92,
                f"ph mm  NR:{d['nrsur_phase_mm'][loc]:.1e} | IR:{d['base_phase_mm'][loc]:.1e} | FT:{d['ft_phase_mm'][loc]:.1e}",
                transform=ax_dp.transAxes, fontsize=7.4, va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#cccccc"),
            )

            for ax in (ax_w, ax_a, ax_da, ax_p, ax_dp):
                ax.set_xlim(times[0], times[-1])
                ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.5)
                ax.tick_params(labelsize=8.2)
                if k < n_sel - 1:
                    ax.set_xticklabels([])

        for c, ct in enumerate(col_titles):
            axes[0, c].set_title(ct, fontsize=10.8, fontweight="bold", pad=8)
            axes[-1, c].set_xlabel("Time $t / M$", fontsize=10.0)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", ncol=4,
            bbox_to_anchor=(0.5, 0.972), fontsize=10.2, frameon=True, framealpha=0.95,
        )
        fig.suptitle(group_title, fontsize=13.5, fontweight="bold", y=0.992)

        out_png = os.path.join(REPO_ROOT, f"runs/{out_stem}.png")
        out_pdf = os.path.join(REPO_ROOT, f"runs/{out_stem}.pdf")
        fig.savefig(out_png, dpi=180, bbox_inches="tight")
        fig.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved:\n  {out_png}\n  {out_pdf}")

    plot_group(
        blue_sel,
        "Blue Group Waveforms (NRSur > 1e-3 → Improved, Still > 1e-3, Top 7 by NRSur Mismatch)",
        "#1f77b4",
        "blue_group_waveforms_amp_phase",
    )
    plot_group(
        green_sel,
        "Green Group Waveforms (NRSur > 1e-3 → Recovered ≤ 1e-3 in FT, Top 7 by NRSur Mismatch)",
        "#2ca02c",
        "green_group_waveforms_amp_phase",
    )


if __name__ == "__main__":
    main()
