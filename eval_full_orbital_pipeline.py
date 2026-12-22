#!/usr/bin/env python3
"""
Chunked, low-RAM full orbital (inertial l=2, m=2) waveform reconstruction and
GT-replacement ablation across the three trained autoencoders on NRSur7dq4v2
(seed=42 held-out test split, N=10,240):
  1. COOAE_3        -> 5 co-orbital l=2 modes (Re/Im 10ch -> amplitude & phase)
  2. quat_cooae     -> coprecessing quaternion q_copr (4ch, unit S^3)
  3. orbphase_irmae -> orbital phase orbphase (1ch, radians)

Peak RAM stays < 1.5 GB by processing test waveforms in --chunk_size slices.
Outputs saved under --out_dir:
  - full_orbital_eval_data.npz
  - full_orbital_eval_summary.json
  - full_orbital_mismatch_and_ablation.{png,pdf}
  - ablation_amp_phase_breakdown.{png,pdf}
"""
import argparse
import json
import os
import sys
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "7dq4CNN"))

from models_coo import COOAE
from models_dyn import (
    OrbPhaseNarrowIRMAE,
    QuatCNNIRMAE,
    exact_mismatch_torch,
    reconstruct_inertial_22_torch,
)
from utils import coorb_complex_to_reim, coorb_reim_to_complex

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

CONFIG_NAMES = [
    "gt_all",
    "full",
    # Leave-one-out GT replacement (3 models + co-orbital amp/phase split)
    "gt_coo",
    "gt_q",
    "gt_orb",
    "gt_coo_amp",
    "gt_coo_phase",
    # Solo (only 1 predicted, rest GT)
    "only_coo",
    "only_q",
    "only_orb",
    "only_coo_amp",
    "only_coo_phase",
]


def parse_args():
    p = argparse.ArgumentParser(description="Chunked evaluation of COOAE_3 + quat_cooae + orbphase_irmae")
    p.add_argument("--data", type=str, default=os.path.join(REPO_ROOT, "datasets/NRSur7dq4v2_dataset.hdf"))
    p.add_argument("--cooae_pt", type=str, default=os.path.join(REPO_ROOT, "model_weights/cooAE_l2modes_3_best.pt"))
    p.add_argument("--quat_pt", type=str, default=os.path.join(REPO_ROOT, "runs/quat_cooae/quat_cooae_1_best.pt"))
    p.add_argument("--quat_ckpt", type=str, default=os.path.join(REPO_ROOT, "runs/quat_cooae/quat_cooae_1_checkpoint.pt"))
    p.add_argument("--orb_pt", type=str, default=os.path.join(REPO_ROOT, "runs/orbphase_irmae/orbphase_irmae_1_best.pt"))
    p.add_argument("--orb_norm", type=str, default=os.path.join(REPO_ROOT, "runs/orbphase_irmae/orbphase_irmae_1_norm_params.npz"))
    p.add_argument("--orb_ckpt", type=str, default=os.path.join(REPO_ROOT, "runs/orbphase_irmae/orbphase_irmae_1_checkpoint.pt"))
    p.add_argument("--out_dir", type=str, default=os.path.join(REPO_ROOT, "runs/full_orbital_eval"))
    p.add_argument("--chunk_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_test", type=int, default=0, help="Optional cap for quick test (0 = full test split)")
    p.add_argument("--replot_only", action="store_true", help="Re-generate plots from out_dir/full_orbital_eval_data.npz")
    return p.parse_args()


def mm_stats(arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": float(np.min(a)),
        "p10": float(np.percentile(a, 10)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
        "pct_lt_1e7": float(np.mean(a < 1e-7) * 100.0),
        "pct_lt_1e6": float(np.mean(a < 1e-6) * 100.0),
        "pct_lt_1e5": float(np.mean(a < 1e-5) * 100.0),
        "pct_lt_1e4": float(np.mean(a < 1e-4) * 100.0),
    }


def mix_amp_phase(amp_src: np.ndarray, phase_src: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    """Construct complex waveform |amp_src| * (phase_src / |phase_src|) without unwrapping."""
    amp = np.abs(amp_src)
    p_abs = np.abs(phase_src)
    unit_phase = np.where(p_abs > eps, phase_src / np.maximum(p_abs, eps), 1.0 + 0.0j)
    return (amp * unit_phase).astype(np.complex128)


def verify_gwsurrogate_agreement(coorb, orb, q, true_inert, n_check: int = 32):
    try:
        from gwsurrogate.new.precessing_surrogate import rotateWaveform, multiplyQuats
    except Exception as e:
        print(f"gwsurrogate check skipped ({e})")
        return None
    idx = np.linspace(0, coorb.shape[0] - 1, min(n_check, coorb.shape[0]), dtype=int)
    c_t = torch.from_numpy(coorb[idx]).to(torch.complex128)
    o_t = torch.from_numpy(orb[idx]).to(torch.float64)
    q_t = torch.from_numpy(q[idx]).to(torch.float64)
    h_torch = reconstruct_inertial_22_torch(c_t, o_t, q_t).numpy()
    mm_torch = exact_mismatch_torch(torch.from_numpy(h_torch), torch.from_numpy(true_inert[idx])).numpy()

    diffs = []
    for k, b in enumerate(idx):
        phi = orb[b].astype(np.float64)
        q_rot = np.zeros((4, phi.shape[0]), dtype=np.float64)
        q_rot[0] = np.cos(0.5 * phi)
        q_rot[3] = np.sin(0.5 * phi)
        qf = multiplyQuats(q[b].astype(np.float64), q_rot)
        qf = qf / np.maximum(np.linalg.norm(qf, axis=0, keepdims=True), 1e-12)
        h_gws = rotateWaveform(qf, coorb[b].astype(np.complex128))[4]
        mm_diff = exact_mismatch_torch(torch.from_numpy(h_torch[k:k+1]), torch.from_numpy(h_gws[None, :])).item()
        diffs.append(mm_diff)
    max_diff = float(np.max(diffs))
    print(
        f"gwsurrogate parity check (n={len(idx)}): max MM(torch, gws)={max_diff:.3e} | "
        f"max MM(torch, true)={np.max(mm_torch):.3e}",
        flush=True,
    )
    return max_diff


def run_model_batched(model, x_np: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    n = x_np.shape[0]
    outs = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(x_np[i:min(i + batch_size, n)]).to(device=device, dtype=torch.float64)
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def load_models(args, device):
    coo_model = COOAE().to(device=device, dtype=torch.float64)
    coo_model.load_state_dict(torch.load(args.cooae_pt, map_location=device, weights_only=True))
    coo_model.eval()

    q_ck = torch.load(args.quat_ckpt, map_location="cpu", weights_only=False)
    q_args = q_ck.get("args", {})
    quat_model = QuatCNNIRMAE(
        latent_channels=int(q_args.get("latent_channels", 4)),
        lm_layers=int(q_args.get("lm_layers", 4)),
    ).to(device=device, dtype=torch.float64)
    quat_model.load_state_dict(torch.load(args.quat_pt, map_location=device, weights_only=True))
    quat_model.eval()
    del q_ck

    o_ck = torch.load(args.orb_ckpt, map_location="cpu", weights_only=False)
    o_args = o_ck.get("args", {})
    orb_model = OrbPhaseNarrowIRMAE(
        input_dim=2048,
        latent_dim=int(o_args.get("latent_dim", 96)),
        n=int(o_args.get("ae_neurons", 256)),
        lm_layers=int(o_args.get("lm_layers", 4)),
    ).to(device=device, dtype=torch.float64)
    orb_model.load_state_dict(torch.load(args.orb_pt, map_location=device, weights_only=True))
    orb_model.eval()
    del o_ck

    norm_npz = np.load(args.orb_norm)
    mu = norm_npz["mu"].astype(np.float64)[None, :]
    sd = norm_npz["sd"].astype(np.float64)[None, :]

    print(
        f"Loaded models: COOAE_3 (z=500) | quat_cooae (ch={q_args.get('latent_channels', 4)}, l={q_args.get('lm_layers', 4)}) | "
        f"orbphase_irmae (z={o_args.get('latent_dim', 96)}, n={o_args.get('ae_neurons', 256)}, l={o_args.get('lm_layers', 4)})",
        flush=True,
    )
    return coo_model, quat_model, orb_model, mu, sd


def _auto_xmax(mm_dict: dict, keys) -> float:
    mx = max(float(np.max(mm_dict[k])) for k in keys)
    return float(10.0 ** np.ceil(np.log10(max(mx, 1e-4))))


def plot_main_figure(mm_dict: dict, out_dir: str, n_test: int):
    floor = 1e-10
    xmax = max(_auto_xmax(mm_dict, ["full", "gt_coo", "gt_q", "gt_orb"]), 1e-4)
    bins = np.logspace(np.log10(floor), np.log10(xmax), 85)

    c_full = "#111827"
    c_coo = "#ea580c"
    c_q = "#16a34a"
    c_orb = "#2563eb"
    c_amp = "#9333ea"
    c_ph = "#dc2626"

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Full pipeline histogram
    ax = axes[0, 0]
    mm_full = np.clip(mm_dict["full"], floor, xmax)
    st = mm_stats(mm_dict["full"])
    ax.hist(mm_full, bins=bins, color="#1f2937", alpha=0.78, edgecolor="white", lw=0.35)
    ax.axvline(st["median"], color="#059669", ls="--", lw=1.6, label=f"Median: {st['median']:.2e}")
    ax.axvline(st["p95"], color="#d97706", ls="--", lw=1.4, label=f"P95: {st['p95']:.2e}")
    ax.axvline(st["p99"], color="#dc2626", ls="--", lw=1.6, label=f"P99: {st['p99']:.2e}")
    ax.axvline(st["max"], color="#6b7280", ls=":", lw=1.2, label=f"Max: {st['max']:.2e}")
    ax.set_xscale("log")
    ax.set_xlim(1e-9, xmax)
    ax.set_xlabel("Inertial (2,2) Mismatch", fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.set_title(f"A. Full Pipeline Reconstruction (N={n_test:,})\nCOOAE_3 + quat_cooae + orbphase_irmae", fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True, loc="upper left")

    # Panel B: Leave-one-out (replace 1 with GT)
    ax = axes[0, 1]
    loo_specs = [
        ("full", "Full (all 3 pred)", c_full, 2.1, "-"),
        ("gt_coo", "coo -> GT", c_coo, 1.8, "-"),
        ("gt_q", "q_copr -> GT", c_q, 1.8, "-"),
        ("gt_orb", "orbphase -> GT", c_orb, 1.8, "-"),
    ]
    for key, label, col, lw, ls in loo_specs:
        arr = mm_dict[key]
        med = np.median(arr)
        p99 = np.percentile(arr, 99)
        ax.hist(np.clip(arr, floor, xmax), bins=bins, histtype="step", color=col, lw=lw, ls=ls,
                label=f"{label} (med {med:.2e}, p99 {p99:.2e})")
        ax.axvline(max(med, floor), color=col, ls=":", lw=1.0, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(1e-9, xmax)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.34)
    ax.set_xlabel("Inertial (2,2) Mismatch", fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.set_title("B. Leave-One-Out GT Replacement\n(Larger shift left = larger error contribution)", fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=7.9, frameon=True, loc="upper left")

    # Panel C: Isolated single-model error (only 1 pred, rest GT)
    ax = axes[1, 0]
    iso_specs = [
        ("full", "Full (all 3 pred)", c_full, 2.0, "--"),
        ("only_coo", "Only COOAE_3 pred", c_coo, 1.8, "-"),
        ("only_q", "Only quat_cooae pred", c_q, 1.8, "-"),
        ("only_orb", "Only orbphase_irmae pred", c_orb, 1.8, "-"),
    ]
    for key, label, col, lw, ls in iso_specs:
        arr = mm_dict[key]
        med = np.median(arr)
        p99 = np.percentile(arr, 99)
        ax.hist(np.clip(arr, floor, xmax), bins=bins, histtype="step", color=col, lw=lw, ls=ls,
                label=f"{label} (med {med:.2e}, p99 {p99:.2e})")
        ax.axvline(max(med, floor), color=col, ls=":", lw=1.0, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(1e-10, xmax)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.34)
    ax.set_xlabel("Inertial (2,2) Mismatch", fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.set_title("C. Isolated Single-Model Error\n(Other 2 ingredients set to GT)", fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=7.9, frameon=True, loc="upper left")

    # Panel D: CDF comparison including co-orbital amp/phase split
    ax = axes[1, 1]
    cdf_specs = [
        ("full", "Full (all 3 pred)", c_full, 2.2, "-"),
        ("gt_coo", "coo -> GT", c_coo, 1.7, "-"),
        ("gt_coo_amp", "coo amp -> GT", c_amp, 1.5, "--"),
        ("gt_coo_phase", "coo phase -> GT", c_ph, 1.5, "--"),
        ("gt_q", "q_copr -> GT", c_q, 1.7, "-"),
        ("gt_orb", "orbphase -> GT", c_orb, 1.7, "-"),
    ]
    y = np.linspace(0, 1, n_test)
    for key, label, col, lw, ls in cdf_specs:
        s = np.sort(np.clip(mm_dict[key], floor, 1.0))
        ax.semilogx(s, y, color=col, lw=lw, ls=ls, label=f"{label} (med {np.median(mm_dict[key]):.2e})")
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.axhline(0.99, color="gray", ls=":", lw=0.8)
    ax.set_xlim(1e-9, xmax)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Inertial (2,2) Mismatch", fontweight="bold")
    ax.set_ylabel("CDF", fontweight="bold")
    ax.set_title("D. Cumulative Mismatch (with coorb amp/phase split)", fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=7.8, frameon=True, loc="lower right")

    fig.suptitle(
        "Orbital (Inertial 2,2) Reconstruction Mismatch & GT-Replacement Ablation — NRSur7dq4v2 Test Set",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    png_path = os.path.join(out_dir, "full_orbital_mismatch_and_ablation.png")
    pdf_path = os.path.join(out_dir, "full_orbital_mismatch_and_ablation.pdf")
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path}\nSaved: {pdf_path}")


def plot_amp_phase_breakdown(mm_dict: dict, out_dir: str, n_test: int):
    floor = 1e-10
    xmax = max(_auto_xmax(mm_dict, ["full", "gt_coo_amp", "gt_coo_phase", "gt_q", "gt_orb"]), 1e-4)
    bins = np.logspace(np.log10(floor), np.log10(xmax), 85)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    specs_loo = [
        ("full", "Full (all pred)", "#111827", 2.1, "-"),
        ("gt_coo_amp", "coo amp -> GT", "#9333ea", 1.7, "-"),
        ("gt_coo_phase", "coo phase -> GT", "#dc2626", 1.7, "-"),
        ("gt_q", "q_copr -> GT", "#16a34a", 1.7, "-"),
        ("gt_orb", "orbphase -> GT", "#2563eb", 1.7, "-"),
    ]
    ax = axes[0]
    for key, label, col, lw, ls in specs_loo:
        arr = mm_dict[key]
        ax.hist(np.clip(arr, floor, xmax), bins=bins, histtype="step", color=col, lw=lw, ls=ls,
                label=f"{label} (med {np.median(arr):.2e}, p99 {np.percentile(arr, 99):.2e})")
        ax.axvline(max(np.median(arr), floor), color=col, ls=":", lw=1.0, alpha=0.65)
    ax.set_xscale("log")
    ax.set_xlim(1e-9, xmax)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.40)
    ax.set_xlabel("Inertial (2,2) Mismatch", fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.set_title("Leave-One-Out GT Swap (4 ingredients)", fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=7.9, frameon=True, loc="upper left")

    ax = axes[1]
    order = [
        ("full", "Full (all 3 pred)", "#111827"),
        ("gt_coo", "LOO: coo -> GT", "#ea580c"),
        ("gt_coo_phase", "LOO: coo phase -> GT", "#dc2626"),
        ("gt_coo_amp", "LOO: coo amp -> GT", "#9333ea"),
        ("gt_q", "LOO: q_copr -> GT", "#16a34a"),
        ("gt_orb", "LOO: orbphase -> GT", "#2563eb"),
        ("only_coo", "Solo: COOAE_3", "#ea580c"),
        ("only_coo_phase", "Solo: coo phase", "#dc2626"),
        ("only_coo_amp", "Solo: coo amp", "#9333ea"),
        ("only_q", "Solo: quat_cooae", "#16a34a"),
        ("only_orb", "Solo: orbphase_irmae", "#2563eb"),
    ]
    y_pos = np.arange(len(order))[::-1]
    for yp, (key, label, col) in zip(y_pos, order):
        arr = np.clip(mm_dict[key], 1e-16, 1.0)
        p10, p25, med, p75, p99 = np.percentile(arr, [10, 25, 50, 75, 99])
        ax.plot([p10, p99], [yp, yp], color=col, lw=1.3, alpha=0.55)
        ax.plot([p25, p75], [yp, yp], color=col, lw=4.8, alpha=0.85)
        ax.scatter([med], [yp], color="#ffffff", edgecolor=col, s=44, zorder=5, lw=1.6)
        ax.scatter([p99], [yp], color=col, marker="|", s=75, zorder=5, lw=1.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in order], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(1e-10, max(1e-4, xmax / 10.0))
    ax.axvline(np.median(mm_dict["full"]), color="#111827", ls=":", lw=1.0, alpha=0.5)
    ax.set_xlabel("Inertial (2,2) Mismatch (line P10–P99, box P25–P75, dot Median)", fontweight="bold")
    ax.set_title(f"Error Attribution Summary (N={n_test:,})", fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.35)

    plt.tight_layout()
    png_path = os.path.join(out_dir, "ablation_amp_phase_breakdown.png")
    pdf_path = os.path.join(out_dir, "ablation_amp_phase_breakdown.pdf")
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path}\nSaved: {pdf_path}")


def print_and_save_summary(mm_dict, idx_test_sorted, params, extra_arrays, gws_max_diff, args):
    summary = {
        "n_test": int(len(idx_test_sorted)),
        "seed": int(args.seed),
        "gwsurrogate_max_diff": gws_max_diff,
        "metrics": {},
    }
    print("\n" + "=" * 96)
    print(f"{'Configuration':<18s} | {'Median':>10s} | {'Mean':>10s} | {'P95':>10s} | {'P99':>10s} | {'Max':>10s} | {'<1e-6 %':>8s}")
    print("-" * 96)
    for name in CONFIG_NAMES:
        st = mm_stats(mm_dict[name])
        summary["metrics"][name] = st
        print(
            f"{name:<18s} | {st['median']:10.3e} | {st['mean']:10.3e} | {st['p95']:10.3e} | "
            f"{st['p99']:10.3e} | {st['max']:10.3e} | {st['pct_lt_1e6']:7.2f}%"
        )
    print("=" * 96)

    full_med = summary["metrics"]["full"]["median"]
    full_p99 = summary["metrics"]["full"]["p99"]
    print("\nLeave-One-Out Reduction vs Full:")
    for k in ["gt_coo", "gt_coo_phase", "gt_coo_amp", "gt_q", "gt_orb"]:
        m = summary["metrics"][k]["median"]
        p = summary["metrics"][k]["p99"]
        print(
            f"  {k:<14s}: median {(1.0 - m / full_med) * 100:+6.1f}% ({full_med:.2e} -> {m:.2e}) | "
            f"p99 {(1.0 - p / full_p99) * 100:+6.1f}% ({full_p99:.2e} -> {p:.2e})"
        )

    data_npz = os.path.join(args.out_dir, "full_orbital_eval_data.npz")
    np.savez_compressed(data_npz, idx_test=idx_test_sorted, params=params, **mm_dict, **extra_arrays)
    json_path = os.path.join(args.out_dir, "full_orbital_eval_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {data_npz}\nSaved: {json_path}")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.replot_only:
        d = np.load(os.path.join(args.out_dir, "full_orbital_eval_data.npz"))
        mm_dict = {k: d[k] for k in CONFIG_NAMES}
        n_test = len(d["idx_test"])
        plot_main_figure(mm_dict, args.out_dir, n_test)
        plot_amp_phase_breakdown(mm_dict, args.out_dir, n_test)
        return

    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Chunked Full Orbital Eval | device={device} | seed={args.seed} | chunk={args.chunk_size} | bs={args.batch_size} ===", flush=True)

    with h5py.File(args.data, "r") as f:
        n_total = f["Waveforms_coorb"].shape[0]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_total)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)
    idx_test_sorted = np.sort(perm[n_train + n_val:])
    if args.max_test > 0:
        idx_test_sorted = idx_test_sorted[:args.max_test]
    n_test = len(idx_test_sorted)

    coo_model, quat_model, orb_model, mu, sd = load_models(args, device)

    mm_dict = {k: np.empty(n_test, dtype=np.float64) for k in CONFIG_NAMES}
    params = np.empty((n_test, 7), dtype=np.float64)
    orb_l1 = np.empty(n_test, dtype=np.float64)
    q_l1 = np.empty(n_test, dtype=np.float64)
    coo_mode_mm = np.empty((n_test, 5), dtype=np.float64)

    gws_max_diff = None
    t_start = time.time()
    n_chunks = (n_test + args.chunk_size - 1) // args.chunk_size

    with h5py.File(args.data, "r") as f:
        for ci, s in enumerate(range(0, n_test, args.chunk_size), 1):
            e = min(s + args.chunk_size, n_test)
            idx_c = idx_test_sorted[s:e]

            true_coorb = f["Waveforms_coorb"][idx_c].astype(np.complex128)
            true_inert = f["Waveforms"][idx_c].astype(np.complex128)
            true_q = f["Dynamics/q_copr"][idx_c].astype(np.float64)
            true_orb = f["Dynamics/orbphase"][idx_c].astype(np.float64)
            params[s:e] = f["Parameters"][idx_c].astype(np.float64)

            if ci == 1:
                gws_max_diff = verify_gwsurrogate_agreement(true_coorb, true_orb, true_q, true_inert, n_check=32)

            # 1. COOAE_3
            x10 = coorb_complex_to_reim(true_coorb).astype(np.float64)
            pred_10 = run_model_batched(coo_model, x10, args.batch_size, device)
            pred_coorb = coorb_reim_to_complex(pred_10).astype(np.complex128)
            del x10, pred_10

            # 2. quat_cooae
            pred_q = run_model_batched(quat_model, true_q, args.batch_size, device).astype(np.float64)

            # 3. orbphase_irmae
            orb_n = (true_orb - mu) / sd
            pred_orb = (run_model_batched(orb_model, orb_n, max(args.batch_size, 64), device) * sd + mu).astype(np.float64)
            del orb_n

            # Diagnostics per ingredient
            orb_l1[s:e] = np.mean(np.abs(pred_orb - true_orb), axis=1)
            q_l1[s:e] = np.mean(np.abs(pred_q - true_q), axis=(1, 2))
            p_hat = pred_coorb / np.sqrt(np.sum(pred_coorb.real**2 + pred_coorb.imag**2, axis=-1, keepdims=True) + 1e-30)
            t_hat = true_coorb / np.sqrt(np.sum(true_coorb.real**2 + true_coorb.imag**2, axis=-1, keepdims=True) + 1e-30)
            d_pt = p_hat - t_hat
            coo_mode_mm[s:e] = 0.5 * np.sum(d_pt.real**2 + d_pt.imag**2, axis=-1)

            # Amp/phase splits (no unwrapping)
            pred_coo_gt_amp = mix_amp_phase(true_coorb, pred_coorb)
            pred_coo_gt_phase = mix_amp_phase(pred_coorb, true_coorb)

            configs_c = {
                "gt_all":          (true_coorb,        true_orb, true_q),
                "full":            (pred_coorb,        pred_orb, pred_q),
                "gt_coo":          (true_coorb,        pred_orb, pred_q),
                "gt_q":            (pred_coorb,        pred_orb, true_q),
                "gt_orb":          (pred_coorb,        true_orb, pred_q),
                "gt_coo_amp":      (pred_coo_gt_amp,   pred_orb, pred_q),
                "gt_coo_phase":    (pred_coo_gt_phase, pred_orb, pred_q),
                "only_coo":        (pred_coorb,        true_orb, true_q),
                "only_q":          (true_coorb,        true_orb, pred_q),
                "only_orb":        (true_coorb,        pred_orb, true_q),
                "only_coo_amp":    (pred_coo_gt_phase, true_orb, true_q),
                "only_coo_phase":  (pred_coo_gt_amp,   true_orb, true_q),
            }

            with torch.no_grad():
                h_t = torch.from_numpy(true_inert).to(device=device, dtype=torch.complex128)
                for name, (c, o, q) in configs_c.items():
                    h_p = reconstruct_inertial_22_torch(
                        torch.from_numpy(c).to(device=device, dtype=torch.complex128),
                        torch.from_numpy(o).to(device=device, dtype=torch.float64),
                        torch.from_numpy(q).to(device=device, dtype=torch.float64),
                    )
                    mm_dict[name][s:e] = exact_mismatch_torch(h_p, h_t).cpu().numpy()

            del true_coorb, true_inert, true_q, true_orb, pred_coorb, pred_q, pred_orb, pred_coo_gt_amp, pred_coo_gt_phase

            elapsed = time.time() - t_start
            eta = elapsed * (n_chunks - ci) / ci
            if ci == 1 or ci % 4 == 0 or ci == n_chunks:
                print(f"Chunk {ci:2d}/{n_chunks} ({e:5d}/{n_test}) | elapsed={elapsed:5.1f}s | ETA={eta:5.1f}s | chunk_full_med={np.median(mm_dict['full'][s:e]):.2e}", flush=True)

    extra_arrays = {"orb_l1": orb_l1, "q_l1": q_l1, "coo_mode_mm": coo_mode_mm}
    print_and_save_summary(mm_dict, idx_test_sorted, params, extra_arrays, gws_max_diff, args)
    plot_main_figure(mm_dict, args.out_dir, n_test)
    plot_amp_phase_breakdown(mm_dict, args.out_dir, n_test)


if __name__ == "__main__":
    main()
