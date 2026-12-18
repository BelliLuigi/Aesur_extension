#!/usr/bin/env python3
"""
Extract all 5 l=2 modes (m = -2, -1, 0, +1, +2) for the untouched SXS holdout
injection waveforms using the exact t_ref = -4300 M co-orbital frame alignment
from inertial7D/make_sxs_dataset.py.

Run on the target/cluster machine (NOT locally if keeping SXS downloads on the cluster):
    uv run python PE/prepare_sxs_5modes.py

Output (~240 KB):
    PE/data/sxs_5modes.h5
      /Times                    (2048,) float64
      /ModesM                   (5,)    int32   [-2, -1, 0, 1, 2]
      /<SXS_ID>/Modes           (5, 2048) complex128  (frame-aligned -h_{2,m}^{SXS,rot})
      /<SXS_ID>/Parameters      (7,)      float64     ([q, c1x..c2z] at t_ref=-4300 M)
"""

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import quaternionic
import sxs

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(REPO_ROOT, "PE") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "PE"))

from waveforms import load_sxs_test_waveform  # noqa: E402

DEFAULT_TEST_IDXS = (39, 31, 10)  # SXS:BBH:3328, SXS:BBH:3292, SXS:BBH:2153
MODES_M = (-2, -1, 0, 1, 2)
T_REF = -4300.0
TIMES = np.arange(-3996.0, 100.0, 2.0, dtype=np.float64)  # length 2048


def interp_vec3(times: np.ndarray, vecs: np.ndarray, t_query: float) -> np.ndarray:
    t_arr = np.asarray(times, dtype=np.float64)
    v_arr = np.asarray(vecs, dtype=np.float64)
    return np.array(
        [np.interp(t_query, t_arr, v_arr[:, i]) for i in range(3)],
        dtype=np.float64,
    )


def interp_quat(times: np.ndarray, quats, t_query: float) -> quaternionic.QuaternionicArray:
    t_arr = np.asarray(times, dtype=np.float64)
    q_arr = np.asarray(quats, dtype=np.float64)
    idx = int(np.searchsorted(t_arr, t_query))
    if idx <= 0:
        q = q_arr[0].copy()
    elif idx >= len(t_arr):
        q = q_arr[-1].copy()
    else:
        t0, t1 = t_arr[idx - 1], t_arr[idx]
        w = 0.0 if t1 == t0 else (t_query - t0) / (t1 - t0)
        q0, q1 = q_arr[idx - 1], q_arr[idx]
        if np.dot(q0, q1) < 0.0:
            q1 = -q1
        q = (1.0 - w) * q0 + w * q1
    q = q / np.linalg.norm(q)
    return quaternionic.array(q)


def extract_5modes(sxs_id: str, offline: bool = False):
    """Align SXS simulation identically to inertial7D/make_sxs_dataset.py and return all 5 l=2 modes."""
    sim = sxs.load(sxs_id, download=not offline)
    h = sim.h

    t_peak = float(h.max_norm_time())
    t_ref = t_peak + T_REF
    t_relax = float(sim.metadata.get("relaxation_time", np.nan))
    if not np.isfinite(t_relax):
        raise RuntimeError(f"{sxs_id}: non-finite relaxation_time")

    hor = sim.horizons
    tA = np.asarray(hor.A.time, dtype=np.float64)
    tB = np.asarray(hor.B.time, dtype=np.float64)
    mA = float(np.interp(t_ref, tA, np.asarray(hor.A.christodoulou_mass, dtype=np.float64)))
    mB = float(np.interp(t_ref, tB, np.asarray(hor.B.christodoulou_mass, dtype=np.float64)))
    xA = interp_vec3(tA, hor.A.coord_center_inertial, t_ref)
    xB = interp_vec3(tB, hor.B.coord_center_inertial, t_ref)
    chiA_inert = interp_vec3(tA, hor.A.chi_inertial, t_ref)
    chiB_inert = interp_vec3(tB, hor.B.chi_inertial, t_ref)

    if mA >= mB:
        m1, m2, x1, x2, chi1_inert, chi2_inert = mA, mB, xA, xB, chiA_inert, chiB_inert
    else:
        m1, m2, x1, x2, chi1_inert, chi2_inert = mB, mA, xB, xA, chiB_inert, chiA_inert
    q_val = m1 / m2

    # Build constant co-orbital frame rotor R_ref at t_ref (exact make_sxs_dataset.py recipe)
    idx_relax = int(h.index_closest_to(t_relax))
    if h.t[idx_relax] > t_ref and idx_relax > 0:
        idx_relax -= 1
    h_post = h[idx_relax:]

    R_copr = h_post.coprecessing_frame()
    R0 = interp_quat(h_post.t, R_copr, t_ref)
    w_orig = interp_vec3(h_post.t, h_post.angular_velocity, t_ref)
    if float(np.dot(R0.rotate(np.array([0.0, 0.0, 1.0])), w_orig)) < 0.0:
        R0 = R0 * quaternionic.x

    h_at_ref = h_post.interpolate(np.array([t_ref], dtype=np.float64))
    h_ref_rot0 = h_at_ref.rotate(R0)
    phi0_sxs = float(np.angle(h_ref_rot0[0, h_ref_rot0.index(2, 2)].item()))
    dphi = float(np.angle(np.exp(1j * (phi0_sxs - np.pi))))
    gamma = -0.5 * dphi
    R_ref = R0 * quaternionic.array.from_rotation_vector([0.0, 0.0, gamma])

    vec_2to1_rot = np.asarray(R_ref.conj().rotate(x1 - x2), dtype=np.float64)
    if vec_2to1_rot[0] < 0.0:
        R_ref = R_ref * quaternionic.z
        vec_2to1_rot = np.asarray(R_ref.conj().rotate(x1 - x2), dtype=np.float64)
    x_axis_ang_deg = float(np.degrees(np.arctan2(vec_2to1_rot[1], vec_2to1_rot[0])))

    w_rot = np.asarray(R_ref.conj().rotate(w_orig), dtype=np.float64)
    w_angle_deg = float(np.degrees(np.arccos(np.clip(w_rot[2] / np.linalg.norm(w_rot), -1.0, 1.0))))
    h_ref_final = h_at_ref.rotate(R_ref)
    phi22_ref = float(np.angle(-h_ref_final[0, h_ref_final.index(2, 2)].item()))

    # Rotate ALL modes by constant R_ref and extract all 5 l=2 modes with NRSur sign (-h_SXS)
    h_win = h.interpolate(t_peak + TIMES).rotate(R_ref)
    modes = np.stack(
        [-np.asarray(h_win[:, h_win.index(2, m)], dtype=np.complex128) for m in MODES_M],
        axis=0,
    )
    if modes.shape != (5, len(TIMES)) or not np.all(np.isfinite(modes)):
        raise RuntimeError(f"{sxs_id}: invalid l=2 modes shape={modes.shape}")

    chi1 = np.asarray(R_ref.conj().rotate(chi1_inert), dtype=np.float64)
    chi2 = np.asarray(R_ref.conj().rotate(chi2_inert), dtype=np.float64)
    params = np.array([q_val, chi1[0], chi1[1], chi1[2], chi2[0], chi2[1], chi2[2]], dtype=np.float64)
    return modes, params, dict(
        w_angle_deg=w_angle_deg,
        x_axis_angle_deg=x_axis_ang_deg,
        phi22_ref=phi22_ref,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Extract all 5 l=2 modes for SXS holdout test injections."
    )
    parser.add_argument(
        "--sxs-test-idxs",
        nargs="+",
        type=int,
        default=list(DEFAULT_TEST_IDXS),
        help="Holdout test indices into sxs_dataset_prec.h5 (default: 39 31 10).",
    )
    parser.add_argument(
        "--out",
        default="PE/data/sxs_5modes.h5",
        help="Output HDF5 path (default: PE/data/sxs_5modes.h5).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not download missing SXS simulations (use local cache only).",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(out_path, "a") as f:
        if "Times" not in f:
            f.create_dataset("Times", data=TIMES)
        if "ModesM" not in f:
            f.create_dataset("ModesM", data=np.array(MODES_M, dtype=np.int32))

        for test_idx in args.sxs_test_idxs:
            sxs_name, ref_times, ref_params, ref_h22 = load_sxs_test_waveform(test_idx)
            print(f"\n=== Extracting 5 l=2 modes for {sxs_name} (sxs_test_idx={test_idx}) ===")
            modes, params, diag = extract_5modes(sxs_name, offline=args.offline)

            # Verify exact agreement with datasets/sxs_dataset_prec.h5 on (2,2) and 7D params
            h22_aligned = modes[4] * np.exp(-1j * np.angle(modes[4, 0]))
            rel_err_h22 = float(np.linalg.norm(h22_aligned - ref_h22) / np.linalg.norm(ref_h22))
            max_param_err = float(np.max(np.abs(params - ref_params)))
            mode_norms = {m: float(np.linalg.norm(modes[i])) for i, m in enumerate(MODES_M)}
            print(
                f"  Verified vs sxs_dataset_prec.h5: rel_err(h22)={rel_err_h22:.2e}, "
                f"max|d_param|={max_param_err:.2e}"
            )
            print(
                "  Mode L2 norms relative to (2,2): "
                + ", ".join(f"(2,{m:+d})={mode_norms[m]/mode_norms[2]:.3f}" for m in MODES_M)
            )
            if rel_err_h22 > 1e-4 or max_param_err > 1e-4:
                raise RuntimeError(
                    f"{sxs_name} mismatch vs sxs_dataset_prec.h5: "
                    f"rel_err_h22={rel_err_h22:.3e}, max_param_err={max_param_err:.3e}"
                )

            if sxs_name in f:
                del f[sxs_name]
            grp = f.create_group(sxs_name)
            grp.create_dataset("Modes", data=modes)
            grp.create_dataset("Parameters", data=params)
            grp.attrs["sxs_test_idx"] = int(test_idx)
            for k, v in diag.items():
                grp.attrs[k] = float(v)

    print(f"\nSaved 5-mode SXS holdout data to {out_path}")


if __name__ == "__main__":
    main()
