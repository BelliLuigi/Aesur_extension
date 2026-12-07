#!/usr/bin/env python3
"""
Build an HDF5 dataset of clean, frame-aligned BBH (2,2) waveforms from the SXS catalog,
matched to the NRSur7dq4v2 (f_low=0, t_ref=-4300 M) reference epoch and frame convention.

================================================================================
WHY THIS EXISTS: SXS vs NRSur7dq4v2 CONVENTIONS (BEFORE vs FIXED)
================================================================================
The mappers were trained on NRSur7dq4v2 waveforms generated with f_low=0. When
evaluated on the old SXS dataset, aligned-spin waveforms worked (~3e-4), while
precessing waveforms failed (~0.20 median mismatch) — and NRSur7dq4v2 itself
scored the exact same ~0.12–0.20 mismatch on that old dataset. Four mismatches
between raw SXS and NRSur7dq4v2 caused this:

1. REFERENCE EPOCH (t_ref):
   - NRSur7dq4v2 (f_low=0): defines [q, chi1, chi2] at a fixed epoch
     t_ref = t_peak - 4300 M.
   - Before: used SXS metadata `reference_dimensionless_spin1/2`, which are
     recorded at each simulation's arbitrary `reference_time` (median -3779 M,
     10–90% range [-8822, -3424] M). Precessing spins precess heavily between
     those two times (~0.63 median vector error).
   - Fixed: extracts Christodoulou masses and horizon spins chi_inertial(t_ref)
     from `sim.horizons` at the exact epoch t_ref = t_peak - 4300 M (and orders
     BH1 as heavier: m1 >= m2, q = m1/m2 >= 1).

2. 3D COORDINATE FRAME & MODE MIXING:
   - NRSur7dq4v2: defines spins and waveform modes in the co-orbital frame at
     t_ref: +z along orbital angular momentum L_hat(t_ref), +x along the
     separation vector from BH2 to BH1 (x1 - x2), and orbphase(t_ref) = 0.
   - Before: took unrotated SXS inertial-frame spins and unrotated `h[:, (2,2)]`.
     When L_hat is tilted away from +z, the true (2,2) radiation leaks into
     (2,+-1), (2,0), (2,-2) and spin components are in the wrong axes.
   - Fixed: builds the constant frame-alignment rotor R_ref at t_ref from the
     post-relaxation coprecessing frame, aligns +z' with +omega(t_ref), aligns
     +x' with (x1 - x2), rotates ALL (l, m) waveform modes via Wigner D-matrices
     before extracting (2,2), and rotates both spin vectors by R_ref.conj().

3. POLARIZATION SIGN & THE 90-DEGREE / 180-DEGREE AMBIGUITIES:
   - NRSur7dq4v2 vs SXS sign: NRSur7dq4v2's (2,2) mode has the OPPOSITE overall
     sign to SXS `Strain_N2` (h_NRSur = -h_SXS), so at orbphase=0:
       arg(h_22^{NRSur}(t_ref)) = 0   <==>   arg(h_22^{SXS}(t_ref)) = pi.
     Rotating SXS so raw arg(h_22^{SXS}(t_ref)) = 0 instead of pi leaves +x'
     pointing along +-y' (a 90-deg spin rotation), causing ~4e-3 residual error.
   - m=2 pi-ambiguity: rotating by gamma or gamma + pi around z' leaves
     h_22 (m=2) unchanged, but flips (chi_x, chi_y) -> (-chi_x, -chi_y).
   - Fixed: rotates around z' so arg(h_22^{SXS,rot}(t_ref)) = pi, breaks the
     gamma vs gamma+pi ambiguity by requiring (x1 - x2)_rot[0] > 0 (+x'),
     and stores `-h_22^{SXS,rot}` so arg(wf_22(t_ref)) = 0.0 matches NRSur7dq4v2.

4. JUNK RADIATION:
   - Before: only checked `h.t[0] <= t_peak - 3996 M`, ignoring `relaxation_time`.
     61% (1,155 / 1,889) of waveforms started inside initial junk radiation.
   - Fixed: requires `relaxation_time <= t_peak + t_ref` (-4300 M), keeping only
     simulations whose startup junk has radiated away before both t_ref and
     the [-3996, +98] M waveform window (~635 simulations).
================================================================================

Output HDF5 schema (compatible with NRSur7dq4v2 training/eval/finetuning scripts):
  - Waveforms:      (N, 2048) complex128, frame-aligned -(2,2) mode on [-3996, 98] M
  - Parameters:     (N, 7)    float32,    [q, chi1_x, chi1_y, chi1_z, chi2_x, chi2_y, chi2_z] at t_ref
  - Names:          (N,)      UTF-8 str,  SXS simulation IDs (e.g. "SXS:BBH:1129")
  - Eccentricity:   (N,)      float32,    reference_eccentricity
  - RelaxationTime: (N,)      float32,    relaxation_time - t_peak (<= t_ref)
  - WAngleDeg:      (N,)      float32,    angle(omega_rot(t_ref), +z) in degrees
  - XAxisAngleDeg:  (N,)      float32,    azimuthal angle of rotated (x1 - x2) from +x in degrees
  - Phi22Ref:       (N,)      float32,    arg(-h_22^{SXS,rot}(t_ref)) in radians (target 0.0)
  - Times:          (2048,)   float64,    time grid relative to peak norm
"""
import argparse
import os

import h5py
import numpy as np
import quaternionic
import sxs


LENGTH = 2048
DT = 2.0
TIMES = np.arange(-3996.0, 100.0, DT)  # length 2048, t=0 at index 1998
DEFAULT_T_REF = -4300.0


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build frame-aligned, junk-free SXS BBH dataset matched to NRSur7dq4v2 "
            "(t_ref=-4300 M, 1 <= q <= 4, |chi| < 0.8)."
        )
    )
    parser.add_argument(
        "--output",
        type=str,
        default="datasets/sxs_waveforms_aligned.h5",
        help="Output HDF5 path (default: datasets/sxs_waveforms_aligned.h5)",
    )
    parser.add_argument("--q_min", type=float, default=1.0, help="Minimum mass ratio (default: 1.0)")
    parser.add_argument("--q_max", type=float, default=4.0, help="Maximum mass ratio (default: 4.0)")
    parser.add_argument("--chi_max", type=float, default=0.8, help="Strict upper bound on |chi1|, |chi2| (default: 0.8)")
    parser.add_argument("--max_ecc", type=float, default=1e-3, help="Max reference_eccentricity_bound (default: 1e-3)")
    parser.add_argument(
        "--min_chi_perp",
        type=float,
        default=1e-3,
        help="Threshold on (chi1_perp + chi2_perp) separating precessing vs non-precessing (default: 1e-3)",
    )
    parser.add_argument(
        "--spin_type",
        type=str,
        choices=["precessing", "nonprecessing", "both"],
        default="both",
        help="Which spin configurations to keep: precessing, nonprecessing, or both (default: both)",
    )
    parser.add_argument(
        "--t_ref",
        type=float,
        default=DEFAULT_T_REF,
        help="Reference epoch relative to t_peak in M (default: -4300.0, matching NRSur7dq4v2 f_low=0)",
    )
    parser.add_argument(
        "--target_phi22_ref",
        type=float,
        default=0.0,
        help="Target arg(h_22) at t_ref in radians (default: 0.0, matching NRSur7dq4v2)",
    )
    parser.add_argument(
        "--max_w_angle_deg",
        type=float,
        default=5.0,
        help="Maximum allowed angle (deg) between rotated angular velocity at t_ref and +z (default: 5.0)",
    )
    parser.add_argument(
        "--max_phi_err",
        type=float,
        default=1e-2,
        help="Maximum allowed |arg h_22(t_ref) - target_phi22_ref| in rad (default: 1e-2)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not download missing SXS files (use local cache only)",
    )
    parser.add_argument(
        "--max_sims",
        type=int,
        default=None,
        help="Optional cap on number of simulations to download/process",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only query and filter the SXS catalog and print counts without downloading waveforms",
    )
    return parser.parse_args()


def interp_vec3(times: np.ndarray, vecs: np.ndarray, t_query: float) -> np.ndarray:
    """Linearly interpolate an (N, 3) time series at scalar t_query."""
    t_arr = np.asarray(times, dtype=np.float64)
    v_arr = np.asarray(vecs, dtype=np.float64)
    return np.array(
        [
            np.interp(t_query, t_arr, v_arr[:, 0]),
            np.interp(t_query, t_arr, v_arr[:, 1]),
            np.interp(t_query, t_arr, v_arr[:, 2]),
        ],
        dtype=np.float64,
    )


def interp_quat(times: np.ndarray, quats: quaternionic.QuaternionicArray, t_query: float) -> quaternionic.QuaternionicArray:
    """Sign-continuous normalized linear interpolation (NLERP) of a unit quaternion time series at t_query.

    Quaternions q and -q represent the same 3D rotation; flipping q1 when dot(q0, q1) < 0
    ensures we interpolate along the shortest arc rather than passing near zero.
    """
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
        q0 = q_arr[idx - 1]
        q1 = q_arr[idx]
        if np.dot(q0, q1) < 0.0:
            q1 = -q1
        q = (1.0 - w) * q0 + w * q1
    q = q / np.linalg.norm(q)
    return quaternionic.array(q)


def filter_catalog(args):
    """Filter the SXS catalog dataframe to NRSur7dq4v2-domain BBH candidates."""
    df = sxs.load("dataframe", download=not args.offline)
    df_bbh = df.BBH.IMR.undeprecated

    q = df_bbh["reference_mass_ratio"]
    ecc = df_bbh["reference_eccentricity_bound"]
    chi_perp_sum = df_bbh["reference_chi1_perp"] + df_bbh["reference_chi2_perp"]
    chi1_mag = df_bbh["reference_chi1_mag"]
    chi2_mag = df_bbh["reference_chi2_mag"]
    t_relax = df_bbh["relaxation_time"]
    t_common = df_bbh["common_horizon_time"]

    # Safe catalog-level pre-filter: t_peak is typically ~10-30 M after common_horizon_time,
    # so keeping (common_horizon_time + 100 M) - relaxation_time >= |t_ref| avoids downloading
    # ~1,300 simulations that cannot possibly be relaxed by t_peak + t_ref. Exact check runs below.
    min_span = max(abs(args.t_ref), abs(float(TIMES[0]))) - 100.0
    span_ok = np.isfinite(t_relax) & (
        (~np.isfinite(t_common)) | ((t_common - t_relax) >= min_span)
    )

    base_mask = (
        np.isfinite(q)
        & (q >= args.q_min)
        & (q <= args.q_max)
        & np.isfinite(ecc)
        & (ecc < args.max_ecc)
        & np.isfinite(chi_perp_sum)
        & np.isfinite(chi1_mag)
        & (chi1_mag < args.chi_max)
        & np.isfinite(chi2_mag)
        & (chi2_mag < args.chi_max)
        & span_ok
    )
    is_prec = chi_perp_sum >= args.min_chi_perp
    n_precessing = int((base_mask & is_prec).sum())
    n_nonprecessing = int((base_mask & ~is_prec).sum())

    if args.spin_type == "precessing":
        mask = base_mask & is_prec
    elif args.spin_type == "nonprecessing":
        mask = base_mask & ~is_prec
    else:
        mask = base_mask

    filtered = df_bbh[mask].copy()
    return filtered, n_precessing, n_nonprecessing


def extract_waveform_and_params(sxs_id: str, row, args):
    """Load one SXS simulation, align it to NRSur7dq4v2's frame at t_ref, and return (wf_22, params, ...)."""
    sim = sxs.load(sxs_id, download=not args.offline)
    h = sim.h

    # Peak waveform norm defines t = 0 in both SXS and NRSur7dq4v2.
    t_peak = float(h.max_norm_time())
    t_ref = t_peak + float(args.t_ref)        # Default: t_peak - 4300 M (NRSur7dq4v2 f_low=0 epoch)
    t_win_start = t_peak + float(TIMES[0])    # -3996 M
    t_win_end = t_peak + float(TIMES[-1])     # +98 M

    # 1. Junk-radiation & waveform time-coverage checks
    # Before: only h.t[0] <= t_win_start was checked, letting 61% of runs start in junk radiation.
    # Now: require relaxation_time <= t_ref so both the frame-reference epoch and [-3996, +98] M are clean.
    t_relax = float(row["relaxation_time"])
    if not np.isfinite(t_relax):
        t_relax = float(sim.metadata.get("relaxation_time", np.nan))
    if not np.isfinite(t_relax):
        return None, "non-finite relaxation_time"
    if t_relax > t_ref:
        return None, f"junk radiation: relaxation_time - t_peak = {t_relax - t_peak:.1f} > {args.t_ref:.1f}"
    if t_relax > t_win_start:
        return None, f"junk radiation in window: relaxation_time - t_peak = {t_relax - t_peak:.1f} > {TIMES[0]:.1f}"
    if h.t[0] > min(t_ref, t_win_start) or h.t[-1] < t_win_end:
        return None, (
            f"waveform too short: [{h.t[0] - t_peak:.1f}, {h.t[-1] - t_peak:.1f}] "
            f"vs [{min(args.t_ref, float(TIMES[0])):.1f}, {float(TIMES[-1]):.1f}]"
        )

    # 2. Load horizons and extract masses, positions, and inertial spins at t_ref
    # Before: used catalog `reference_dimensionless_spin1/2` (at arbitrary reference_time, in raw box frame).
    # Now: evaluate apparent horizons at the exact model reference epoch t_ref = t_peak - 4300 M.
    hor = sim.horizons
    if hor is None or hor.A is None or hor.B is None:
        return None, "missing Horizons A/B data"

    tA = np.asarray(hor.A.time, dtype=np.float64)
    tB = np.asarray(hor.B.time, dtype=np.float64)
    if tA[0] > t_ref or tA[-1] < t_ref or tB[0] > t_ref or tB[-1] < t_ref:
        return None, (
            f"horizons do not cover t_ref={args.t_ref:.1f}: "
            f"A=[{tA[0] - t_peak:.1f}, {tA[-1] - t_peak:.1f}], "
            f"B=[{tB[0] - t_peak:.1f}, {tB[-1] - t_peak:.1f}]"
        )

    mA = float(np.interp(t_ref, tA, np.asarray(hor.A.christodoulou_mass, dtype=np.float64)))
    mB = float(np.interp(t_ref, tB, np.asarray(hor.B.christodoulou_mass, dtype=np.float64)))
    xA = interp_vec3(tA, hor.A.coord_center_inertial, t_ref)
    xB = interp_vec3(tB, hor.B.coord_center_inertial, t_ref)
    chiA_inert = interp_vec3(tA, hor.A.chi_inertial, t_ref)
    chiB_inert = interp_vec3(tB, hor.B.chi_inertial, t_ref)

    if not (
        np.isfinite(mA) and np.isfinite(mB) and mA > 0 and mB > 0
        and np.all(np.isfinite(xA)) and np.all(np.isfinite(xB))
        and np.all(np.isfinite(chiA_inert)) and np.all(np.isfinite(chiB_inert))
    ):
        return None, "non-finite horizon quantities at t_ref"

    # Enforce NRSur7dq4v2 ordering: BH 1 is heavier (m1 >= m2, q = m1/m2 >= 1)
    if mA >= mB:
        m1, m2 = mA, mB
        x1, x2 = xA, xB
        chi1_inert, chi2_inert = chiA_inert, chiB_inert
    else:
        m1, m2 = mB, mA
        x1, x2 = xB, xA
        chi1_inert, chi2_inert = chiB_inert, chiA_inert

    q_val = m1 / m2
    if q_val < args.q_min - 1e-3 or q_val > args.q_max + 1e-3:
        return None, f"q(t_ref)={q_val:.4f} outside [{args.q_min}, {args.q_max}]"
    if np.linalg.norm(chi1_inert) >= args.chi_max or np.linalg.norm(chi2_inert) >= args.chi_max:
        return None, (
            f"spin mag at t_ref >= {args.chi_max}: "
            f"|chi1|={np.linalg.norm(chi1_inert):.4f}, |chi2|={np.linalg.norm(chi2_inert):.4f}"
        )

    # 3. Build the NRSur7dq4v2 reference frame rotor R_ref at t_ref from post-relaxation waveform.
    # Slice to post-relaxation times so initial junk radiation cannot corrupt dominant_eigenvector_LL.
    idx_relax = int(h.index_closest_to(t_relax))
    if h.t[idx_relax] > t_ref and idx_relax > 0:
        idx_relax -= 1
    h_post = h[idx_relax:]

    # In sxs.WaveformModes, `h.rotate(R)` performs a passive basis rotation where a vector v in the
    # original frame transforms to `R.conj().rotate(v)` in the new frame, and `R.rotate([0,0,1])`
    # gives the new +z' axis in the original frame.
    R_copr = h_post.coprecessing_frame()
    R0 = interp_quat(h_post.t, R_copr, t_ref)
    w_orig = interp_vec3(h_post.t, h_post.angular_velocity, t_ref)
    w_norm = float(np.linalg.norm(w_orig))
    if not np.isfinite(w_norm) or w_norm <= 0.0:
        return None, "invalid angular velocity at t_ref"

    # The eigenvector of <L^a L^b> has a +-z sign ambiguity; flip by 180 deg about x if it opposes +omega.
    if float(np.dot(R0.rotate(np.array([0.0, 0.0, 1.0])), w_orig)) < 0.0:
        R0 = R0 * quaternionic.x

    # Rotate about z' so arg(-h_22^{SXS,rot}(t_ref)) == target_phi22_ref (0.0 rad).
    # Why pi + target: SXS Strain_N2 and NRSur7dq4v2 have opposite overall polarization sign
    # (h_NRSur = -h_SXS). Under a passive z'-rotation by gamma, h_22 transforms as exp(+2i * gamma) * h_22,
    # so gamma = -0.5 * (phi0_sxs - pi) sets arg(h_22^{SXS}) = pi (and arg(-h_22^{SXS}) = 0).
    h_at_ref = h_post.interpolate(np.array([t_ref], dtype=np.float64))
    h_ref_rot0 = h_at_ref.rotate(R0)
    phi0_sxs = float(np.angle(h_ref_rot0[0, h_ref_rot0.index(2, 2)].item()))
    target_sxs_phi22 = np.pi + float(args.target_phi22_ref)
    dphi = float(np.angle(np.exp(1j * (phi0_sxs - target_sxs_phi22))))
    gamma = -0.5 * dphi
    Rz = quaternionic.array.from_rotation_vector([0.0, 0.0, gamma])
    R_ref = R0 * Rz

    # Resolve the m=2 pi-ambiguity (gamma vs gamma + pi):
    # Adding pi around z' leaves h_22 unchanged (exp(2i * pi) = 1), but flips in-plane spins by -1.
    # In NRSur7dq4v2 at t_ref (orbphase=0), BH1 (heavier) lies on +x' relative to BH2 (x1 - x2 along +x').
    vec_2to1_rot = np.asarray(R_ref.conj().rotate(x1 - x2), dtype=np.float64)
    if vec_2to1_rot[0] < 0.0:
        R_ref = R_ref * quaternionic.z
        vec_2to1_rot = np.asarray(R_ref.conj().rotate(x1 - x2), dtype=np.float64)
    x_axis_ang_deg = float(np.degrees(np.arctan2(vec_2to1_rot[1], vec_2to1_rot[0])))

    # 4. Sanity checks on the aligned frame at t_ref:
    # Confirm +z' aligns with omega(t_ref) (typically < 1 deg) and arg(-h_22(t_ref)) ~ 0.
    w_rot = np.asarray(R_ref.conj().rotate(w_orig), dtype=np.float64)
    w_angle_deg = float(np.degrees(np.arccos(np.clip(w_rot[2] / np.linalg.norm(w_rot), -1.0, 1.0))))
    h_ref_final = h_at_ref.rotate(R_ref)
    phi22_ref = float(np.angle(-h_ref_final[0, h_ref_final.index(2, 2)].item()))
    phi_err = abs(float(np.angle(np.exp(1j * (phi22_ref - args.target_phi22_ref)))))

    if w_angle_deg > args.max_w_angle_deg:
        return None, f"frame check failed: angle(w_rot, +z) = {w_angle_deg:.2f} deg > {args.max_w_angle_deg}"
    if phi_err > args.max_phi_err:
        return None, f"frame check failed: |arg(-h22_sxs(t_ref)) - target| = {phi_err:.3e} > {args.max_phi_err}"

    # 5. Rotate all (l, m) modes by the constant rotor R_ref and extract -(2,2) on the target grid.
    # Constant rotation commutes with time interpolation; rotating all modes recovers power that
    # leaked into m != 2 in the tilted SXS box, and the minus sign matches NRSur7dq4v2.
    h_win = h.interpolate(t_peak + TIMES).rotate(R_ref)
    wf_22 = -np.asarray(h_win[:, h_win.index(2, 2)], dtype=np.complex128)
    if wf_22.shape != (LENGTH,) or not np.all(np.isfinite(wf_22)):
        return None, "invalid or non-finite rotated (2,2) waveform"

    # 6. Rotate horizon spins into the exact same co-orbital frame at t_ref.
    chi1 = np.asarray(R_ref.conj().rotate(chi1_inert), dtype=np.float64)
    chi2 = np.asarray(R_ref.conj().rotate(chi2_inert), dtype=np.float64)
    if not (np.all(np.isfinite(chi1)) and np.all(np.isfinite(chi2))):
        return None, "non-finite rotated spins"

    params = np.array([q_val, chi1[0], chi1[1], chi1[2], chi2[0], chi2[1], chi2[2]], dtype=np.float32)
    ecc_val = np.float32(row["reference_eccentricity"])
    rel_t_relax = np.float32(t_relax - t_peak)
    return (
        wf_22,
        params,
        ecc_val,
        rel_t_relax,
        np.float32(w_angle_deg),
        np.float32(x_axis_ang_deg),
        np.float32(phi22_ref),
    ), None


def main():
    args = parse_args()
    filtered, n_precessing, n_nonprecessing = filter_catalog(args)
    print(
        f"SXS catalog candidates (q in [{args.q_min}, {args.q_max}], ecc < {args.max_ecc}, "
        f"|chi| < {args.chi_max}, pre-filtered for t_ref={args.t_ref:.0f} M): "
        f"precessing={n_precessing}, non-precessing={n_nonprecessing}, total={n_precessing + n_nonprecessing}"
    )
    if args.max_sims is not None:
        filtered = filtered.iloc[: args.max_sims]

    print(f"Selected ({args.spin_type}): {len(filtered)} SXS simulations.")
    if args.dry_run or len(filtered) == 0:
        if len(filtered) > 0:
            print("Sample IDs:", list(filtered.index[:10]))
        return

    waveforms, params_list, names, eccs = [], [], [], []
    relax_times, w_angles, x_angles, phi22_refs = [], [], [], []
    skipped = []
    partial_path = args.output + ".partial.h5"

    if os.path.exists(partial_path):
        with h5py.File(partial_path, "r") as pf:
            waveforms = list(pf["Waveforms"][:])
            params_list = list(pf["Parameters"][:])
            names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in pf["Names"][:]]
            eccs = list(pf["Eccentricity"][:])
            relax_times = list(pf["RelaxationTime"][:]) if "RelaxationTime" in pf else [np.nan] * len(names)
            w_angles = list(pf["WAngleDeg"][:]) if "WAngleDeg" in pf else [np.nan] * len(names)
            x_angles = list(pf["XAxisAngleDeg"][:]) if "XAxisAngleDeg" in pf else [np.nan] * len(names)
            phi22_refs = list(pf["Phi22Ref"][:]) if "Phi22Ref" in pf else [np.nan] * len(names)
        print(f"Resuming from {partial_path}: {len(names)} simulations already processed.")

    done_set = set(names)

    def save_partial():
        if not waveforms:
            return
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        tmp_partial = partial_path + ".tmp"
        with h5py.File(tmp_partial, "w", libver="latest") as pf:
            pf.create_dataset("Waveforms", data=np.stack(waveforms), dtype=np.complex128)
            pf.create_dataset("Parameters", data=np.stack(params_list), dtype=np.float32)
            pf.create_dataset("Names", data=np.array(names, dtype=h5py.string_dtype(encoding="utf-8")))
            pf.create_dataset("Eccentricity", data=np.array(eccs, dtype=np.float32))
            pf.create_dataset("RelaxationTime", data=np.array(relax_times, dtype=np.float32))
            pf.create_dataset("WAngleDeg", data=np.array(w_angles, dtype=np.float32))
            pf.create_dataset("XAxisAngleDeg", data=np.array(x_angles, dtype=np.float32))
            pf.create_dataset("Phi22Ref", data=np.array(phi22_refs, dtype=np.float32))
        os.replace(tmp_partial, partial_path)

    try:
        for idx, (sxs_id, row) in enumerate(filtered.iterrows(), start=1):
            if sxs_id in done_set:
                continue
            try:
                res, reason = extract_waveform_and_params(sxs_id, row, args)
                if res is None:
                    skipped.append((sxs_id, reason))
                    print(f"[{idx}/{len(filtered)}] Skip {sxs_id}: {reason}")
                    continue
                wf_22, params, ecc_val, rel_t_relax, w_ang, x_ang, phi22_ref = res
                waveforms.append(wf_22)
                params_list.append(params)
                names.append(sxs_id)
                eccs.append(ecc_val)
                relax_times.append(rel_t_relax)
                w_angles.append(w_ang)
                x_angles.append(x_ang)
                phi22_refs.append(phi22_ref)
                done_set.add(sxs_id)
                print(
                    f"[{idx}/{len(filtered)}] Added {sxs_id} "
                    f"(q={params[0]:.3f}, t_relax={rel_t_relax:.0f}M, "
                    f"w_ang={w_ang:.2f}deg, x_ang={x_ang:+.1f}deg, phi22={phi22_ref:+.2e})"
                )
                if len(waveforms) % 50 == 0:
                    save_partial()
            except Exception as exc:
                skipped.append((sxs_id, str(exc)))
                print(f"[{idx}/{len(filtered)}] Error {sxs_id}: {exc}")
    except KeyboardInterrupt:
        save_partial()
        print(f"\nInterrupted. Saved {len(waveforms)} waveforms to {partial_path}; re-run to resume.")
        return

    if not waveforms:
        print("No valid waveforms collected; nothing written.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp_output = args.output + ".tmp"
    with h5py.File(tmp_output, "w", libver="latest") as f:
        f.create_dataset("Waveforms", data=np.stack(waveforms), dtype=np.complex128)
        f.create_dataset("Parameters", data=np.stack(params_list), dtype=np.float32)
        f.create_dataset("Names", data=np.array(names, dtype=h5py.string_dtype(encoding="utf-8")))
        f.create_dataset("Eccentricity", data=np.array(eccs, dtype=np.float32))
        f.create_dataset("RelaxationTime", data=np.array(relax_times, dtype=np.float32))
        f.create_dataset("WAngleDeg", data=np.array(w_angles, dtype=np.float32))
        f.create_dataset("XAxisAngleDeg", data=np.array(x_angles, dtype=np.float32))
        f.create_dataset("Phi22Ref", data=np.array(phi22_refs, dtype=np.float32))
        f.create_dataset("Times", data=TIMES, dtype=np.float64)
        f.attrs["q_range"] = [args.q_min, args.q_max]
        f.attrs["chi_max"] = args.chi_max
        f.attrs["max_ecc"] = args.max_ecc
        f.attrs["min_chi_perp"] = args.min_chi_perp
        f.attrs["spin_type"] = args.spin_type
        f.attrs["t_ref"] = args.t_ref
        f.attrs["target_phi22_ref"] = args.target_phi22_ref
        f.attrs["frame_aligned"] = True
    os.replace(tmp_output, args.output)
    if os.path.exists(partial_path):
        os.remove(partial_path) 

    print(f"Saved {len(waveforms)} waveforms to {args.output} (skipped {len(skipped)}).")


if __name__ == "__main__":
    main()
