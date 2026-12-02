#!/usr/bin/env python3
"""
Build an HDF5 dataset of non-eccentric, precessing BBH (2,2) waveforms from the SXS catalog.

Selection criteria (defaults):
  - Binary Black Hole (BHBH), IMR (finite eccentricity & remnant mass), not deprecated
  - Mass ratio q = m1/m2 in [1.0, 4.0]
  - Non-eccentric: reference_eccentricity_bound < 1e-3
  - Precessing: (reference_chi1_perp + reference_chi2_perp) >= 1e-3
  - Spin magnitudes: |chi1| < 0.8 and |chi2| < 0.8 (no other spin vector restrictions)

Output HDF5 schema (compatible with NRSur7dq4v2 training/eval scripts):
  - Waveforms:    (N, 2048) complex128, (2, 2) mode on times = np.arange(-3996, 100, 2.0)
  - Parameters:   (N, 7)    float32,    [q, chi1_x, chi1_y, chi1_z, chi2_x, chi2_y, chi2_z]
  - Names:        (N,)      UTF-8 str,  SXS simulation IDs (e.g. "SXS:BBH:0001")
  - Eccentricity: (N,)      float32,    reference_eccentricity
  - Times:        (2048,)   float64,    time grid relative to peak norm
"""
import argparse
import os
import numpy as np
import h5py
import sxs


LENGTH = 2048
DT = 2.0
TIMES = np.arange(-3996.0, 100.0, DT)  # length 2048, t=0 at index 1998


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build SXS precessing, non-eccentric BBH dataset (1 <= q <= 4, |chi| < 0.8)."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="datasets/sxs_waveforms.h5",
        help="Output HDF5 path (default: datasets/sxs_waveforms.h5)",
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


def filter_catalog(args):
    df = sxs.load("dataframe")
    df_bbh = df.BBH.IMR.undeprecated

    q = df_bbh["reference_mass_ratio"]
    ecc = df_bbh["reference_eccentricity_bound"]
    chi_perp_sum = df_bbh["reference_chi1_perp"] + df_bbh["reference_chi2_perp"]
    chi1_mag = df_bbh["reference_chi1_mag"]
    chi2_mag = df_bbh["reference_chi2_mag"]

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


def extract_waveform_and_params(sxs_id: str, row):
    sim = sxs.load(sxs_id)
    h = sim.h

    t_peak = float(h.max_norm_time())
    t_rel = h.t - t_peak
    if t_rel[0] > TIMES[0] or t_rel[-1] < TIMES[-1]:
        return None, f"too short: [{t_rel[0]:.1f}, {t_rel[-1]:.1f}] vs [{TIMES[0]:.1f}, {TIMES[-1]:.1f}]"

    h_interp = h.interpolate(t_peak + TIMES)
    wf_22 = np.asarray(h_interp[:, h_interp.index(2, 2)], dtype=np.complex128)
    if wf_22.shape != (LENGTH,) or not np.all(np.isfinite(wf_22)):
        return None, "invalid or non-finite (2,2) waveform"

    q_val = float(row["reference_mass_ratio"])
    s1 = np.asarray(row["reference_dimensionless_spin1"], dtype=np.float32)
    s2 = np.asarray(row["reference_dimensionless_spin2"], dtype=np.float32)
    if s1.shape != (3,) or s2.shape != (3,) or not (np.all(np.isfinite(s1)) and np.all(np.isfinite(s2))):
        return None, "invalid spin vector in metadata"

    params = np.array([q_val, s1[0], s1[1], s1[2], s2[0], s2[1], s2[2]], dtype=np.float32)
    ecc_val = np.float32(row["reference_eccentricity"])
    return (wf_22, params, ecc_val), None


def main():
    args = parse_args()
    filtered, n_precessing, n_nonprecessing = filter_catalog(args)
    print(
        f"SXS matches (q in [{args.q_min}, {args.q_max}], ecc < {args.max_ecc}, |chi| < {args.chi_max}): "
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
    skipped = []
    partial_path = args.output + ".partial.h5"

    if os.path.exists(partial_path):
        with h5py.File(partial_path, "r") as pf:
            waveforms = list(pf["Waveforms"][:])
            params_list = list(pf["Parameters"][:])
            names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in pf["Names"][:]]
            eccs = list(pf["Eccentricity"][:])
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
        os.replace(tmp_partial, partial_path)

    try:
        for idx, (sxs_id, row) in enumerate(filtered.iterrows(), start=1):
            if sxs_id in done_set:
                continue
            try:
                res, reason = extract_waveform_and_params(sxs_id, row)
                if res is None:
                    skipped.append((sxs_id, reason))
                    print(f"[{idx}/{len(filtered)}] Skip {sxs_id}: {reason}")
                    continue
                wf_22, params, ecc_val = res
                waveforms.append(wf_22)
                params_list.append(params)
                names.append(sxs_id)
                eccs.append(ecc_val)
                done_set.add(sxs_id)
                print(f"[{idx}/{len(filtered)}] Added {sxs_id} (q={params[0]:.3f})")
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
        f.create_dataset("Times", data=TIMES, dtype=np.float64)
        f.attrs["q_range"] = [args.q_min, args.q_max]
        f.attrs["chi_max"] = args.chi_max
        f.attrs["max_ecc"] = args.max_ecc
        f.attrs["min_chi_perp"] = args.min_chi_perp
        f.attrs["spin_type"] = args.spin_type
    os.replace(tmp_output, args.output)
    if os.path.exists(partial_path):
        os.remove(partial_path)

    print(f"Saved {len(waveforms)} waveforms to {args.output} (skipped {len(skipped)}).")


if __name__ == "__main__":
    main()
