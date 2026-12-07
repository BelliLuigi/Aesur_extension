#!/usr/bin/env python3
"""
Generate a precessing BBH waveform dataset from NRSur7dq4v2 in parallel, storing
both inertial-frame (2, 2) waveforms and exact co-orbital l=2 modes + frame dynamics.

================================================================================
HOW THE DATASET IS GENERATED AND WHY (DESIGN RATIONALE)
================================================================================
1. TIME GRID & REFERENCE EPOCH:
   - NRSur7dq4v2 with f_low=0 defines [q, chiA0, chiB0] at t_ref = t_peak - 4300 M
     in the co-orbital frame (+z along L_hat, +x along BH2->BH1, orbphase(t_ref)=0).
   - Waveforms and dynamics are evaluated on a uniform 2048-point grid:
       Times = [-3996, -3994, ..., +98] M  (dt = 2 M, merger peak t=0 at idx 1998).
     Because t_start = -3996 M is 304 M after t_ref, orbphase(t_start) ~ 5 rad and
     q_copr(t_start) has already evolved slightly away from [1, 0, 0, 0].

2. 7D PARAMETER SAMPLING (OR EXACT REUSE VIA --params_from):
   - Mass ratio q in [1, 4]: 1D scrambled Sobol sequence (low-discrepancy coverage).
   - 3D spins chiA0, chiB0 with |chi| <= 0.8: Optimal-Transport (OT) uniform ball
     sampling (Beta(0.5, 0.5) -> cube-to-ball map -> iterative 1D quantile
     matching + norm projection). Plain uniform-in-volume ball sampling puts very
     few points near the spin extremes (+/-0.8 along each axis); OT ball sampling
     flattens the 1D marginals across [-0.78, +0.78] while keeping |chi| <= 0.8.
   - --params_from <old.hdf>: reuses the exact Parameters (N, 7) array in the same
     row order so existing train/val/test splits (seed=42), trained models, and
     saved latent/mapper alignments remain 100% compatible with zero data leakage.

3. DIRECT CO-ORBITAL EXTRACTION (NO BACK-ROTATION OF INTERPOLATED INERTIAL MODES):
   - Standard `sur(...)` evaluates smooth co-orbital modes on NRSur7dq4v2's native
     sparse grid `t_coorb`, rotates them to fast-oscillating inertial modes, and
     spline-interpolates the fast-oscillating inertial modes onto `Times`.
     Rotating those interpolated inertial modes back into the co-orbital frame
     introduces ~2e-6..3.5e-6 interpolation error and wastes a Wigner-D rotation.
   - Instead, we call `ps.dynamics_sur(...)` and `ps.coorb_sur(...)` directly,
     spline-interpolate the SLOWLY VARYING co-orbital modes, q_copr, and orbphase
     directly onto `Times`, and rotate forward ONCE via `inertial_waveform_modes`
     to obtain `Waveforms`.
   - Result: ~1.18x faster, matches standard `sur(...)` inertial (2, 2) to ~3e-13
     mismatch, and guarantees `Waveforms` is consistent with
     `Waveforms_coorb + q_copr + orbphase` to machine precision (~8e-16).

4. ALL 5 CO-ORBITAL l=2 MODES (m = -2, -1, 0, 1, 2) & WHY RE/IM DOWNSTREAM:
   - Rotating from co-orbital to inertial mixes ALL 5 m-modes of l=2:
       h_inert_{2,2}(t) = sum_{m'=-2..2} D^(2)_{2,m'}(q_full(t)) * h_coorb_{2,m'}(t).
   - For precessing binaries, in-plane spins break orbital-plane reflection
     symmetry, so h_{2,-2} != conj(h_{2,2}) (median 41.6%, max 87.1% relative
     asymmetry near merger). Storing all 5 modes eliminates the ~5e-4 mismatch
     floor caused by forcing h_{2,-2} = conj(h_{2,2}).
   - Downstream models should represent `Waveforms_coorb` as 10 smooth (Re, Im)
     channels (see `utils.coorb_complex_to_reim`) rather than polar (A, phi):
     `orbphase` already strips the fast carrier, whereas polar phase unwrapping
     has a coordinate singularity at h -> 0 during late ringdown (t in [30, 96] M).

5. FLOAT64 DYNAMICS & NO DYNAMIC SPINS (chiA/chiB DROPPED):
   - Reconstructing inertial waveforms requires ONLY:
       (Waveforms_coorb, Dynamics/q_copr, Dynamics/orbphase).
     Dynamic spins chiA(t), chiB(t) are never used in the Wigner-D rotation and
     are omitted (saving ~5 GB at N=102,400).
   - `q_copr` and `orbphase` are stored in float64 (not float32): `orbphase` grows
     to ~170 rad, where float32 quantization (~1.5e-5 rad) degrades roundtrip
     accuracy from ~8e-16 to ~4e-6.

6. PARALLEL EXECUTION & ATOMIC OUTPUT:
   - `np.array_split` divides N across workers without dropping remainders when
     N % workers != 0. Each worker writes its own temporary `.part_<w>.hdf` file
     in chunks (HDF5 SWMR/parallel locking avoided), then `main()` merges into
     `<output>.tmp` and atomically swaps via `os.replace` (making in-place
     `--params_from X --output X` safe against crashes/interrupts).
================================================================================

Output HDF5 schema:
  - Waveforms:         (N, 2048)    complex128, inertial (2, 2) mode on [-3996, 98] M
  - Waveforms_coorb:   (N, 5, 2048) complex128, co-orbital l=2 modes m=[-2,-1,0,1,2]
  - Parameters:        (N, 7)       float32,    [q, chiA0_x, chiA0_y, chiA0_z, chiB0_x, chiB0_y, chiB0_z]
  - Dynamics/q_copr:   (N, 4, 2048) float64,    coprecessing frame unit quaternion
  - Dynamics/orbphase: (N, 2048)    float64,    orbital phase in radians
  - Times:             (2048,)      float64,    time grid [-3996, 98] M (dt=2 M)

Inertial reconstruction check (exact to ~8e-16):
  q_rot = [cos(orbphase/2), 0, 0, sin(orbphase/2)]
  q_full = multiplyQuats(q_copr, q_rot)
  h_inert_22 = rotateWaveform(q_full, Waveforms_coorb)[4]
  (or call `utils.reconstruct_inertial_from_coorb_modes(Waveforms_coorb, orbphase, q_copr)`.)
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import gwsurrogate
from gwsurrogate.new.precessing_surrogate import (
    _splinterp_Cwrapper,
    _splinterp_Cwrapper_many,
    coorb_spins_from_copr_spins,
    inertial_waveform_modes,
    normalize_spin,
    splinterp_many,
)
import h5py
import numpy as np
from scipy.stats import qmc

DEFAULT_N_TOTAL = 10240
DEFAULT_NUM_WORKERS = 4
DEFAULT_CHUNKSIZE = 1024
DEFAULT_SEED = 42
LENGTH = 2048
DT = 2.0
TIMES = np.arange(-3996.0, 100.0, DT)
Q_MIN, Q_MAX = 1.0, 4.0
A_MAX = 0.8
DEFAULT_OUTPUT_PATH = "datasets/NRSur7dq4v2_dataset_small.hdf"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate NRSur7dq4v2 inertial + co-orbital waveform dataset in parallel."
    )
    parser.add_argument(
        "--n_total",
        type=int,
        default=None,
        help=f"Total waveforms (default: {DEFAULT_N_TOTAL}, or all rows in --params_from)",
    )
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_PATH, help=f"Output HDF5 path (default: {DEFAULT_OUTPUT_PATH})")
    parser.add_argument(
        "--params_from",
        type=str,
        default=None,
        help="Optional existing HDF5 path to reuse exact Parameters (N, 7) in the same row order (safe to pass same path as --output)",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_NUM_WORKERS, help=f"Parallel worker processes (default: {DEFAULT_NUM_WORKERS})")
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNKSIZE, help=f"Chunk size per HDF5 flush (default: {DEFAULT_CHUNKSIZE})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"RNG seed for Sobol + spin sampling (default: {DEFAULT_SEED})")
    return parser.parse_args()


# ==============================================================================
# 1. 7D Parameter Sampling: Uniform q + OT-Uniform Ball Spins
# ==============================================================================
def sample_spin_ball(n, rng, a_max=0.8, over_factor=1.04, iters=8):
    """Sample 3D spins with flat 1D marginals across [-0.78, 0.78] and |chi| <= a_max.

    Why OT-uniform instead of uniform-in-volume ball sampling:
      In a 3D ball of radius a_max, uniform volume puts ~95% of samples with
      |chi_i| < 0.65 along any axis, starving neural surrogates at high spins.
      Iterative 1D quantile transport + radial projection flattens the 1D
      marginals while strictly enforcing the NRSur7dq4v2 domain |chi| <= a_max.
    """
    # Use at least 4096 pool points so the 1D quantile transport grid is smooth
    pool_n = max(n, 4096)
    alpha = 0.50
    u = 2.0 * rng.beta(alpha, alpha, size=(pool_n, 3)) - 1.0
    u0, u1, u2 = u[:, 0], u[:, 1], u[:, 2]

    # Elliptical cube-to-ball map (preserves symmetry while mapping [-1, 1]^3 -> ball)
    x = u0 * np.sqrt(np.clip(1.0 - u1**2 / 2.0 - u2**2 / 2.0 + (u1**2 * u2**2) / 3.0, 0.0, None)) * a_max
    y = u1 * np.sqrt(np.clip(1.0 - u0**2 / 2.0 - u2**2 / 2.0 + (u0**2 * u2**2) / 3.0, 0.0, None)) * a_max
    z = u2 * np.sqrt(np.clip(1.0 - u0**2 / 2.0 - u1**2 / 2.0 + (u0**2 * u1**2) / 3.0, 0.0, None)) * a_max
    pts = np.stack([x, y, z], axis=-1)

    # Iteratively flatten each coordinate marginal via 1D optimal transport, then
    # project any out-of-ball points back inside |chi| <= a_max.
    target_grid = np.linspace(-a_max * over_factor, a_max * over_factor, pool_n)
    for _ in range(iters):
        for dim in range(3):
            order = np.argsort(pts[:, dim])
            jitter = rng.uniform(-a_max / pool_n, a_max / pool_n, size=pool_n)
            pts[order, dim] = np.clip(target_grid + jitter, -a_max, a_max)

        norms = np.linalg.norm(pts, axis=-1, keepdims=True)
        mask = (norms > a_max).squeeze(-1)
        if np.any(mask):
            pts[mask] = pts[mask] / norms[mask] * (a_max * 0.9999)

    # Cast to float32 (stored dtype in Parameters) and re-enforce |chi| <= a_max
    # in case float32 rounding nudged a boundary spin slightly over a_max.
    pts = pts[:n].astype(np.float32)
    norms32 = np.linalg.norm(pts, axis=-1, keepdims=True)
    over = (norms32 > a_max).squeeze(-1)
    if np.any(over):
        pts[over] = (pts[over] / norms32[over]) * np.float32(a_max * 0.999999)
    return pts


def sample_parameters_7d(n, seed=DEFAULT_SEED):
    """Draw reproducible 7D BBH parameters (q, chiA0, chiB0) in NRSur7dq4v2 domain."""
    # Scrambled 1D Sobol sequence gives low-discrepancy coverage of mass ratio q
    sampler = qmc.Sobol(d=1, scramble=True, seed=seed)
    u_q = sampler.random(n=n)[:, 0]
    q = (Q_MIN + (Q_MAX - Q_MIN) * u_q).astype(np.float32)
    rng = np.random.default_rng(seed)
    chiA = sample_spin_ball(n, rng=rng, a_max=A_MAX)
    chiB = sample_spin_ball(n, rng=rng, a_max=A_MAX)
    return q, chiA, chiB


# ==============================================================================
# 2. Direct Co-orbital + Inertial Evaluation (No Inertial Back-Rotation)
# ==============================================================================
def eval_direct_coorb_and_inertial(ps, q_val, chiA0_val, chiB0_val, times):
    """Evaluate smooth co-orbital l=2 modes directly from `ps.coorb_sur`, spline-
    interpolate them onto `times`, and rotate forward once to get inertial (2, 2).

    Why we bypass `sur(...)` and evaluate `ps.dynamics_sur` + `ps.coorb_sur`:
      1. `sur(...)` spline-interpolates fast-oscillating inertial modes onto `times`;
         rotating back to co-orbital would add ~2e-6..3.5e-6 interpolation error.
      2. Interpolating the slowly varying co-orbital envelope directly and rotating
         forward once is ~1.18x faster and guarantees exact (~8e-16) consistency
         between stored `Waveforms` and `Waveforms_coorb + q_copr + orbphase`.

    Returns:
      h_inert_22: (L,)    complex128  inertial (2, 2) mode
      h_coorb:    (5, L)  complex128  co-orbital l=2 modes [m = -2, -1, 0, 1, 2]
      q_copr:     (4, L)  float64     unit coprecessing quaternion
      orbphase:   (L,)    float64     unwrapped orbital phase in radians
    """
    # Promote stored float32 initial spins to float64 for ODE / surrogate precision
    chiA0 = np.asarray(chiA0_val, dtype=np.float64)
    chiB0 = np.asarray(chiB0_val, dtype=np.float64)
    chiA_norm = float(np.linalg.norm(chiA0))
    chiB_norm = float(np.linalg.norm(chiB0))

    # Step A: Integrate surrogate dynamics (q_copr, orbphase, coprecessing spins)
    # on NRSur7dq4v2's native dynamics grid `ps.tds` starting at t_ref = -4300 M.
    quat_dyn, orbphase_dyn, chiA_copr_dyn, chiB_copr_dyn, _ = ps.dynamics_sur(
        q_val,
        chiA0,
        chiB0,
        init_orbphase=0.0,
        init_quat=None,
        t_ref=None,
        omega_ref=None,
        omega_low=None,
    )

    # Step B: Interpolate coprecessing spins & orbphase onto the co-orbital grid
    # `ps.t_coorb` and rotate spins into the co-orbital frame (required by coorb_sur).
    chiA_copr = splinterp_many(ps.t_coorb, ps.tds, chiA_copr_dyn.T).T
    chiB_copr = splinterp_many(ps.t_coorb, ps.tds, chiB_copr_dyn.T).T
    normalize_spin(chiA_copr, chiA_norm)
    normalize_spin(chiB_copr, chiB_norm)
    orbphase_c = _splinterp_Cwrapper(ps.t_coorb, ps.tds, orbphase_dyn)
    chiA_coorb, chiB_coorb = coorb_spins_from_copr_spins(chiA_copr, chiB_copr, orbphase_c)

    # Step C: Evaluate all 5 co-orbital l=2 modes (m=-2..+2) on `ps.t_coorb`.
    h_coorb_sparse = ps.coorb_sur(q_val, chiA_coorb, chiB_coorb, ellMax=2)

    # Step D: Spline-interpolate the smooth co-orbital modes and frame dynamics
    # directly onto the uniform target time grid `times`, and re-normalize q_copr.
    h_coorb = _splinterp_Cwrapper_many(times, ps.t_coorb, h_coorb_sparse)
    orbphase = _splinterp_Cwrapper(times, ps.tds, orbphase_dyn)
    q_copr = splinterp_many(times, ps.tds, quat_dyn)
    q_copr = q_copr / np.sqrt((q_copr * q_copr).sum(0))

    # Step E: Rotate co-orbital modes forward once into the inertial frame and
    # extract index 4 = (2, +2). Guarantees exact roundtrip with stored dynamics.
    h_inert_22 = inertial_waveform_modes(times, orbphase, q_copr, h_coorb)[4]
    return h_inert_22, h_coorb, q_copr, orbphase


# ==============================================================================
# 3. Worker Waveform Task
# ==============================================================================
def worker_task(worker_id, q_slice, chiA_slice, chiB_slice, part_path, chunksize):
    """Generate one worker's shard into a dedicated temporary HDF5 file.

    Each worker loads its own NRSur7dq4v2 instance (not picklable across processes)
    and writes in RAM chunks of `chunksize` to avoid per-waveform HDF5 I/O overhead
    and cross-process file contention.
    """
    n_part = len(q_slice)
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4v2")
    ps = sur._sur_dimless
    num_chunks = int(np.ceil(n_part / chunksize))

    with h5py.File(part_path, "w", libver="latest") as f:
        f.create_dataset("Waveforms", shape=(n_part, LENGTH), dtype=np.complex128)
        f.create_dataset("Waveforms_coorb", shape=(n_part, 5, LENGTH), dtype=np.complex128)
        f.create_dataset("Parameters", shape=(n_part, 7), dtype=np.float32)
        g_dyn = f.create_group("Dynamics")
        # float64 preserves sub-1e-15 inertial roundtrip (float32 orbphase loses ~1.5e-5 rad)
        d_q_copr = g_dyn.create_dataset("q_copr", shape=(n_part, 4, LENGTH), dtype=np.float64)
        d_orbphase = g_dyn.create_dataset("orbphase", shape=(n_part, LENGTH), dtype=np.float64)

        for c in range(num_chunks):
            start = c * chunksize
            end = min(start + chunksize, n_part)
            cur_n = end - start

            wave_chunk = np.empty((cur_n, LENGTH), dtype=np.complex128)
            wave_coorb_chunk = np.empty((cur_n, 5, LENGTH), dtype=np.complex128)
            param_chunk = np.empty((cur_n, 7), dtype=np.float32)
            q_copr_chunk = np.empty((cur_n, 4, LENGTH), dtype=np.float64)
            orbphase_chunk = np.empty((cur_n, LENGTH), dtype=np.float64)

            for i in range(cur_n):
                q_val = float(q_slice[start + i])
                chiA0_val = chiA_slice[start + i]
                chiB0_val = chiB_slice[start + i]

                h_inert_22, h_coorb, q_copr, orbphase = eval_direct_coorb_and_inertial(
                    ps, q_val, chiA0_val, chiB0_val, TIMES
                )

                wave_chunk[i] = h_inert_22
                wave_coorb_chunk[i] = h_coorb
                param_chunk[i] = [q_val, *chiA0_val, *chiB0_val]
                q_copr_chunk[i] = q_copr
                orbphase_chunk[i] = orbphase

            f["Waveforms"][start:end] = wave_chunk
            f["Waveforms_coorb"][start:end] = wave_coorb_chunk
            f["Parameters"][start:end] = param_chunk
            d_q_copr[start:end] = q_copr_chunk
            d_orbphase[start:end] = orbphase_chunk
            f.flush()
            print(f"[Worker {worker_id}] Chunk {c+1}/{num_chunks} complete ({end}/{n_part})", flush=True)

    return part_path


def load_parameters_from_hdf(path, n_total=None):
    """Load exact Parameters (N, 7) [q, chiA0, chiB0] from an existing HDF5 file.

    Loads completely into RAM and closes the file immediately so passing the
    same path to `--params_from` and `--output` is safe for in-place regeneration.
    """
    with h5py.File(path, "r") as f:
        if "Parameters" not in f:
            raise KeyError(f"'Parameters' dataset not found in '{path}'")
        params = f["Parameters"][:].astype(np.float32)
    if params.ndim != 2 or params.shape[1] != 7:
        raise ValueError(f"Expected Parameters shape (N, 7) in '{path}', got {params.shape}")
    if n_total is not None:
        if n_total > len(params):
            raise ValueError(f"--n_total={n_total} exceeds {len(params)} rows in '{path}'")
        params = params[:n_total]
    return params[:, 0].copy(), params[:, 1:4].copy(), params[:, 4:7].copy()


# ==============================================================================
# 4. Main Pipeline: Sample/Load Params -> Parallel Generate -> Atomic Merge
# ==============================================================================
def main():
    args = parse_args()
    output_path = args.output
    chunksize = max(1, args.chunksize)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)

    # 1/3 Acquire 7D parameters (reuse exact existing rows or draw a fresh seeded set)
    t0 = time.time()
    if args.params_from is not None:
        print(f"1/3 Loading exact parameters from '{args.params_from}'...", flush=True)
        q_all, chiA_all, chiB_all = load_parameters_from_hdf(args.params_from, n_total=args.n_total)
        n_total = len(q_all)
        print(f"    Loaded N={n_total:,} parameter rows in {time.time() - t0:.2f}s.", flush=True)
    else:
        n_total = DEFAULT_N_TOTAL if args.n_total is None else args.n_total
        print(f"1/3 Pre-sampling parameters for N={n_total:,} (ot_uniform_ball, seed={args.seed})...", flush=True)
        q_all, chiA_all, chiB_all = sample_parameters_7d(n_total, seed=args.seed)
        print(f"    Done in {time.time() - t0:.2f}s.", flush=True)

    # 2/3 Partition indices with np.array_split (handles N % workers != 0 cleanly)
    # and run workers in separate processes to bypass Python's GIL.
    num_workers = max(1, min(args.workers, n_total))
    idx_splits = np.array_split(np.arange(n_total), num_workers)
    part_files = [f"{output_path}.part_{w}.hdf" for w in range(num_workers)]
    worker_args = [
        (w, q_all[idx], chiA_all[idx], chiB_all[idx], part_files[w], chunksize)
        for w, idx in enumerate(idx_splits)
    ]

    print(f"2/3 Generating {n_total:,} waveforms across {num_workers} workers...", flush=True)
    t_gen = time.time()
    if num_workers == 1:
        worker_task(*worker_args[0])
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(worker_task, *w_args) for w_args in worker_args]
            for fut in futures:
                fut.result()
    print(f"    Generation finished in {(time.time() - t_gen)/60:.2f} min.", flush=True)

    # 3/3 Stream-merge worker shards into a `.tmp` file in bounded RAM blocks,
    # then atomically replace `output_path` so an interrupted run never corrupts it.
    print(f"3/3 Merging parts into {output_path}...", flush=True)
    t_merge = time.time()
    param_names = ["q", "chiA0_x", "chiA0_y", "chiA0_z", "chiB0_x", "chiB0_y", "chiB0_z"]
    tmp_output = f"{output_path}.tmp"
    with h5py.File(tmp_output, "w", libver="latest") as f_out:
        f_out.create_dataset("Waveforms", shape=(n_total, LENGTH), dtype=np.complex128)
        d_wf_coorb = f_out.create_dataset("Waveforms_coorb", shape=(n_total, 5, LENGTH), dtype=np.complex128)
        d_wf_coorb.attrs["modes"] = [-2, -1, 0, 1, 2]
        d_params = f_out.create_dataset("Parameters", shape=(n_total, 7), dtype=np.float32)
        d_params.attrs["names"] = param_names
        f_out.create_dataset("Times", data=TIMES, dtype=np.float64)

        g_dyn = f_out.create_group("Dynamics")
        d_q_copr = g_dyn.create_dataset("q_copr", shape=(n_total, 4, LENGTH), dtype=np.float64)
        d_orbphase = g_dyn.create_dataset("orbphase", shape=(n_total, LENGTH), dtype=np.float64)

        f_out.attrs["q_range"] = [Q_MIN, Q_MAX]
        f_out.attrs["a_max"] = A_MAX
        f_out.attrs["seed"] = args.seed
        f_out.attrs["coorb_direct"] = True
        if args.params_from is not None:
            f_out.attrs["params_from"] = os.path.abspath(args.params_from)

        offset = 0
        block_size = 5120
        for p_file in part_files:
            with h5py.File(p_file, "r") as f_in:
                n_p = len(f_in["Parameters"])
                for b in range(0, n_p, block_size):
                    b_end = min(b + block_size, n_p)
                    cur_s = slice(b, b_end)
                    out_s = slice(offset + b, offset + b_end)
                    f_out["Waveforms"][out_s] = f_in["Waveforms"][cur_s]
                    f_out["Waveforms_coorb"][out_s] = f_in["Waveforms_coorb"][cur_s]
                    f_out["Parameters"][out_s] = f_in["Parameters"][cur_s]
                    d_q_copr[out_s] = f_in["Dynamics/q_copr"][cur_s]
                    d_orbphase[out_s] = f_in["Dynamics/orbphase"][cur_s]
                offset += n_p

    os.replace(tmp_output, output_path)
    for p_file in part_files:
        if os.path.exists(p_file):
            os.remove(p_file)

    print(f"    Merge finished in {time.time() - t_merge:.1f}s.", flush=True)
    print(f"Dataset ready at {output_path} (total: {(time.time() - t0)/60:.2f} min).", flush=True)


if __name__ == "__main__":
    main()
