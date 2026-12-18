#!/usr/bin/env python3
"""
Batched Bilby PE & Timing Benchmark Runner (modeled on osvaldogramaxo/bilby-batched).

Supports all 3 (2,2)-only models with identical data, priors, marginalisations, and timing:
  - finetuned_sxs  (finetune_l1mm_definitive_QR_pr_ep1000, native PyTorch batching)
  - nrsur7dq4v2    (gwsurrogate NRSur7dq4v2, multiprocessing fork pool)
  - nrsur7dq4      (gwsurrogate NRSur7dq4, multiprocessing fork pool)

Supports both data modes (edit INJECTION_CONFIG / REAL_EVENT_CONFIG placeholders below):
  - --mode injection : Untouched SXS NR holdout waveform from datasets/sxs_dataset_prec.h5
  - --mode real      : Real LVK event from local strain & PSD files

Usage examples:
  # 1. Verify BatchedLikelihood agrees with Bilby to ~1e-12:
  .venv/bin/python PE/run_pe.py --model finetuned_sxs --check

  # 2. Measure batched throughput (points/s and ms/eval) without full sampling:
  .venv/bin/python PE/run_pe.py --model finetuned_sxs --benchmark-only --device cpu
  .venv/bin/python PE/run_pe.py --model nrsur7dq4v2   --benchmark-only --workers 6

  # 3. Run full batched PE (install nessai or pocomc first, or pass --sampler dynesty):
  .venv/bin/python PE/run_pe.py --model finetuned_sxs --mode injection --sampler nessai --device cpu
  .venv/bin/python PE/run_pe.py --model nrsur7dq4v2   --mode injection --sampler nessai --workers 6
  .venv/bin/python PE/run_pe.py --model nrsur7dq4     --mode injection --sampler nessai --workers 6
"""

import os

# Must be set before numpy/torch load OpenMP when using a fork pool for gwsurrogate
if "--model" in os.sys.argv:
    _idx = os.sys.argv.index("--model")
    if _idx + 1 < len(os.sys.argv) and os.sys.argv[_idx + 1] in ("nrsur7dq4", "nrsur7dq4v2"):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import json
import multiprocessing as mp
import sys
import tempfile
import time
import warnings

PE_DIR = os.path.dirname(os.path.abspath(__file__))
if PE_DIR not in sys.path:
    sys.path.insert(0, PE_DIR)

import bilby  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from bilby_batched import BatchedLikelihood, BatchedNessai, BatchedPocoMC  # noqa: E402
from waveforms import (  # noqa: E402
    FinetunedSXSModel,
    SXS_5MODES_H5_PATH,
    SurrogateModel,
    cartesian_to_spherical_spin,
    convert_precessing_bbh_parameters,
    load_sxs_test_l2_modes,
    load_sxs_test_waveform,
    make_fixed_h22_bilby_source,
    make_fixed_l2_bilby_source,
)


# ===========================================================================
# PLACEHOLDER 1: SYNTHETIC SXS NR INJECTION CONFIG
# Edit these values to choose your SXS holdout waveform, SNR (via d_L), etc.
# ===========================================================================
INJECTION_CONFIG = {
    # Index into the untouched SXS test set (0..85, q in [1.0, 3.5])
    "sxs_test_idx": 0,
    # Detector-frame total mass [M_sun] (>= 65 M_sun recommended so 4000 M covers >= 20 Hz)
    "total_mass": 80.0,
    # Extrinsic parameters (luminosity_distance controls SNR: 1200 Mpc ~ SNR 28, 500 Mpc ~ SNR 67)
    "luminosity_distance": 1200.0,  # Mpc
    "theta_jn": 0.8,                # inclination [rad]
    "phase": 1.3,                   # coalescence phase [rad]
    "geocent_time": 1126259642.4,   # GPS time [s]
    "ra": 1.2,                      # right ascension [rad]
    "dec": -0.4,                    # declination [rad]
    "psi": 0.6,                     # polarization angle [rad]
    # Detector network & data settings (matched to bilby-batched examples)
    "ifos": ["H1", "L1", "V1"],
    "zero_noise": True,             # True = zero-noise (cleanest model-vs-model comparison)
    "duration": 4.0,                # s
    "sampling_frequency": 2048.0,   # Hz
    "minimum_frequency": 20.0,      # Hz
    "maximum_frequency": 896.0,     # Hz
    "seed": 150914,
    "inject_l2_all": False,         # True = inject all 5 l=2 modes (m=-2..+2), PE stays (2,2)-only
    "sxs_5modes_h5": SXS_5MODES_H5_PATH,
}


# ===========================================================================
# REAL LVK EVENTS (prepare data first with PE/prepare_real_events.py --all)
# ===========================================================================
REAL_EVENTS = {
    "GW150914": {
        "trigger_time": 1126259462.4,
        "ifos": ["H1", "L1"],
        "chirp_mass_bounds": (20.0, 45.0),
        "distance_bounds": (100.0, 1500.0),
    },
    "GW190517_055101": {
        "trigger_time": 1242107479.8,
        "ifos": ["H1", "L1", "V1"],
        "chirp_mass_bounds": (22.0, 55.0),
        "distance_bounds": (100.0, 5000.0),
    },
    "GW190519_153544": {
        "trigger_time": 1242315362.4,
        "ifos": ["H1", "L1", "V1"],
        "chirp_mass_bounds": (40.0, 95.0),
        "distance_bounds": (100.0, 6000.0),
    },
    "GW190929_012149": {
        "trigger_time": 1253755327.5,
        "ifos": ["H1", "L1", "V1"],
        "chirp_mass_bounds": (30.0, 85.0),
        "distance_bounds": (100.0, 7000.0),
    },
    "GW191109_010717": {
        "trigger_time": 1257296855.2,
        "ifos": ["H1", "L1"],
        "chirp_mass_bounds": (35.0, 90.0),
        "distance_bounds": (100.0, 4500.0),
    },
    "GW200129_065458": {
        "trigger_time": 1264316116.4,
        "ifos": ["H1", "L1", "V1"],
        "chirp_mass_bounds": (22.0, 45.0),
        "distance_bounds": (100.0, 2500.0),
    },
}


def make_real_event_config(event_name: str, data_root: str = "PE/data") -> dict:
    if event_name not in REAL_EVENTS:
        raise ValueError(f"Unknown real event '{event_name}'. Choices: {list(REAL_EVENTS)}")
    spec = REAL_EVENTS[event_name]
    ev_dir = os.path.join(data_root, event_name)
    ifos = list(spec["ifos"])
    return {
        "event_name": event_name,
        "trigger_time": float(spec["trigger_time"]),
        "ifos": ifos,
        "chirp_mass_bounds": spec["chirp_mass_bounds"],
        "distance_bounds": spec["distance_bounds"],
        "strain_files": {ifo: os.path.join(ev_dir, f"{ifo}_strain.txt") for ifo in ifos},
        "psd_files": {ifo: os.path.join(ev_dir, f"{ifo}_psd.txt") for ifo in ifos},
        "duration": 4.0,
        "sampling_frequency": 2048.0,
        "minimum_frequency": 20.0,
        "maximum_frequency": 896.0,
        "seed": 150914,
    }


REAL_EVENT_CONFIG = make_real_event_config("GW191109_010717")


# ---------------------------------------------------------------------------
# Data & Prior Setup
# ---------------------------------------------------------------------------
def setup_injection_ifos(cfg):
    """Create InterferometerList and inject an untouched SXS NR waveform ((2,2) or all 5 l=2 modes)."""
    use_l2_all = bool(cfg.get("inject_l2_all", False))
    if use_l2_all:
        sxs_name, times_M, sxs_params, h2m_nr = load_sxs_test_l2_modes(
            cfg["sxs_test_idx"], h5_path=cfg.get("sxs_5modes_h5", SXS_5MODES_H5_PATH)
        )
        inj_source = make_fixed_l2_bilby_source(h2m_nr, times_M)
        inj_modes_label = "l=2 (5 modes: m=-2..+2)"
    else:
        sxs_name, times_M, sxs_params, h22_nr = load_sxs_test_waveform(cfg["sxs_test_idx"])
        inj_source = make_fixed_h22_bilby_source(h22_nr, times_M)
        inj_modes_label = "(2,2)-only"
    q_sur = float(sxs_params[0])
    mass_ratio = 1.0 / q_sur
    total_mass = float(cfg["total_mass"])
    eta = mass_ratio / (1.0 + mass_ratio) ** 2
    chirp_mass = total_mass * (eta ** 0.6)

    a_1, tilt_1, phi_1 = cartesian_to_spherical_spin(sxs_params[1:4])
    a_2, tilt_2, phi_2 = cartesian_to_spherical_spin(sxs_params[4:7])

    injection = {
        "chirp_mass": chirp_mass,
        "mass_ratio": mass_ratio,
        "a_1": a_1,
        "tilt_1": tilt_1,
        "phi_1": phi_1,
        "a_2": a_2,
        "tilt_2": tilt_2,
        "phi_2": phi_2,
        "luminosity_distance": float(cfg["luminosity_distance"]),
        "theta_jn": float(cfg["theta_jn"]),
        "phase": float(cfg["phase"]),
        "geocent_time": float(cfg["geocent_time"]),
        "ra": float(cfg["ra"]),
        "dec": float(cfg["dec"]),
        "psi": float(cfg["psi"]),
    }

    bilby.core.utils.random.seed(cfg["seed"])
    start_time = cfg["geocent_time"] + 2.0 - cfg["duration"]
    ifos = bilby.gw.detector.InterferometerList(cfg["ifos"])
    if cfg["zero_noise"]:
        ifos.set_strain_data_from_zero_noise(
            sampling_frequency=cfg["sampling_frequency"],
            duration=cfg["duration"],
            start_time=start_time,
        )
    else:
        ifos.set_strain_data_from_power_spectral_densities(
            sampling_frequency=cfg["sampling_frequency"],
            duration=cfg["duration"],
            start_time=start_time,
        )
    for ifo in ifos:
        ifo.minimum_frequency = cfg["minimum_frequency"]
        ifo.maximum_frequency = cfg["maximum_frequency"]

    inj_wfg = bilby.gw.WaveformGenerator(
        duration=cfg["duration"],
        sampling_frequency=cfg["sampling_frequency"],
        start_time=start_time,
        time_domain_source_model=inj_source,
        parameter_conversion=convert_precessing_bbh_parameters,
    )
    ifos.inject_signal(waveform_generator=inj_wfg, parameters=injection, raise_error=False)

    snrs = {ifo.name: float(ifo.meta_data["optimal_SNR"]) for ifo in ifos}
    net_snr = float(np.sqrt(sum(v ** 2 for v in snrs.values())))
    meta = {
        "mode": "injection",
        "sxs_name": sxs_name,
        "sxs_test_idx": cfg["sxs_test_idx"],
        "injection_modes": inj_modes_label,
        "sxs_params": [float(x) for x in sxs_params],
        "optimal_snrs": snrs,
        "network_snr": net_snr,
        "injection_parameters": injection,
    }
    return ifos, start_time, injection, meta


def setup_real_event_ifos(cfg):
    """Load real LVK strain & PSD ASCII files prepared by PE/prepare_gw191109.py."""
    if cfg["trigger_time"] is None or "PLACEHOLDER" in str(cfg["event_name"]):
        raise RuntimeError(
            "REAL_EVENT_CONFIG still contains placeholders.\n"
            "Edit REAL_EVENT_CONFIG in PE/run_pe.py with event_name, trigger_time, "
            "strain_files, and psd_files before running --mode real."
        )

    start_time = cfg["trigger_time"] + 2.0 - cfg["duration"]
    n_samples = int(round(cfg["duration"] * cfg["sampling_frequency"]))
    actual_start_time = None
    ifos = bilby.gw.detector.InterferometerList(cfg["ifos"])
    for ifo in ifos:
        strain_path = cfg["strain_files"][ifo.name]
        psd_path = cfg["psd_files"][ifo.name]
        if not os.path.exists(strain_path) or not os.path.exists(psd_path):
            raise FileNotFoundError(
                f"Missing real-event files for {ifo.name}: {strain_path} / {psd_path}.\n"
                f"Run 'uv run python PE/prepare_gw191109.py' on the target machine first."
            )
        data = np.loadtxt(strain_path)
        t_arr, h_arr = data[:, 0], data[:, 1]
        idx0 = int(np.argmin(np.abs(t_arr - start_time)))
        if abs(t_arr[idx0] - start_time) > 1.0 / cfg["sampling_frequency"]:
            raise RuntimeError(
                f"{ifo.name} strain does not cover start_time={start_time} "
                f"(nearest sample: {t_arr[idx0]})."
            )
        h_seg = h_arr[idx0 : idx0 + n_samples]
        if len(h_seg) != n_samples:
            raise RuntimeError(
                f"{ifo.name} strain segment too short: got {len(h_seg)}, expected {n_samples}."
            )
        ifo_start = float(t_arr[idx0])
        if actual_start_time is None:
            actual_start_time = ifo_start
        ifo.strain_data.set_from_time_domain_strain(
            time_domain_strain=h_seg,
            sampling_frequency=cfg["sampling_frequency"],
            duration=cfg["duration"],
            start_time=ifo_start,
        )
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
            psd_file=psd_path
        )
        psd_freqs = np.loadtxt(psd_path)[:, 0]
        psd_fmax = float(np.max(psd_freqs))
        f_max = min(float(cfg["maximum_frequency"]), psd_fmax)
        ifo.minimum_frequency = float(cfg["minimum_frequency"])
        ifo.maximum_frequency = f_max
        print(
            f"  [{cfg['event_name']}] {ifo.name}: start={ifo_start:.4f}, "
            f"band=[{ifo.minimum_frequency:.1f}, {ifo.maximum_frequency:.2f}] Hz (psd_fmax={psd_fmax:.2f})"
        )

    meta = {
        "mode": "real",
        "event_name": cfg["event_name"],
        "trigger_time": cfg["trigger_time"],
        "start_time": actual_start_time,
    }
    return ifos, actual_start_time, None, meta


def build_priors(
    injection=None,
    trigger_time=None,
    fix_extrinsic=False,
    chirp_mass_bounds=(20.0, 75.0),
    distance_bounds=(100.0, 4000.0),
):
    """
    Isotropic precessing BBH priors matched to finetuned_sxs QR training domain:
      q = m1/m2 in [1.0, 3.5]  <=>  mass_ratio = m2/m1 in [1/3.5, 1.0]
      |chi_1|, |chi_2| <= 0.8  (exact isotropic spherical prior: zero invalid samples!)
    """
    priors = bilby.core.prior.PriorDict()

    if injection is not None:
        mc0 = injection["chirp_mass"]
        mc_min = max(5.0, mc0 - 12.0)
        mc_max = mc0 + 12.0
        assert mc_min < mc0 < mc_max, f"Injected chirp_mass={mc0} outside prior [{mc_min}, {mc_max}]"
        priors["chirp_mass"] = bilby.gw.prior.UniformInComponentsChirpMass(
            mc_min, mc_max, name="chirp_mass"
        )
        t0 = injection["geocent_time"]
    else:
        priors["chirp_mass"] = bilby.gw.prior.UniformInComponentsChirpMass(
            float(chirp_mass_bounds[0]), float(chirp_mass_bounds[1]), name="chirp_mass"
        )
        t0 = float(trigger_time)

    priors["mass_ratio"] = bilby.gw.prior.UniformInComponentsMassRatio(
        1.0 / 3.5, 1.0, name="mass_ratio"
    )
    for i in (1, 2):
        priors[f"a_{i}"] = bilby.core.prior.Uniform(0.0, 0.8, name=f"a_{i}")
        priors[f"tilt_{i}"] = bilby.core.prior.Sine(name=f"tilt_{i}")
        priors[f"phi_{i}"] = bilby.core.prior.Uniform(
            0.0, 2.0 * np.pi, name=f"phi_{i}", boundary="periodic"
        )

    if fix_extrinsic and injection is not None:
        for k in ("luminosity_distance", "theta_jn", "phase", "geocent_time", "ra", "dec", "psi"):
            priors[k] = injection[k]
    else:
        priors["luminosity_distance"] = bilby.gw.prior.UniformSourceFrame(
            float(distance_bounds[0]), float(distance_bounds[1]), name="luminosity_distance"
        )
        priors["theta_jn"] = bilby.core.prior.Sine(name="theta_jn")
        priors["phase"] = bilby.core.prior.Uniform(
            0.0, 2.0 * np.pi, name="phase", boundary="periodic"
        )
        priors["geocent_time"] = bilby.core.prior.Uniform(
            t0 - 0.1, t0 + 0.1, name="geocent_time"
        )
        priors["ra"] = bilby.core.prior.Uniform(
            0.0, 2.0 * np.pi, name="ra", boundary="periodic"
        )
        priors["dec"] = bilby.core.prior.Cosine(name="dec")
        priors["psi"] = bilby.core.prior.Uniform(
            0.0, np.pi, name="psi", boundary="periodic"
        )

    return priors


def add_derived_bbh_columns(samples):
    """Add mass_1, mass_2, total_mass, q_sur, chi_1x..chi_2z, chi_eff, chi_p cleanly."""
    p, _ = convert_precessing_bbh_parameters(samples)
    for k in ("mass_1", "mass_2", "total_mass", "chi_1x", "chi_1y", "chi_1z", "chi_2x", "chi_2y", "chi_2z"):
        if k in p and k not in samples:
            samples[k] = p[k]
    if "mass_ratio" in samples:
        q_sur = 1.0 / np.asarray(samples["mass_ratio"], dtype=float)
        samples["q_sur"] = q_sur if np.ndim(q_sur) > 0 else float(q_sur)
        m1 = q_sur / (1.0 + q_sur)
        m2 = 1.0 / (1.0 + q_sur)
        c1z = np.asarray(samples["chi_1z"], dtype=float)
        c2z = np.asarray(samples["chi_2z"], dtype=float)
        chi_eff = m1 * c1z + m2 * c2z
        b1, b2 = 2.0 + 1.5 / q_sur, 2.0 + 1.5 * q_sur
        c1p = np.hypot(np.asarray(samples["chi_1x"], dtype=float), np.asarray(samples["chi_1y"], dtype=float))
        c2p = np.hypot(np.asarray(samples["chi_2x"], dtype=float), np.asarray(samples["chi_2y"], dtype=float))
        chi_p = np.maximum(c1p, (b2 / b1) * (m2 / m1) ** 2 * c2p)
        samples["chi_eff"] = chi_eff if np.ndim(chi_eff) > 0 else float(chi_eff)
        samples["chi_p"] = chi_p if np.ndim(chi_p) > 0 else float(chi_p)
    return samples


def make_conversion_function(batched):
    """Batched post-processing conversion_function (follows bilby_batched.BatchedLikelihood)."""
    from bilby.core.prior import DeltaFunction, Uniform

    def conversion_function(samples, likelihood=None, priors=None, **kwargs):
        if isinstance(samples, dict):
            return add_derived_bbh_columns(dict(samples))
        samples = samples.copy()
        parameters = {k: np.asarray(samples[k]) for k in samples.keys()}
        for key, prior in (priors or {}).items():
            if key not in parameters and isinstance(prior, (int, float, DeltaFunction)):
                parameters[key] = np.full(len(samples), getattr(prior, "peak", prior))
        for key, value in batched.reconstruct_marginalised(parameters).items():
            samples[key] = value
        if priors is not None:
            for key in batched.likelihood._marginalized_parameters:
                priors[key] = batched.likelihood.priors[key]
            if batched.orbital_phase_marginalization:
                priors["phase"] = Uniform(0.0, 2.0 * np.pi, name="phase", boundary="periodic")
        return add_derived_bbh_columns(samples)

    return conversion_function


# ---------------------------------------------------------------------------
# Self-Check: BatchedLikelihood vs Bilby GravitationalWaveTransient
# ---------------------------------------------------------------------------
def run_selfcheck(source_model, batched_waveform, device="cpu", tol=1e-8):
    """
    Verify exact agreement between BatchedLikelihood and Bilby GravitationalWaveTransient
    across all combinations of time, distance, and orbital-phase marginalisations.
    """
    print(f"=== Running bilby_batched self-check (device={device}, tol={tol:.1e}) ===")
    bilby.core.utils.logger.setLevel("ERROR")
    ifos, start_time, injection, meta = setup_injection_ifos(INJECTION_CONFIG)
    cfg = INJECTION_CONFIG

    wfg = bilby.gw.WaveformGenerator(
        duration=cfg["duration"],
        sampling_frequency=cfg["sampling_frequency"],
        start_time=start_time,
        time_domain_source_model=source_model,
        parameter_conversion=convert_precessing_bbh_parameters,
    )
    lookup = os.path.join(tempfile.gettempdir(), "pe_batched_selfcheck_dist_lookup.npz")

    for marg in [(), ("time",), ("distance",), ("time", "distance")]:
        priors = build_priors(injection=injection)
        ref = bilby.gw.likelihood.GravitationalWaveTransient(
            ifos,
            wfg,
            priors=priors,
            time_marginalization="time" in marg,
            distance_marginalization="distance" in marg,
            distance_marginalization_lookup_table=lookup,
        )
        samples = priors.sample(16)
        fixed = {k: v for k, v in priors.sample(1).items() if priors[k].is_fixed}
        point = {**injection, **{k: float(v[0]) for k, v in fixed.items()}}
        if "time_jitter" in samples:
            point["time_jitter"] = 0.0
        samples = {k: np.append(v, point[k]) for k, v in samples.items() if k in point}
        n = len(samples["chirp_mass"])

        expected = np.array(
            [ref.log_likelihood_ratio({k: v[i] for k, v in samples.items()}) for i in range(n)]
        )
        batched = BatchedLikelihood(ref, batched_waveform, device=device)
        got = batched.log_likelihood_ratio(samples)
        err = np.abs(got - expected).max()
        scale = max(1.0, np.abs(expected).max())
        label = "+".join(marg) or "no"
        print(
            f"  {label + ' marginalisation':26s} max |diff| = {err:.2e}  "
            f"(logL {expected.min():8.1f} .. {expected.max():7.1f})"
        )
        assert err < tol * scale, f"Mismatch for {label}: err={err:.2e}"

    # Verify orbital_phase_marginalization against brute-force 256-point integration
    priors = build_priors(injection=injection)
    ref = bilby.gw.likelihood.GravitationalWaveTransient(
        ifos, wfg, priors=priors, time_marginalization=True, distance_marginalization=True,
        jitter_time=False, distance_marginalization_lookup_table=lookup,
    )
    fixed = {k: float(v[0]) for k, v in priors.sample(1).items() if priors[k].is_fixed}
    pt = {**injection, **fixed}
    n_phi = 256
    grid = {k: np.full(n_phi, v) for k, v in pt.items()}
    grid["phase"] = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    b_no_phase = BatchedLikelihood(ref, batched_waveform, device=device, time_upsampling="auto",
                                   orbital_phase_marginalization=False)
    brute = np.logaddexp.reduce(b_no_phase.log_likelihood_ratio(grid)) - np.log(n_phi)
    b_phase = BatchedLikelihood(ref, batched_waveform, device=device, time_upsampling="auto",
                                orbital_phase_marginalization=True)
    got_phase = b_phase.log_likelihood_ratio({k: np.array([v]) for k, v in pt.items()})[0]
    err_phi = abs(got_phase - brute)
    print(f"  {'orbital phase (vs brute)':26s} |diff|     = {err_phi:.2e}  (logL {brute:.2f})")
    assert err_phi < max(1e-3, tol * max(1.0, abs(brute))), f"Phase marg mismatch: {err_phi}"
    print("SELF-CHECK PASSED!")


# ---------------------------------------------------------------------------
# Batched Throughput Micro-Benchmark
# ---------------------------------------------------------------------------
def run_batched_benchmark(batched, batched_waveform, priors, times, batch_sizes=(1, 64, 512), seed=0):
    """Benchmark waveform-only and full BatchedLikelihood throughput across batch sizes."""
    bilby.core.utils.random.seed(seed)
    results = {}

    # Warmup
    warm = priors.sample(8)
    _ = batched.log_likelihood_ratio(warm)

    for bs in batch_sizes:
        samples = priors.sample(bs)
        prep, _ = convert_precessing_bbh_parameters(samples)
        if batched.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = batched_waveform(prep, times)
        if batched.device.type == "cuda":
            torch.cuda.synchronize()
        wf_s = time.perf_counter() - t0

        if batched.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        log_l = batched.log_likelihood_ratio(samples)
        if batched.device.type == "cuda":
            torch.cuda.synchronize()
        ll_s = time.perf_counter() - t0

        results[str(bs)] = {
            "batch_size": bs,
            "waveform_total_s": wf_s,
            "waveform_ms_per_point": 1e3 * wf_s / bs,
            "waveform_pts_per_s": bs / wf_s,
            "likelihood_total_s": ll_s,
            "likelihood_ms_per_point": 1e3 * ll_s / bs,
            "likelihood_pts_per_s": bs / ll_s,
            "n_finite_logL": int(np.isfinite(log_l).sum()),
        }
        print(
            f"  batch={bs:4d} | wf: {1e3 * wf_s / bs:6.3f} ms/pt ({bs / wf_s:7.1f} pts/s) | "
            f"full logL: {1e3 * ll_s / bs:6.3f} ms/pt ({bs / ll_s:7.1f} pts/s)"
        )
    return results


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Batched Bilby PE & timing benchmark (bilby-batched style)."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["finetuned_sxs", "nrsur7dq4v2", "nrsur7dq4"],
        help="Waveform model to evaluate ((2,2)-only for all 3).",
    )
    parser.add_argument(
        "--mode",
        default="injection",
        choices=["injection", "real"],
        help="Data mode: untouched SXS NR injection or real LVK event.",
    )
    parser.add_argument(
        "--sampler",
        default="nessai",
        choices=["nessai", "inessai", "pocomc", "dynesty"],
        help="Batched sampler: nessai, inessai, pocomc (from bilby-batched), or dynesty fallback.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device for model & likelihood ('cpu' or 'cuda').")
    parser.add_argument("--workers", type=int, default=6, help="Fork worker processes for gwsurrogate (or dynesty npool).")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch threads (for sampler flows / CPU inference).")
    parser.add_argument("--nlive", type=int, default=None, help="Live points (default 1000 nessai, 5000 inessai, 500 dynesty).")
    parser.add_argument("--n-effective", type=int, default=512, help="pocoMC particles (n_active = n_effective // 2).")
    parser.add_argument("--chunk-size", type=int, default=512, help="BatchedLikelihood chunk_size.")
    parser.add_argument(
        "--marginalize",
        nargs="*",
        choices=["time", "distance", "phase"],
        default=["time", "distance", "phase"],
        help="Parameters to marginalise (default: time distance phase).",
    )
    parser.add_argument(
        "--fix-extrinsic",
        action="store_true",
        help="Fix extrinsic parameters to injected values (faster 8D intrinsic-only PE).",
    )
    parser.add_argument("--outdir", default="PE/out", help="Output directory.")
    parser.add_argument("--label", default=None, help="Run label (default: <mode>_<model> or real_<event>_<model>).")
    parser.add_argument("--seed", type=int, default=None, help="Override config random seed.")
    parser.add_argument(
        "--event",
        default="GW191109_010717",
        choices=list(REAL_EVENTS.keys()),
        help="Real LVK event name for --mode real (ignored in injection mode).",
    )
    # Optional CLI overrides for INJECTION_CONFIG (so you don't need to edit the file per run)
    parser.add_argument("--sxs-test-idx", type=int, default=None, help="Override SXS holdout test index (0..85).")
    parser.add_argument("--total-mass", type=float, default=None, help="Override detector-frame total mass [M_sun].")
    parser.add_argument("--distance", type=float, default=None, help="Override luminosity distance [Mpc].")
    parser.add_argument("--inclination-deg", type=float, default=None, help="Override inclination theta_jn [deg].")
    parser.add_argument("--ifos", nargs="+", default=None, help="Override detector list (e.g. --ifos H1 L1).")
    parser.add_argument("--noisy", action="store_true", help="Inject into Gaussian PSD noise instead of zero-noise.")
    parser.add_argument(
        "--inject-l2-all",
        action="store_true",
        help="Inject all 5 l=2 modes (m=-2..+2) from PE/data/sxs_5modes.h5 (PE models remain (2,2)-only).",
    )
    parser.add_argument(
        "--sxs-5modes-h5",
        default=SXS_5MODES_H5_PATH,
        help="Path to 5-mode SXS HDF5 generated by PE/prepare_sxs_5modes.py.",
    )
    parser.add_argument("--check", action="store_true", help="Run bilby_batched self-check and exit.")
    parser.add_argument("--benchmark-only", action="store_true", help="Benchmark throughput only and exit.")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    if args.mode == "injection":
        cfg = dict(INJECTION_CONFIG)
        label = args.label or f"injection_{args.model}"
    else:
        cfg = make_real_event_config(args.event)
        label = args.label or f"real_{args.event}_{args.model}"
        if args.ifos is not None:
            cfg["ifos"] = args.ifos
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.mode == "injection":
        if args.sxs_test_idx is not None:
            cfg["sxs_test_idx"] = args.sxs_test_idx
        if args.total_mass is not None:
            cfg["total_mass"] = args.total_mass
        if cfg["total_mass"] < 65.0:
            print(
                f"WARNING: total_mass={cfg['total_mass']} M_sun < 65 M_sun — "
                f"a 4000 M waveform starts above f_min={cfg['minimum_frequency']} Hz (in-band truncation). "
                f"Recommended: --total-mass >= 75."
            )
        if args.distance is not None:
            cfg["luminosity_distance"] = args.distance
        if args.inclination_deg is not None:
            cfg["theta_jn"] = float(np.radians(args.inclination_deg))
        if args.ifos is not None:
            cfg["ifos"] = args.ifos
        if args.noisy:
            cfg["zero_noise"] = False
        if args.inject_l2_all:
            cfg["inject_l2_all"] = True
            cfg["sxs_5modes_h5"] = args.sxs_5modes_h5

    # Load model BEFORE forking pool (zero-copy memory sharing for gwsurrogate)
    print(f"[{label}] Loading model '{args.model}' (device={args.device})...")
    t_load0 = time.perf_counter()
    pool = None
    if args.model == "finetuned_sxs":
        torch.set_num_threads(args.threads)
        wf_obj = FinetunedSXSModel(device=args.device)
        source_model = wf_obj.as_bilby_source()
        batched_waveform = wf_obj.batched_modes
    else:
        sur_name = "NRSur7dq4" if args.model == "nrsur7dq4" else "NRSur7dq4v2"
        wf_obj = SurrogateModel(sur_name, device=args.device)
        source_model = wf_obj.as_bilby_source()
        if args.workers > 1 and not args.sampler == "dynesty":
            pool = mp.get_context("fork").Pool(args.workers)
        torch.set_num_threads(args.threads)
        batched_waveform = wf_obj.make_batched_waveform(pool=pool)
    load_time_s = time.perf_counter() - t_load0
    print(f"[{label}] Loaded in {load_time_s:.2f} s (fork_workers={args.workers if pool else 0})")

    try:
        if args.check:
            run_selfcheck(source_model, batched_waveform, device=args.device)
            return

        # Setup data & interferometers
        if args.mode == "injection":
            ifos, start_time, injection, data_meta = setup_injection_ifos(cfg)
            trigger_time = cfg["geocent_time"]
            print(
                f"[{label}] Injected {data_meta['sxs_name']} "
                f"(modes={data_meta['injection_modes']}, Net SNR = {data_meta['network_snr']:.2f}, "
                f"zero_noise={cfg['zero_noise']})"
            )
        else:
            ifos, start_time, injection, data_meta = setup_real_event_ifos(cfg)
            trigger_time = cfg["trigger_time"]

        waveform_generator = bilby.gw.WaveformGenerator(
            duration=cfg["duration"],
            sampling_frequency=cfg["sampling_frequency"],
            start_time=start_time,
            time_domain_source_model=source_model,
            parameter_conversion=convert_precessing_bbh_parameters,
        )

        priors = build_priors(
            injection=injection,
            trigger_time=trigger_time,
            fix_extrinsic=args.fix_extrinsic,
            chirp_mass_bounds=cfg.get("chirp_mass_bounds", (20.0, 75.0)),
            distance_bounds=cfg.get("distance_bounds", (100.0, 4000.0)),
        )

        marg_time = ("time" in args.marginalize) and not args.fix_extrinsic
        marg_dist = ("distance" in args.marginalize) and not args.fix_extrinsic
        marg_phase = ("phase" in args.marginalize) and not args.fix_extrinsic

        # Dynesty doesn't use BatchedLikelihood; disable phase marginalization for dynesty fallback
        if args.sampler == "dynesty":
            marg_phase = False

        # Per-label lookup path avoids parallel Condor jobs racing on the same .npz file
        dist_lookup = os.path.join(args.outdir, f"{label}_distance_marginalization_lookup.npz")
        likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
            ifos,
            waveform_generator,
            priors=priors,
            time_marginalization=marg_time,
            distance_marginalization=marg_dist,
            distance_marginalization_lookup_table=dist_lookup,
            jitter_time=False,
        )
        batched = BatchedLikelihood(
            likelihood,
            batched_waveform,
            device=args.device,
            chunk_size=args.chunk_size,
            time_upsampling="auto",
            orbital_phase_marginalization=marg_phase,
        )

        # Micro-benchmark throughput
        print(f"[{label}] Running throughput micro-benchmark...")
        bench_sizes = (1, 32, 256) if args.model != "finetuned_sxs" else (1, 64, 512)
        micro = run_batched_benchmark(
            batched, batched_waveform, priors, waveform_generator.time_array,
            batch_sizes=bench_sizes, seed=cfg["seed"],
        )

        if args.benchmark_only:
            out_path = os.path.join(args.outdir, f"{label}_microbenchmark.json")
            with open(out_path, "w") as f:
                json.dump(
                    {
                        "label": label,
                        "model": args.model,
                        "device": args.device,
                        "workers": args.workers if pool else 0,
                        "load_time_s": load_time_s,
                        "marginalize": {"time": marg_time, "distance": marg_dist, "phase": marg_phase},
                        "microbenchmark": micro,
                    },
                    f,
                    indent=2,
                )
            print(f"[{label}] Saved {out_path}")
            return

        # Build sampler (exact bilby-batched example pattern)
        gpu = str(args.device).startswith("cuda")
        if args.sampler in ("nessai", "inessai"):
            try:
                import nessai  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "nessai is not installed in .venv. Install it with:\n"
                    "  .venv/bin/pip install nessai\n"
                    "or use --sampler pocomc / --sampler dynesty."
                ) from exc
            skwargs = dict(
                outdir=args.outdir,
                label=label,
                injection_parameters=injection,
                use_ratio=True,
                pytorch_threads=args.threads,
                seed=cfg["seed"],
            )
            if gpu:
                skwargs["training_config"] = dict(device_tag=args.device)
            if args.sampler == "inessai":
                skwargs["importance_nested_sampler"] = True
                if args.nlive:
                    skwargs["nlive"] = args.nlive
            else:
                skwargs["nlive"] = args.nlive or 1000
                if not args.fix_extrinsic:
                    skwargs["flow_class"] = "gwflowproposal"
            sampler = BatchedNessai(batched, likelihood, priors, **skwargs)
            conv_fn = make_conversion_function(batched)
            run_kwargs = dict(sampler=sampler, conversion_function=conv_fn)

        elif args.sampler == "pocomc":
            try:
                import pocomc  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "pocomc is not installed in .venv. Install it with:\n"
                    "  .venv/bin/pip install pocomc\n"
                    "or use --sampler nessai / --sampler dynesty."
                ) from exc
            sampler = BatchedPocoMC(
                batched,
                likelihood,
                priors,
                outdir=args.outdir,
                label=label,
                injection_parameters=injection,
                use_ratio=True,
                random_state=cfg["seed"],
                n_effective=args.n_effective,
                n_active=args.n_effective // 2,
                n_total=5000,
            )
            conv_fn = make_conversion_function(batched)
            run_kwargs = dict(sampler=sampler, conversion_function=conv_fn)

        else:
            # Dynesty fallback (point-by-point, no extra installs needed)
            run_kwargs = dict(
                sampler="dynesty",
                nlive=args.nlive or 500,
                npool=args.workers,
                seed=cfg["seed"],
                conversion_function=make_conversion_function(batched),
            )

        print(
            f"[{label}] Starting PE: sampler={args.sampler}, device={args.device}, "
            f"marg=(time={marg_time}, dist={marg_dist}, phase={marg_phase})..."
        )
        t_pe0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = bilby.run_sampler(
                likelihood,
                priors,
                outdir=args.outdir,
                label=label,
                injection_parameters=injection,
                save="json",
                plot=False,
                **run_kwargs,
            )
        pe_wall_time_s = time.perf_counter() - t_pe0

        n_evals = int(getattr(result, "num_likelihood_evaluations", 0) or 0)
        bench_summary = {
            "label": label,
            "model": args.model,
            "mode": args.mode,
            "sampler": args.sampler,
            "device": args.device,
            "workers": args.workers,
            "nlive": args.nlive,
            "fix_extrinsic": args.fix_extrinsic,
            "marginalize": {"time": marg_time, "distance": marg_dist, "phase": marg_phase},
            "load_time_s": load_time_s,
            "pe_wall_time_s": pe_wall_time_s,
            "num_likelihood_evaluations": n_evals,
            "effective_evals_per_s": float(n_evals / pe_wall_time_s) if pe_wall_time_s > 0 else 0.0,
            "log_evidence": float(result.log_evidence),
            "log_evidence_err": float(result.log_evidence_err),
            "log_bayes_factor": float(result.log_bayes_factor),
            "n_posterior_samples": int(len(result.posterior)),
            "microbenchmark": micro,
            "data_meta": data_meta,
        }
        bench_path = os.path.join(args.outdir, f"{label}_benchmark.json")
        with open(bench_path, "w") as f:
            json.dump(bench_summary, f, indent=2)

        print(
            f"[{label}] DONE in {pe_wall_time_s:.1f} s ({n_evals:,} evals) | "
            f"logBF={result.log_bayes_factor:.2f} | {len(result.posterior)} samples | {bench_path}"
        )
        for key in ["chirp_mass", "mass_ratio", "chi_eff", "chi_p", "luminosity_distance"]:
            if key in result.posterior.columns:
                lo, med, hi = np.percentile(result.posterior[key], [5, 50, 95])
                inj_str = ""
                if result.injection_parameters and key in result.injection_parameters:
                    inj_str = f"  injected {result.injection_parameters[key]:9.3f}"
                print(f"  {key:20s} {med:9.3f}  [{lo:9.3f}, {hi:9.3f}]{inj_str}")
    finally:
        if pool is not None:
            pool.terminate()


if __name__ == "__main__":
    main()
