#!/usr/bin/env python3
"""
Download official IGWN GWTC-2.1 / GWTC-3 PEDataRelease_mixed_cosmo.h5 files
from Zenodo (the exact posterior releases linked by GWOSC), extract true
medians and symmetric 90% credible intervals (5th, 50th, 95th percentiles)
from the canonical ``C01:Mixed`` posterior samples, and save them to
``PE/gwosc_reference.json``.

Zero hardcoded physics values: every number in PE/gwosc_reference.json is
computed straight from the official IGWN posterior samples and carries full
provenance (Zenodo record, filename, HDF5 group, sample count).

Usage:
    .venv/bin/python PE/fetch_gwosc_reference.py
    .venv/bin/python PE/fetch_gwosc_reference.py --keep-downloads
"""

import argparse
import json
import os
import shutil
import urllib.request
from pathlib import Path

import h5py
import numpy as np

PE_DIR = Path(__file__).resolve().parent
OUT_JSON = PE_DIR / "gwosc_reference.json"
CACHE_DIR = Path("/tmp/gwosc_pe_cache")

# Official IGWN Zenodo record IDs (v2 releases, same sources linked from GWOSC)
EVENTS = {
    "GW150914": {
        "zenodo_record": 6513631,
        "catalog": "GWTC-2.1",
        "filename": "IGWN-GWTC2p1-v2-GW150914_095045_PEDataRelease_mixed_cosmo.h5",
    },
    "GW190517_055101": {
        "zenodo_record": 6513631,
        "catalog": "GWTC-2.1",
        "filename": "IGWN-GWTC2p1-v2-GW190517_055101_PEDataRelease_mixed_cosmo.h5",
    },
    "GW190519_153544": {
        "zenodo_record": 6513631,
        "catalog": "GWTC-2.1",
        "filename": "IGWN-GWTC2p1-v2-GW190519_153544_PEDataRelease_mixed_cosmo.h5",
    },
    "GW190929_012149": {
        "zenodo_record": 6513631,
        "catalog": "GWTC-2.1",
        "filename": "IGWN-GWTC2p1-v2-GW190929_012149_PEDataRelease_mixed_cosmo.h5",
    },
    "GW191109_010717": {
        "zenodo_record": 8177023,
        "catalog": "GWTC-3",
        "filename": "IGWN-GWTC3p0-v2-GW191109_010717_PEDataRelease_mixed_cosmo.h5",
    },
    "GW200129_065458": {
        "zenodo_record": 8177023,
        "catalog": "GWTC-3",
        "filename": "IGWN-GWTC3p0-v2-GW200129_065458_PEDataRelease_mixed_cosmo.h5",
    },
}

PREFERRED_GROUPS = (
    "C01:Mixed",
    "C01:Mixed+XO4a",
    "C01:IMRPhenomXPHM",
    "C01:SEOBNRv4PHM",
)


def summarize_1d(arr):
    """Return [median, err_minus, err_plus] for the 90% equal-tailed CI (5th, 50th, 95th pct)."""
    vals = np.asarray(arr, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    lo, med, hi = np.percentile(vals, [5.0, 50.0, 95.0])
    return [round(float(med), 6), round(float(med - lo), 6), round(float(hi - med), 6)]


def fetch_zenodo_record(record_id: int) -> dict:
    url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/gwosc-ref"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path, expected_size: int | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        print(f"  [cache hit] {dest.name}")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  Downloading {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/gwosc-ref"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    print(f"  Downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def extract_event_stats(h5_path: Path, event_name: str, cfg: dict) -> dict:
    with h5py.File(h5_path, "r") as f:
        groups = [
            k for k in f.keys()
            if isinstance(f[k], h5py.Group) and "posterior_samples" in f[k]
        ]
        chosen = next((g for g in PREFERRED_GROUPS if g in groups), None)
        if chosen is None:
            raise RuntimeError(f"No posterior_samples group found in {h5_path}. Groups: {groups}")
        ps = f[chosen]["posterior_samples"]
        names = set(ps.dtype.names or ())

        required = ("chirp_mass", "mass_ratio", "luminosity_distance", "chi_eff", "chi_p")
        missing = [k for k in required if k not in names]
        if missing:
            raise RuntimeError(f"Missing columns {missing} in {h5_path}:{chosen}. Available sample: {sorted(names)[:25]}")

        mc = np.asarray(ps["chirp_mass"], dtype=np.float64)
        q_lvk = np.asarray(ps["mass_ratio"], dtype=np.float64)
        if np.median(q_lvk) > 1.0:
            q_sur = q_lvk
            q_lvk = 1.0 / q_sur
        else:
            q_sur = 1.0 / q_lvk
        dl = np.asarray(ps["luminosity_distance"], dtype=np.float64)
        chi_eff = np.asarray(ps["chi_eff"], dtype=np.float64)
        chi_p = np.asarray(ps["chi_p"], dtype=np.float64)

        entry = {
            "source": {
                "catalog": cfg["catalog"],
                "zenodo_record": cfg["zenodo_record"],
                "zenodo_url": f"https://zenodo.org/records/{cfg['zenodo_record']}",
                "filename": cfg["filename"],
                "group": chosen,
                "available_groups": sorted(groups),
                "n_samples": int(len(mc)),
                "ci_definition": "equal-tailed 90% CI [p50, p50-p05, p95-p50]",
            },
            "chirp_mass": summarize_1d(mc),
            "q_sur": summarize_1d(q_sur),
            "mass_ratio": summarize_1d(q_lvk),
            "luminosity_distance": summarize_1d(dl),
            "chi_eff": summarize_1d(chi_eff),
            "chi_p": summarize_1d(chi_p),
        }

        if "total_mass" in names:
            entry["total_mass"] = summarize_1d(ps["total_mass"])
        if "network_matched_filter_snr" in names:
            entry["network_snr"] = summarize_1d(ps["network_matched_filter_snr"])

        # Store per-waveform-approximant summary too (for transparency & Q&A)
        per_group = {}
        for g in sorted(groups):
            gps = f[g]["posterior_samples"]
            gnames = set(gps.dtype.names or ())
            if "chi_p" in gnames and "chi_eff" in gnames:
                per_group[g] = {
                    "n_samples": int(len(gps["chi_p"])),
                    "chi_eff": summarize_1d(gps["chi_eff"]),
                    "chi_p": summarize_1d(gps["chi_p"]),
                }
        entry["per_group_spins"] = per_group

    print(
        f"  [{event_name}] {chosen} (N={entry['source']['n_samples']:,}) | "
        f"Mc={entry['chirp_mass'][0]:.2f} | q={entry['q_sur'][0]:.2f} | "
        f"dL={entry['luminosity_distance'][0]:.0f} | "
        f"chi_eff={entry['chi_eff'][0]:+.2f} | "
        f"chi_p={entry['chi_p'][0]:.2f} (+{entry['chi_p'][2]:.2f}/-{entry['chi_p'][1]:.2f})"
    )
    return entry


def main():
    parser = argparse.ArgumentParser(description="Fetch real GWTC posterior reference stats from Zenodo/GWOSC.")
    parser.add_argument("--keep-downloads", action="store_true", help="Keep downloaded HDF5 files in /tmp/gwosc_pe_cache.")
    parser.add_argument("--out", default=str(OUT_JSON), help="Output JSON path (default: PE/gwosc_reference.json).")
    args = parser.parse_args()

    records_cache = {}
    results = {}

    for ev_name, cfg in EVENTS.items():
        print(f"\n=== {ev_name} ({cfg['catalog']}, Zenodo {cfg['zenodo_record']}) ===")
        rec_id = cfg["zenodo_record"]
        if rec_id not in records_cache:
            records_cache[rec_id] = fetch_zenodo_record(rec_id)
        files = {f["key"]: f for f in records_cache[rec_id].get("files", [])}
        finfo = files.get(cfg["filename"])
        if finfo is None:
            raise RuntimeError(f"File {cfg['filename']} not found in Zenodo record {rec_id}")
        dl_url = finfo["links"]["self"]
        local_h5 = download_file(dl_url, CACHE_DIR / cfg["filename"], expected_size=finfo.get("size"))
        results[ev_name] = extract_event_stats(local_h5, ev_name, cfg)
        if not args.keep_downloads and local_h5.exists():
            local_h5.unlink()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved real GWTC reference stats to: {out_path}")

    if not args.keep_downloads and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
