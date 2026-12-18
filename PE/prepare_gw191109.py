#!/usr/bin/env python3
"""
Download and prepare GWTC-3 glitch-subtracted strain + LVK PSDs for GW191109_010717.

Run this on the target/cluster machine (NOT locally if you want to keep data on the cluster):
    uv run python PE/prepare_gw191109.py

Outputs (matching REAL_EVENT_CONFIG in PE/run_pe.py):
    PE/data/GW191109_010717/H1_strain.txt   (2-col ASCII: time_s, strain at 2048 Hz)
    PE/data/GW191109_010717/L1_strain.txt
    PE/data/GW191109_010717/H1_psd.txt      (2-col ASCII: freq_Hz, psd)
    PE/data/GW191109_010717/L1_psd.txt
    PE/data/GW191109_010717/metadata.json

Data sources:
  - PSDs: GWTC-3 PE Data Release on Zenodo (record 8177023 / fallback 5546663)
  - Glitch-subtracted strain (default): GWTC-3 Glitch Modeling Release on Zenodo (record 5546680)
  - Fallback (--strain-source gwosc): GWOSC 4096 Hz HDF5 strain (NO glitch subtraction!)
"""

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import resample_poly

EVENT_NAME = "GW191109_010717"
TRIGGER_TIME = 1257296855.2
IFOS = ("H1", "L1")
TARGET_FS = 2048.0
WINDOW_HALF_S = 8.0  # Save [t0 - 8s, t0 + 8s] so 4s PE segment [t0 - 2s, t0 + 2s] sits cleanly inside

ZENODO_PE_RECORDS = (8177023, 5546663)       # GWTC-3 PE Data Release (v2, v1)
ZENODO_GLITCH_RECORDS = (5546680,)           # GWTC-3 Glitch modelling for events
GWOSC_EVENT_JSON = "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191109_010717/v1/"


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Aesur_ext-prepare-pe/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest}")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [downloading] {url}\n             -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Aesur_ext-prepare-pe/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
        total = resp.headers.get("Content-Length")
        total_mb = int(total) / 1e6 if total and total.isdigit() else None
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total_mb:
                print(f"\r    {done / 1e6:6.1f} / {total_mb:6.1f} MB", end="", flush=True)
    if total_mb:
        print()
    tmp.replace(dest)
    return dest


def zenodo_get_files(record_ids):
    """Fetch file list from the first reachable Zenodo record (following concept -> latest)."""
    last_err = None
    for rec_id in record_ids:
        url = f"https://zenodo.org/api/records/{rec_id}"
        try:
            meta = fetch_json(url)
            files = meta.get("files", [])
            if not files:
                latest_url = meta.get("links", {}).get("latest")
                if latest_url and latest_url != url:
                    meta = fetch_json(latest_url)
                    files = meta.get("files", [])
                    rec_id = meta.get("id", rec_id)
            if files:
                return rec_id, files
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not list files in Zenodo records {record_ids} (last error: {last_err})")


def zenodo_find_files(record_ids, predicate):
    rec_id, files = zenodo_get_files(record_ids)
    matches = [f for f in files if predicate(f.get("key", ""))]
    if not matches:
        keys = [f.get("key", "") for f in files]
        raise RuntimeError(
            f"No matching file in Zenodo record {rec_id}.\n"
            f"Available files ({len(keys)}): {keys[:25]}"
        )
    return rec_id, matches


# ---------------------------------------------------------------------------
# 1. PSDs from GWTC-3 PE Release HDF5
# ---------------------------------------------------------------------------
def prepare_psds(raw_dir: Path, out_dir: Path, pe_h5_override: str | None = None) -> dict:
    if pe_h5_override:
        pe_h5 = Path(pe_h5_override)
    else:
        rec_id, matches = zenodo_find_files(
            ZENODO_PE_RECORDS,
            lambda k: EVENT_NAME in k and k.endswith(".h5") and "PEDataRelease" in k,
        )
        # Prefer mixed_cosmo, then mixed_nocosmo, then first match
        matches.sort(key=lambda f: (0 if "mixed_cosmo" in f["key"] else (1 if "mixed_nocosmo" in f["key"] else 2)))
        chosen = matches[0]
        dl_url = chosen["links"]["self"]
        pe_h5 = download_file(dl_url, raw_dir / chosen["key"])
        print(f"  Using Zenodo record {rec_id}: {chosen['key']}")

    psd_info = {}
    with h5py.File(pe_h5, "r") as f:
        # Find any group containing psds/H1 and psds/L1 (e.g. C01:IMRPhenomXPHM or C01:Mixed)
        candidates = []
        for top_key in f.keys():
            grp = f[top_key]
            if isinstance(grp, h5py.Group) and "psds" in grp:
                if all(ifo in grp["psds"] for ifo in IFOS):
                    candidates.append(top_key)
        if not candidates:
            raise RuntimeError(f"No group with psds/{IFOS} found in {pe_h5}. Top keys: {list(f.keys())}")
        candidates.sort(key=lambda k: (0 if "IMRPhenomXPHM" in k else (1 if "Mixed" in k else 2)))
        group_name = candidates[0]
        print(f"  Extracting PSDs from HDF5 group '{group_name}/psds'")

        for ifo in IFOS:
            arr = np.asarray(f[group_name]["psds"][ifo], dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] < 2:
                raise RuntimeError(f"Unexpected PSD shape for {ifo}: {arr.shape}")
            freqs, psd = arr[:, 0], arr[:, 1]
            in_band = (freqs >= 20.0) & (freqs <= 896.0)
            if not np.all(np.isfinite(psd[in_band])) or np.any(psd[in_band] <= 0):
                raise RuntimeError(f"Non-finite or non-positive PSD values in [20, 896] Hz for {ifo}")
            out_path = out_dir / f"{ifo}_psd.txt"
            np.savetxt(out_path, np.column_stack([freqs, psd]), fmt="%.10e")
            psd_info[ifo] = {
                "path": str(out_path),
                "source_group": group_name,
                "n_bins": int(len(freqs)),
                "f_min": float(freqs[0]),
                "f_max": float(freqs[-1]),
            }
            print(f"  Wrote {out_path} ({len(freqs)} bins, df={freqs[1]-freqs[0]:.4f} Hz)")
    return psd_info


# ---------------------------------------------------------------------------
# 2. Glitch-subtracted Strain (Zenodo 5546680) or GWOSC fallback
# ---------------------------------------------------------------------------
def resample_and_save_strain(
    t0_series: float,
    dt: float,
    strain: np.ndarray,
    out_path: Path,
    target_fs: float = TARGET_FS,
) -> dict:
    fs_in = 1.0 / dt
    # Slice [TRIGGER_TIME - WINDOW_HALF_S - 2, TRIGGER_TIME + WINDOW_HALF_S + 2] before resampling
    pad_s = 2.0
    i_start = max(0, int(np.floor((TRIGGER_TIME - WINDOW_HALF_S - pad_s - t0_series) * fs_in)))
    i_end = min(len(strain), int(np.ceil((TRIGGER_TIME + WINDOW_HALF_S + pad_s - t0_series) * fs_in)))
    seg = np.asarray(strain[i_start:i_end], dtype=np.float64)
    seg_t0 = t0_series + i_start * dt

    if not np.all(np.isfinite(seg)):
        raise RuntimeError(f"Non-finite strain samples around trigger time in {out_path.name}")

    ratio = fs_in / target_fs
    if abs(ratio - 1.0) < 1e-6:
        seg_rs = seg
    elif abs(ratio - round(ratio)) < 1e-6 and round(ratio) >= 2:
        down = int(round(ratio))
        # Ensure length divisible by down for exact alignment
        n_trim = (len(seg) // down) * down
        seg_rs = resample_poly(seg[:n_trim], up=1, down=down)
    else:
        raise RuntimeError(f"Unsupported input sampling rate {fs_in} Hz for target {target_fs} Hz")

    t_rs = seg_t0 + np.arange(len(seg_rs), dtype=np.float64) / target_fs
    keep = (t_rs >= TRIGGER_TIME - WINDOW_HALF_S) & (t_rs <= TRIGGER_TIME + WINDOW_HALF_S)
    t_out, h_out = t_rs[keep], seg_rs[keep]

    np.savetxt(out_path, np.column_stack([t_out, h_out]), fmt="%.9f %.12e")
    print(
        f"  Wrote {out_path} ({len(t_out)} samples @ {target_fs:.0f} Hz, "
        f"t=[{t_out[0]:.3f}, {t_out[-1]:.3f}])"
    )
    return {
        "path": str(out_path),
        "fs_in": float(fs_in),
        "fs_out": float(target_fs),
        "t_start": float(t_out[0]),
        "t_end": float(t_out[-1]),
        "n_samples": int(len(t_out)),
    }


def _list_gwf_channels(gwf_path: Path) -> list[str]:
    # Try gwpy first, then lalframe (included in lalsuite on PyPI)
    try:
        from gwpy.io.gwf import iter_channel_names
        return list(iter_channel_names(str(gwf_path)))
    except Exception:
        pass
    try:
        import lalframe
        frfile = lalframe.FrFileOpen(str(gwf_path))
        toc = lalframe.FrTOCReadFull(frfile)
        names = []
        for getter in ("proc", "adc", "sim"):
            n = getattr(toc, f"n{getter}", 0)
            arr = getattr(toc, f"{getter}_name", None)
            if n and arr is not None:
                names.extend(str(arr[i]) for i in range(n))
        if names:
            return names
    except Exception:
        pass
    raise RuntimeError(
        f"Cannot list channels in {gwf_path.name}. Install lalsuite + gwpy:\n"
        "    uv pip install lalsuite gwpy"
    )


def _read_gwf_channel(gwf_path: Path, channel: str):
    from gwpy.timeseries import TimeSeries
    for kwargs in ({}, {"format": "gwf.lalframe"}):
        try:
            ts = TimeSeries.read(str(gwf_path), channel, **kwargs)
            return float(ts.t0.value), float(ts.dt.value), np.asarray(ts.value, dtype=np.float64)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(
        f"Failed to read channel '{channel}' from {gwf_path.name}: {last_exc}\n"
        "Ensure lalsuite is installed: uv pip install lalsuite gwpy"
    )


def read_gwf_glitch_subtracted(gwf_path: Path, ifo: str):
    channels = _list_gwf_channels(gwf_path)
    print(f"  Channels in {gwf_path.name}: {channels}")

    # Prefer explicit glitch-subtracted channel (e.g. *_T1700406_v4 or *_glitch_subtracted / *_DEGLITCH*)
    ifo_ch = [c for c in channels if c.startswith(f"{ifo}:")]
    sub_ch = [c for c in ifo_ch if any(tag in c.upper() for tag in ("T1700406", "SUBTRACT", "DEGLITCH"))]
    glitch_ch = [c for c in ifo_ch if "GLITCH" in c.upper() and c not in sub_ch]
    raw_ch = [c for c in ifo_ch if c not in sub_ch and c not in glitch_ch]

    if sub_ch:
        ch = sub_ch[0]
        print(f"  Reading glitch-subtracted channel: {ch}")
        t0, dt, h = _read_gwf_channel(gwf_path, ch)
        return t0, dt, h, ch
    if raw_ch and glitch_ch:
        print(f"  Subtracting {glitch_ch[0]} from {raw_ch[0]}")
        t0_r, dt_r, h_r = _read_gwf_channel(gwf_path, raw_ch[0])
        _, _, h_g = _read_gwf_channel(gwf_path, glitch_ch[0])
        return t0_r, dt_r, h_r - h_g, f"{raw_ch[0]} - {glitch_ch[0]}"
    if len(ifo_ch) == 1:
        ch = ifo_ch[0]
        print(f"  Reading sole {ifo} channel: {ch}")
        t0, dt, h = _read_gwf_channel(gwf_path, ch)
        return t0, dt, h, ch
    raise RuntimeError(f"Could not identify glitch-subtracted channel for {ifo} in {channels}")


def read_gwosc_hdf5(h5_path: Path):
    with h5py.File(h5_path, "r") as f:
        ds = f["strain"]["Strain"]
        strain = np.asarray(ds[()], dtype=np.float64)
        t0 = float(ds.attrs["Xstart"])
        dt = float(ds.attrs["Xspacing"])
    return t0, dt, strain


def _matches_event(name: str) -> bool:
    u = name.upper()
    if EVENT_NAME.upper() in u or "191109" in u or "1257296" in u:
        return True
    # Match standard LIGO frame naming: *-<gps_start>-<duration>.gwf covering TRIGGER_TIME
    m = re.search(r"-(\d{9,10})-(\d+)\.(?:gwf|hdf5|h5)$", name, re.IGNORECASE)
    if m:
        t_start = float(m.group(1))
        dur = float(m.group(2))
        if t_start <= TRIGGER_TIME <= t_start + dur:
            return True
    return False


def _prepare_single_ifo_gwosc(raw_dir: Path, out_dir: Path, ifo: str, strain_entries: list) -> dict:
    cands = [
        s for s in strain_entries
        if s.get("detector") == ifo
        and s.get("format") == "hdf5"
        and s.get("sampling_rate") in (4096, 16384)
    ]
    cands.sort(key=lambda s: (s.get("sampling_rate", 99999), s.get("duration", 99999)))
    if not cands:
        raise RuntimeError(f"No HDF5 strain found on GWOSC for {ifo}")
    chosen = cands[0]
    url = chosen["url"]
    fname = os.path.basename(url)
    h5_path = download_file(url, raw_dir / fname)
    t0, dt, h = read_gwosc_hdf5(h5_path)
    info = resample_and_save_strain(t0, dt, h, out_dir / f"{ifo}_strain.txt")
    info["source_file"] = str(h5_path)
    info["glitch_subtracted"] = False
    return info


def prepare_strain_zenodo_glitch(raw_dir: Path, out_dir: Path) -> dict:
    rec_id, all_files = zenodo_get_files(ZENODO_GLITCH_RECORDS)
    matches = [f for f in all_files if _matches_event(f.get("key", ""))]
    if not matches:
        matches = [
            f for f in all_files
            if f.get("key", "").endswith((".tar.gz", ".tgz", ".tar", ".zip"))
        ]
    if not matches:
        keys = [f.get("key", "") for f in all_files]
        raise RuntimeError(
            f"No GW191109 / archive file found in Zenodo record {rec_id}.\n"
            f"Available files ({len(keys)}): {keys[:25]}"
        )
    print(f"  Found {len(matches)} file(s) in Zenodo glitch record {rec_id}: {[m['key'] for m in matches]}")

    local_files = []
    for m in matches:
        p = download_file(m["links"]["self"], raw_dir / m["key"])
        if p.name.endswith((".tar.gz", ".tgz", ".tar")):
            extract_dir = raw_dir / p.stem.replace(".tar", "")
            if not extract_dir.exists():
                with tarfile.open(p, "r:*") as tf:
                    tf.extractall(extract_dir)
            extracted = (
                sorted(extract_dir.rglob("*.gwf"))
                + sorted(extract_dir.rglob("*.hdf5"))
                + sorted(extract_dir.rglob("*.h5"))
            )
            ev_files = [f for f in extracted if _matches_event(str(f))]
            local_files.extend(ev_files if ev_files else extracted)
        else:
            local_files.append(p)

    gwosc_entries = None
    strain_info = {}
    for ifo in IFOS:
        ifo_files = [p for p in local_files if ifo in p.name]
        if not ifo_files:
            print(f"  No glitch-subtracted file for {ifo} in Zenodo {rec_id}; fetching {ifo} from GWOSC...")
            if gwosc_entries is None:
                meta = fetch_json(GWOSC_EVENT_JSON)
                ev = next(iter(meta["events"].values()))
                gwosc_entries = ev.get("strain", [])
            strain_info[ifo] = _prepare_single_ifo_gwosc(raw_dir, out_dir, ifo, gwosc_entries)
            continue
        ifo_files.sort(key=lambda p: (0 if p.suffix == ".gwf" else 1, p.name))
        src = ifo_files[0]
        if src.suffix == ".gwf":
            t0, dt, h, ch = read_gwf_glitch_subtracted(src, ifo)
        else:
            t0, dt, h = read_gwosc_hdf5(src)
            ch = "strain/Strain"
        info = resample_and_save_strain(t0, dt, h, out_dir / f"{ifo}_strain.txt")
        info["source_file"] = str(src)
        info["channel"] = ch
        info["glitch_subtracted"] = True
        strain_info[ifo] = info
    return strain_info


def prepare_strain_gwosc(raw_dir: Path, out_dir: Path) -> dict:
    print("  WARNING: Using raw GWOSC HDF5 strain (NOT BayesWave glitch-subtracted).")
    meta = fetch_json(GWOSC_EVENT_JSON)
    events = meta.get("events", {})
    if not events:
        raise RuntimeError(f"No events returned by {GWOSC_EVENT_JSON}")
    ev = next(iter(events.values()))
    strain_entries = ev.get("strain", [])

    strain_info = {}
    for ifo in IFOS:
        strain_info[ifo] = _prepare_single_ifo_gwosc(raw_dir, out_dir, ifo, strain_entries)
    return strain_info


def main():
    parser = argparse.ArgumentParser(description="Prepare GW191109_010717 strain & PSDs for PE/run_pe.py.")
    parser.add_argument(
        "--outdir",
        default="PE/data/GW191109_010717",
        help="Output directory for prepared ASCII files (default: PE/data/GW191109_010717).",
    )
    parser.add_argument(
        "--strain-source",
        choices=["zenodo_glitch", "gwosc"],
        default="zenodo_glitch",
        help="Strain source: 'zenodo_glitch' (BayesWave glitch-subtracted, recommended) or 'gwosc' (raw HDF5).",
    )
    parser.add_argument(
        "--pe-h5",
        default=None,
        help="Optional path to an already-downloaded GW191109_010717 PEDataRelease HDF5 (skips PE download).",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep raw downloaded HDF5/GWF files in <outdir>/raw (default: keep them cached).",
    )
    args = parser.parse_args()

    out_dir = Path(args.outdir)
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Preparing LVK PSDs for {EVENT_NAME}...")
    psd_info = prepare_psds(raw_dir, out_dir, pe_h5_override=args.pe_h5)

    print(f"[2/2] Preparing {IFOS} strain ({args.strain_source}) for {EVENT_NAME}...")
    if args.strain_source == "zenodo_glitch":
        strain_info = prepare_strain_zenodo_glitch(raw_dir, out_dir)
    else:
        strain_info = prepare_strain_gwosc(raw_dir, out_dir)

    metadata = {
        "event_name": EVENT_NAME,
        "trigger_time": TRIGGER_TIME,
        "ifos": list(IFOS),
        "sampling_frequency": TARGET_FS,
        "strain_source": args.strain_source,
        "psds": psd_info,
        "strain": strain_info,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"\nDone. Metadata written to {meta_path}")
    print("Next: run PE on the cluster with:")
    print("  uv run python -u PE/run_pe.py --mode real --model finetuned_sxs --sampler nessai --device cuda")


if __name__ == "__main__":
    main()
