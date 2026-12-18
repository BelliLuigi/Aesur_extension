#!/usr/bin/env python3
"""
Download and prepare real LVK strain + PSDs for the 6 benchmark BBH events.

Run on the target/cluster machine (NOT locally if keeping data on the cluster):
    uv run python PE/prepare_real_events.py --all
    uv run python PE/prepare_real_events.py --event GW150914 GW200129_065458

Outputs per event (matching PE/run_pe.py --mode real --event <EVENT>):
    PE/data/<EVENT>/<IFO>_strain.txt   (2-col ASCII: time_s, strain at 2048 Hz)
    PE/data/<EVENT>/<IFO>_psd.txt      (2-col ASCII: freq_Hz, psd)
    PE/data/<EVENT>/metadata.json
"""

import argparse
import json
import os
import re
import tarfile
import urllib.request
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import resample_poly, welch

TARGET_FS = 2048.0
WINDOW_HALF_S = 8.0  # [t0 - 8s, t0 + 8s] comfortably covers 4s PE segment [t0 - 2s, t0 + 2s]

ZENODO_GWTC2P1_PE = (6513631,)
ZENODO_GWTC3_PE = (8177023, 5546663)
ZENODO_GWTC3_GLITCH = (5546680,)
GWTC1_GW150914_PSD_URL = "https://dcc.ligo.org/public/0158/P1900011/001/GWTC1_GW150914_PSDs.dat"

EVENTS = {
    "GW150914": {
        "trigger_time": 1126259462.4,
        "ifos": ("H1", "L1"),
        "gwosc_catalogs": ("GWTC-1-confident",),
        "psd_source": "gwtc1_dcc",
        "glitch_records": (),
    },
    "GW190517_055101": {
        "trigger_time": 1242107479.8,
        "ifos": ("H1", "L1", "V1"),
        "gwosc_catalogs": ("GWTC-2.1-confident", "GWTC-2"),
        "psd_source": "zenodo_pe",
        "pe_records": ZENODO_GWTC2P1_PE,
        "glitch_records": (),
    },
    "GW190519_153544": {
        "trigger_time": 1242315362.4,
        "ifos": ("H1", "L1", "V1"),
        "gwosc_catalogs": ("GWTC-2.1-confident", "GWTC-2"),
        "psd_source": "zenodo_pe",
        "pe_records": ZENODO_GWTC2P1_PE,
        "glitch_records": (),
    },
    "GW190929_012149": {
        "trigger_time": 1253755327.5,
        "ifos": ("H1", "L1", "V1"),
        "gwosc_catalogs": ("GWTC-2.1-confident", "GWTC-2"),
        "psd_source": "zenodo_pe",
        "pe_records": ZENODO_GWTC2P1_PE,
        "glitch_records": (),
    },
    "GW191109_010717": {
        "trigger_time": 1257296855.2,
        "ifos": ("H1", "L1"),
        "gwosc_catalogs": ("GWTC-3-confident",),
        "psd_source": "zenodo_pe",
        "pe_records": ZENODO_GWTC3_PE,
        "glitch_records": ZENODO_GWTC3_GLITCH,
    },
    "GW200129_065458": {
        "trigger_time": 1264316116.4,
        "ifos": ("H1", "L1", "V1"),
        "gwosc_catalogs": ("GWTC-3-confident",),
        "psd_source": "zenodo_pe",
        "pe_records": ZENODO_GWTC3_PE,
        "glitch_records": ZENODO_GWTC3_GLITCH,
    },
}


def fetch_gwosc_event(event_name: str, catalogs: tuple[str, ...]) -> dict:
    """Query GWOSC eventapi JSON trying common version numbers so version bumps never 404."""
    last_err = None
    for cat in catalogs:
        for ver in ("v3", "v2", "v1"):
            url = f"https://gwosc.org/eventapi/json/{cat}/{event_name}/{ver}/"
            try:
                meta = fetch_json(url)
                events = meta.get("events", {})
                if events:
                    print(f"  Using GWOSC metadata: {url}")
                    return next(iter(events.values()))
            except Exception as exc:
                last_err = exc
    raise RuntimeError(f"Could not fetch GWOSC JSON for {event_name} in {catalogs} (last error: {last_err})")


# ---------------------------------------------------------------------------
# HTTP / Zenodo helpers
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# PSD preparation
# ---------------------------------------------------------------------------
def _validate_and_save_psd(freqs: np.ndarray, psd: np.ndarray, out_path: Path, ifo: str, source: str) -> dict:
    in_band = (freqs >= 20.0) & (freqs <= 896.0)
    if not np.any(in_band) or not np.all(np.isfinite(psd[in_band])) or np.any(psd[in_band] <= 0):
        raise RuntimeError(f"Invalid PSD values in [20, 896] Hz for {ifo} (source={source})")
    np.savetxt(out_path, np.column_stack([freqs, psd]), fmt="%.10e")
    print(f"  Wrote {out_path} ({len(freqs)} bins, df={freqs[1] - freqs[0]:.4f} Hz)")
    return {
        "path": str(out_path),
        "source": source,
        "n_bins": int(len(freqs)),
        "f_min": float(freqs[0]),
        "f_max": float(freqs[-1]),
    }


def prepare_psds_zenodo(event_name: str, ev_cfg: dict, raw_dir: Path, out_dir: Path) -> dict:
    ifos = ev_cfg["ifos"]
    rec_id, files = zenodo_get_files(ev_cfg["pe_records"])
    matches = [
        f for f in files
        if event_name in f.get("key", "") and f.get("key", "").endswith(".h5") and "PEDataRelease" in f.get("key", "")
    ]
    if not matches:
        keys = [f.get("key", "") for f in files if event_name in f.get("key", "")]
        raise RuntimeError(f"No PEDataRelease .h5 for {event_name} in Zenodo {rec_id}. Matches: {keys}")
    matches.sort(key=lambda f: (0 if "mixed_cosmo" in f["key"] else (1 if "mixed_nocosmo" in f["key"] else 2)))
    chosen = matches[0]
    pe_h5 = download_file(chosen["links"]["self"], raw_dir / chosen["key"])
    print(f"  Using Zenodo record {rec_id}: {chosen['key']}")

    psd_info = {}
    with h5py.File(pe_h5, "r") as f:
        candidates = [
            k for k in f.keys()
            if isinstance(f[k], h5py.Group) and "psds" in f[k] and all(ifo in f[k]["psds"] for ifo in ifos)
        ]
        if not candidates:
            raise RuntimeError(f"No group with psds/{ifos} in {pe_h5}. Top keys: {list(f.keys())}")
        candidates.sort(key=lambda k: (0 if "IMRPhenomXPHM" in k else (1 if "Mixed" in k else 2)))
        group_name = candidates[0]
        print(f"  Extracting PSDs from HDF5 group '{group_name}/psds'")
        for ifo in ifos:
            arr = np.asarray(f[group_name]["psds"][ifo], dtype=np.float64)
            psd_info[ifo] = _validate_and_save_psd(
                arr[:, 0], arr[:, 1], out_dir / f"{ifo}_psd.txt", ifo, f"zenodo:{rec_id}:{group_name}"
            )
    return psd_info


def prepare_psds_gwtc1_gw150914(event_name: str, ev_cfg: dict, raw_dir: Path, out_dir: Path) -> dict:
    """Download official GWTC-1 PSDs from LIGO DCC P1900011, with Welch fallback from GWOSC 4096s strain."""
    try:
        dat_path = download_file(GWTC1_GW150914_PSD_URL, raw_dir / "GWTC1_GW150914_PSDs.dat")
        try:
            arr = np.loadtxt(dat_path)
        except ValueError:
            arr = np.loadtxt(dat_path, skiprows=1)
        if arr.ndim == 2 and arr.shape[1] >= 3:
            freqs = arr[:, 0]
            psd_info = {
                "H1": _validate_and_save_psd(freqs, arr[:, 1], out_dir / "H1_psd.txt", "H1", "dcc:P1900011"),
                "L1": _validate_and_save_psd(freqs, arr[:, 2], out_dir / "L1_psd.txt", "L1", "dcc:P1900011"),
            }
            return psd_info
    except Exception as exc:
        print(f"  DCC PSD download failed ({exc}); computing Welch PSD from GWOSC 4096 s strain...")

    # Fallback: Welch PSD (4s Hann segments, df=0.25 Hz) on GWOSC 4096 s strain excluding [-8s, +8s] around merger
    ev = fetch_gwosc_event(event_name, ev_cfg["gwosc_catalogs"])
    strain_entries = ev.get("strain", [])
    t_trig = ev_cfg["trigger_time"]
    psd_info = {}
    for ifo in ev_cfg["ifos"]:
        cands = [
            s for s in strain_entries
            if s.get("detector") == ifo and s.get("format") == "hdf5" and s.get("sampling_rate") == 4096
        ]
        cands.sort(key=lambda s: -s.get("duration", 0))  # prefer 4096 s file
        h5_path = download_file(cands[0]["url"], raw_dir / os.path.basename(cands[0]["url"]))
        t0, dt, h = read_gwosc_hdf5(h5_path)
        fs = 1.0 / dt
        # Use clean off-source block before the event (up to 1024 s)
        i_end = max(0, int((t_trig - 16.0 - t0) * fs))
        i_start = max(0, i_end - int(1024.0 * fs))
        seg = h[i_start:i_end]
        seg = seg[np.isfinite(seg)]
        freqs, pxx = welch(seg, fs=fs, nperseg=int(4.0 * fs), average="median")
        psd_info[ifo] = _validate_and_save_psd(freqs, pxx, out_dir / f"{ifo}_psd.txt", ifo, "gwosc:welch_4s")
    return psd_info


# ---------------------------------------------------------------------------
# Strain preparation (Zenodo BayesWave glitch-subtracted + GWOSC HDF5)
# ---------------------------------------------------------------------------
def resample_and_save_strain(
    t0_series: float,
    dt: float,
    strain: np.ndarray,
    trigger_time: float,
    out_path: Path,
    target_fs: float = TARGET_FS,
) -> dict:
    fs_in = 1.0 / dt
    pad_s = 2.0
    i_start = max(0, int(np.floor((trigger_time - WINDOW_HALF_S - pad_s - t0_series) * fs_in)))
    i_end = min(len(strain), int(np.ceil((trigger_time + WINDOW_HALF_S + pad_s - t0_series) * fs_in)))
    seg = np.asarray(strain[i_start:i_end], dtype=np.float64)
    seg_t0 = t0_series + i_start * dt

    if not np.all(np.isfinite(seg)):
        raise RuntimeError(f"Non-finite strain samples around trigger time in {out_path.name}")

    ratio = fs_in / target_fs
    if abs(ratio - 1.0) < 1e-6:
        seg_rs = seg
    elif abs(ratio - round(ratio)) < 1e-6 and round(ratio) >= 2:
        down = int(round(ratio))
        n_trim = (len(seg) // down) * down
        seg_rs = resample_poly(seg[:n_trim], up=1, down=down)
    else:
        raise RuntimeError(f"Unsupported input sampling rate {fs_in} Hz for target {target_fs} Hz")

    t_rs = seg_t0 + np.arange(len(seg_rs), dtype=np.float64) / target_fs
    keep = (t_rs >= trigger_time - WINDOW_HALF_S) & (t_rs <= trigger_time + WINDOW_HALF_S)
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
    raise RuntimeError(f"Cannot list channels in {gwf_path.name}. Install lalsuite + gwpy.")


def _read_gwf_channel(gwf_path: Path, channel: str):
    from gwpy.timeseries import TimeSeries
    last_exc = None
    for kwargs in ({}, {"format": "gwf.lalframe"}):
        try:
            ts = TimeSeries.read(str(gwf_path), channel, **kwargs)
            return float(ts.t0.value), float(ts.dt.value), np.asarray(ts.value, dtype=np.float64)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Failed to read '{channel}' from {gwf_path.name}: {last_exc}")


def read_gwf_glitch_subtracted(gwf_path: Path, ifo: str):
    channels = _list_gwf_channels(gwf_path)
    print(f"  Channels in {gwf_path.name}: {channels}")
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


def _matches_event_frame(name: str, event_name: str, trigger_time: float) -> bool:
    u = name.upper()
    if event_name.upper() in u:
        return True
    m = re.search(r"-(\d{9,10})-(\d+)\.(?:gwf|hdf5|h5)$", name, re.IGNORECASE)
    if m:
        t_start = float(m.group(1))
        dur = float(m.group(2))
        if t_start <= trigger_time <= t_start + dur:
            return True
    return False


def _prepare_single_ifo_gwosc(
    raw_dir: Path, out_dir: Path, ifo: str, trigger_time: float, strain_entries: list
) -> dict:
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
    h5_path = download_file(chosen["url"], raw_dir / os.path.basename(chosen["url"]))
    t0, dt, h = read_gwosc_hdf5(h5_path)
    info = resample_and_save_strain(t0, dt, h, trigger_time, out_dir / f"{ifo}_strain.txt")
    info["source_file"] = str(h5_path)
    info["glitch_subtracted"] = False
    return info


def prepare_strain(
    event_name: str, ev_cfg: dict, raw_dir: Path, out_dir: Path, use_glitch: bool = True
) -> dict:
    trigger_time = ev_cfg["trigger_time"]
    ifos = ev_cfg["ifos"]
    local_glitch_files = []

    if use_glitch and ev_cfg.get("glitch_records"):
        rec_id, all_files = zenodo_get_files(ev_cfg["glitch_records"])
        matches = [f for f in all_files if _matches_event_frame(f.get("key", ""), event_name, trigger_time)]
        if matches:
            print(f"  Found {len(matches)} glitch-subtracted file(s) in Zenodo {rec_id}: {[m['key'] for m in matches]}")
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
                    ev_files = [f for f in extracted if _matches_event_frame(str(f), event_name, trigger_time)]
                    local_glitch_files.extend(ev_files if ev_files else extracted)
                else:
                    local_glitch_files.append(p)

    gwosc_entries = None
    strain_info = {}
    for ifo in ifos:
        ifo_files = [p for p in local_glitch_files if ifo in p.name]
        if ifo_files:
            ifo_files.sort(key=lambda p: (0 if p.suffix == ".gwf" else 1, p.name))
            src = ifo_files[0]
            if src.suffix == ".gwf":
                t0, dt, h, ch = read_gwf_glitch_subtracted(src, ifo)
            else:
                t0, dt, h = read_gwosc_hdf5(src)
                ch = "strain/Strain"
            info = resample_and_save_strain(t0, dt, h, trigger_time, out_dir / f"{ifo}_strain.txt")
            info["source_file"] = str(src)
            info["channel"] = ch
            info["glitch_subtracted"] = True
            strain_info[ifo] = info
        else:
            if gwosc_entries is None:
                ev = fetch_gwosc_event(event_name, ev_cfg["gwosc_catalogs"])
                gwosc_entries = ev.get("strain", [])
            strain_info[ifo] = _prepare_single_ifo_gwosc(raw_dir, out_dir, ifo, trigger_time, gwosc_entries)
    return strain_info


def prepare_event(event_name: str, data_root: Path, use_glitch: bool = True):
    ev_cfg = EVENTS[event_name]
    out_dir = data_root / event_name
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Preparing {event_name} (t0={ev_cfg['trigger_time']}, ifos={ev_cfg['ifos']}) ===")
    print("[1/2] PSDs...")
    if ev_cfg["psd_source"] == "gwtc1_dcc":
        psd_info = prepare_psds_gwtc1_gw150914(event_name, ev_cfg, raw_dir, out_dir)
    else:
        psd_info = prepare_psds_zenodo(event_name, ev_cfg, raw_dir, out_dir)

    print("[2/2] Strain...")
    strain_info = prepare_strain(event_name, ev_cfg, raw_dir, out_dir, use_glitch=use_glitch)

    metadata = {
        "event_name": event_name,
        "trigger_time": ev_cfg["trigger_time"],
        "ifos": list(ev_cfg["ifos"]),
        "sampling_frequency": TARGET_FS,
        "psds": psd_info,
        "strain": strain_info,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Done: {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare real LVK events for PE/run_pe.py.")
    parser.add_argument(
        "--event",
        nargs="+",
        choices=list(EVENTS.keys()),
        default=None,
        help="One or more event names to prepare.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Prepare all 6 benchmark real events.",
    )
    parser.add_argument(
        "--data-root",
        default="PE/data",
        help="Root directory for prepared event folders (default: PE/data).",
    )
    parser.add_argument(
        "--no-glitch-sub",
        action="store_true",
        help="Skip Zenodo glitch-subtracted frames and use raw GWOSC HDF5 for all IFOs.",
    )
    args = parser.parse_args()

    if not args.all and not args.event:
        parser.error("Specify --all or --event <NAME ...>")

    selected = list(EVENTS.keys()) if args.all else args.event
    data_root = Path(args.data_root)
    for ev in selected:
        prepare_event(ev, data_root, use_glitch=not args.no_glitch_sub)

    print(f"\nPrepared {len(selected)} event(s) under {data_root}.")


if __name__ == "__main__":
    main()
