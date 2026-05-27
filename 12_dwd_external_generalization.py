from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


BASE_URL = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/1_minute/precipitation"
META_URL = f"{BASE_URL}/recent/ein_min_rr_Beschreibung_Stationen.txt"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="External short replication on DWD 1-minute precipitation (2023-2024)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper 1/results"),
        help="Directory for output artifacts.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("paper 1/data/dwd_rr_1min"),
        help="Cache directory for downloaded zip files and normalized station parquet files.",
    )
    parser.add_argument(
        "--years",
        type=str,
        default="2023,2024",
        help="Comma-separated years to replicate.",
    )
    parser.add_argument(
        "--n-stations",
        type=int,
        default=30,
        help="Target number of stations after availability filtering.",
    )
    parser.add_argument(
        "--candidate-pool",
        type=int,
        default=40,
        help="Initial number of spatially spread candidates to evaluate before expanding.",
    )
    parser.add_argument(
        "--availability-threshold",
        type=float,
        default=0.98,
        help="Minimum availability ratio in [0,1] over the requested period.",
    )
    parser.add_argument(
        "--download-workers",
        type=int,
        default=8,
        help="Parallel workers for zip downloads.",
    )
    parser.add_argument(
        "--force-redownload",
        action="store_true",
        help="Re-download zip files even when present in cache.",
    )
    return parser


def parse_int_list(raw: str) -> list[int]:
    vals: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            vals.append(int(token))
    return vals


def fetch_text(url: str, timeout: int = 60) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        data = response.read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def parse_station_metadata(text: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or not s[0].isdigit():
            continue
        parts = s.split()
        if len(parts) < 6:
            continue
        try:
            st = parts[0].zfill(5)
            von = parts[1]
            bis = parts[2]
            lat = float(parts[4])
            lon = float(parts[5])
        except Exception:
            continue
        rows.append(
            {
                "st": st,
                "von": von,
                "bis": bis,
                "lat": lat,
                "lon": lon,
            }
        )
    out = pd.DataFrame(rows).drop_duplicates(subset=["st"], keep="last").reset_index(drop=True)
    return out


def list_year_files(year: int) -> dict[str, list[str]]:
    year_url = f"{BASE_URL}/historical/{year}/"
    html = fetch_text(year_url)
    matches = re.findall(
        r'href="(1minutenwerte_nieder_(\d{5})_\d{8}_\d{8}_hist\.zip)"',
        html,
        flags=re.IGNORECASE,
    )
    by_station: dict[str, list[str]] = {}
    for filename, st in matches:
        by_station.setdefault(st, []).append(filename)
    for st in by_station:
        by_station[st] = sorted(set(by_station[st]))
    return by_station


def station_month_count(files: Iterable[str]) -> int:
    months: set[str] = set()
    rgx = re.compile(r"1minutenwerte_nieder_\d{5}_(\d{8})_\d{8}_hist\.zip", flags=re.IGNORECASE)
    for f in files:
        m = rgx.match(f)
        if m:
            months.add(m.group(1)[:6])
    return len(months)


def _coords_for_distance(df: pd.DataFrame) -> np.ndarray:
    lat = df["lat"].to_numpy(dtype=np.float64)
    lon = df["lon"].to_numpy(dtype=np.float64)
    lat_ref = float(np.nanmean(lat))
    x = lon * np.cos(np.deg2rad(lat_ref))
    y = lat
    return np.column_stack([x, y])


def spatial_rank(df: pd.DataFrame, priority_col: str) -> list[str]:
    if df.empty:
        return []
    x = _coords_for_distance(df)
    n = len(df)
    p = df[priority_col].to_numpy(dtype=np.float64)
    p = np.where(np.isfinite(p), p, np.nanmin(p))
    p_min = float(np.nanmin(p))
    p_max = float(np.nanmax(p))
    p_norm = np.zeros_like(p) if (p_max <= p_min) else (p - p_min) / (p_max - p_min)

    remaining = np.arange(n, dtype=np.int64)
    seed = int(np.argmax(p_norm))
    rank_idx: list[int] = [seed]
    remaining = remaining[remaining != seed]
    min_d2 = np.full(n, np.inf, dtype=np.float64)

    while remaining.size > 0:
        last = rank_idx[-1]
        d2 = np.sum((x[remaining] - x[last]) ** 2, axis=1)
        min_d2[remaining] = np.minimum(min_d2[remaining], d2)
        score = min_d2[remaining] + 0.05 * p_norm[remaining]
        pick = int(remaining[int(np.argmax(score))])
        rank_idx.append(pick)
        remaining = remaining[remaining != pick]

    return df.iloc[rank_idx]["st"].astype(str).tolist()


def download_one(url: str, dest: Path, force: bool = False, timeout: int = 120) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=timeout) as response, tmp.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    tmp.replace(dest)


def parse_station_zip(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        txt_names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
        if not txt_names:
            return pd.DataFrame(columns=["st", "start_sec", "end_sec", "precip_mm"])
        with zf.open(txt_names[0]) as fh:
            df = pd.read_csv(fh, sep=";", dtype=str)

    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    needed = {"STATIONS_ID", "MESS_DATUM_BEGINN", "MESS_DATUM_ENDE", "RS_01"}
    if not needed.issubset(set(df.columns)):
        return pd.DataFrame(columns=["st", "start_sec", "end_sec", "precip_mm"])

    st = df["STATIONS_ID"].astype(str).str.strip().str.zfill(5)
    start = pd.to_datetime(
        df["MESS_DATUM_BEGINN"].astype(str).str.strip(),
        format="%Y%m%d%H%M",
        errors="coerce",
        utc=True,
    )
    end = pd.to_datetime(
        df["MESS_DATUM_ENDE"].astype(str).str.strip(),
        format="%Y%m%d%H%M",
        errors="coerce",
        utc=True,
    )
    precip = pd.to_numeric(df["RS_01"].astype(str).str.strip(), errors="coerce")

    valid_ts = start.notna() & end.notna()
    if not valid_ts.any():
        return pd.DataFrame(columns=["st", "start_sec", "end_sec", "precip_mm"])

    st_v = st.loc[valid_ts].to_numpy(dtype=str)
    start_sec = (start.loc[valid_ts].astype("int64").to_numpy(dtype=np.int64) // 1_000_000_000).astype(np.int64)
    # End timestamp is inclusive in DWD files; convert to exclusive bound by +60 seconds.
    end_sec = (end.loc[valid_ts].astype("int64").to_numpy(dtype=np.int64) // 1_000_000_000 + 60).astype(np.int64)
    p = precip.loc[valid_ts].to_numpy(dtype=np.float64)
    p[(~np.isfinite(p)) | (p < 0)] = np.nan

    out = pd.DataFrame(
        {
            "st": st_v,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "precip_mm": p,
        }
    )
    out = out[out["end_sec"] > out["start_sec"]].copy()
    return out


def build_station_intervals(st: str, zip_paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for zp in zip_paths:
        frame = parse_station_zip(zp)
        if frame.empty:
            continue
        frame = frame[frame["st"] == st]
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=["st", "start_sec", "end_sec", "precip_mm"])

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["start_sec", "end_sec"]).drop_duplicates(
        subset=["st", "start_sec", "end_sec"], keep="last"
    )
    out = out.reset_index(drop=True)
    return out


def compute_known_seconds(intervals: pd.DataFrame, t0_sec: int, t1_sec: int) -> int:
    if intervals.empty:
        return 0
    v = intervals["precip_mm"].to_numpy(dtype=np.float64)
    s = intervals["start_sec"].to_numpy(dtype=np.int64)
    e = intervals["end_sec"].to_numpy(dtype=np.int64)

    mask = np.isfinite(v) & (e > s)
    if not np.any(mask):
        return 0
    s = np.clip(s[mask], t0_sec, t1_sec)
    e = np.clip(e[mask], t0_sec, t1_sec)
    mask2 = e > s
    if not np.any(mask2):
        return 0
    s = s[mask2]
    e = e[mask2]
    order = np.argsort(s, kind="mergesort")
    s = s[order]
    e = e[order]

    known = 0
    cur_s = int(s[0])
    cur_e = int(e[0])
    for i in range(1, len(s)):
        si = int(s[i])
        ei = int(e[i])
        if si <= cur_e:
            if ei > cur_e:
                cur_e = ei
        else:
            known += cur_e - cur_s
            cur_s = si
            cur_e = ei
    known += cur_e - cur_s
    return int(known)


def build_minute_arrays(intervals: pd.DataFrame, t0_sec: int, t1_sec: int) -> tuple[np.ndarray, np.ndarray]:
    n_min = int((t1_sec - t0_sec) // 60)
    mass = np.zeros(n_min, dtype=np.float64)
    known = np.zeros(n_min, dtype=bool)
    if intervals.empty:
        return mass, known

    s = intervals["start_sec"].to_numpy(dtype=np.int64)
    e = intervals["end_sec"].to_numpy(dtype=np.int64)
    p = intervals["precip_mm"].to_numpy(dtype=np.float64)
    mask = np.isfinite(p) & (e > s)
    if not np.any(mask):
        return mass, known

    s = np.clip(s[mask], t0_sec, t1_sec)
    e = np.clip(e[mask], t0_sec, t1_sec)
    p = p[mask]
    mask2 = e > s
    if not np.any(mask2):
        return mass, known
    s = s[mask2]
    e = e[mask2]
    p = p[mask2]

    i0 = ((s - t0_sec) // 60).astype(np.int64)
    i1 = ((e - t0_sec) // 60).astype(np.int64)

    for a, b, mm in zip(i0, i1, p):
        aa = int(a)
        bb = int(b)
        if bb <= aa:
            continue
        dur = bb - aa
        known[aa:bb] = True
        if mm != 0:
            mass[aa:bb] += float(mm) / dur

    return mass, known


def build_reference_hourly_from_minutes(
    mass_min: np.ndarray,
    known_min: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n5 = int(len(mass_min) // 5)
    mass5 = mass_min.reshape(n5, 5).sum(axis=1)
    known5_sec = known_min.reshape(n5, 5).sum(axis=1).astype(np.float64) * 60.0

    int5 = np.full(n5, np.nan, dtype=np.float64)
    mask_known = known5_sec > 0
    int5[mask_known] = mass5[mask_known] * 3600.0 / known5_sec[mask_known]

    nh = int(n5 // 12)
    ref_sum_h = mass5.reshape(nh, 12).sum(axis=1)
    ref_cov_h = known5_sec.reshape(nh, 12).sum(axis=1) / 3600.0
    _ = ref_cov_h

    int5_safe = np.where(np.isfinite(int5), int5, -np.inf)
    ref_peak_h = int5_safe.reshape(nh, 12).max(axis=1)
    ref_peak_h[ref_peak_h == -np.inf] = np.nan
    wet_h = ref_sum_h >= 1.0
    return mass5, known5_sec, ref_sum_h, ref_peak_h, wet_h


def coarsen_5min(
    mass5: np.ndarray,
    known5_sec: np.ndarray,
    delta_min: int,
    phase_min: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    step = int(delta_min // 5)
    phase_bins = int(phase_min // 5)
    usable = ((len(mass5) - phase_bins) // step) * step
    if usable <= 0:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )

    m = mass5[phase_bins : phase_bins + usable].reshape(-1, step).sum(axis=1)
    k = known5_sec[phase_bins : phase_bins + usable].reshape(-1, step).sum(axis=1)
    n_int = len(m)
    starts = phase_bins + np.arange(n_int, dtype=np.int64) * step
    ends = starts + step
    return starts, ends, m, k


def _max_at(values: np.ndarray, idx: np.ndarray, x: np.ndarray) -> None:
    if values.size == 0 or idx.size == 0:
        return
    np.maximum.at(values, idx, x)


def reconstruct_hourly_from_coarse(
    starts_5m: np.ndarray,
    ends_5m: np.ndarray,
    mass: np.ndarray,
    known_sec: np.ndarray,
    t0_sec: int,
    n_hours: int,
    delta_min: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m0_sum = np.zeros(n_hours, dtype=np.float64)
    m0_peak = np.full(n_hours, -np.inf, dtype=np.float64)
    m1_sum = np.zeros(n_hours, dtype=np.float64)
    m1_peak = np.full(n_hours, -np.inf, dtype=np.float64)

    if len(mass) == 0:
        m0_peak[:] = np.nan
        m1_peak[:] = np.nan
        return m0_sum, m0_peak, m1_sum, m1_peak

    base_hour = t0_sec // 3600
    start_sec = t0_sec + starts_5m.astype(np.int64) * 300
    end_sec = t0_sec + ends_5m.astype(np.int64) * 300
    delta_sec = float(delta_min * 60)

    intensity = np.full(len(mass), np.nan, dtype=np.float64)
    mask_k = known_sec > 0
    intensity[mask_k] = mass[mask_k] * 3600.0 / known_sec[mask_k]

    # M0 naive: assign interval mass/intensity to hour of interval end.
    idx_end = (end_sec // 3600 - base_hour).astype(np.int64)
    valid_end = (idx_end >= 0) & (idx_end < n_hours)
    if np.any(valid_end):
        _max_at(
            m0_peak,
            idx_end[valid_end & np.isfinite(intensity)],
            intensity[valid_end & np.isfinite(intensity)],
        )
        np.add.at(m0_sum, idx_end[valid_end], mass[valid_end])

    # M1 sum + M1 peak by hour intersection.
    i0 = (start_sec // 3600 - base_hour).astype(np.int64)
    i1 = ((end_sec - 1) // 3600 - base_hour).astype(np.int64)

    same = i0 == i1
    same_valid = same & (i0 >= 0) & (i0 < n_hours)
    if np.any(same_valid):
        np.add.at(m1_sum, i0[same_valid], mass[same_valid])
        _max_at(
            m1_peak,
            i0[same_valid & np.isfinite(intensity)],
            intensity[same_valid & np.isfinite(intensity)],
        )

    cross = ~same
    if np.any(cross):
        c = np.where(cross)[0]
        i0c = i0[c]
        i1c = i1[c]
        s0 = start_sec[c]
        e1 = end_sec[c]
        mc = mass[c]
        ic = intensity[c]

        overlap0 = ((s0 // 3600 + 1) * 3600 - s0).astype(np.float64)
        overlap1 = (e1 - ((e1 - 1) // 3600) * 3600).astype(np.float64)
        frac0 = overlap0 / delta_sec
        frac1 = overlap1 / delta_sec

        v0 = (i0c >= 0) & (i0c < n_hours)
        v1 = (i1c >= 0) & (i1c < n_hours)
        if np.any(v0):
            np.add.at(m1_sum, i0c[v0], mc[v0] * frac0[v0])
            _max_at(m1_peak, i0c[v0 & np.isfinite(ic)], ic[v0 & np.isfinite(ic)])
        if np.any(v1):
            np.add.at(m1_sum, i1c[v1], mc[v1] * frac1[v1])
            _max_at(m1_peak, i1c[v1 & np.isfinite(ic)], ic[v1 & np.isfinite(ic)])

    m0_peak[m0_peak == -np.inf] = np.nan
    m1_peak[m1_peak == -np.inf] = np.nan
    return m0_sum, m0_peak, m1_sum, m1_peak


def quantile_bias(ref: np.ndarray, pred: np.ndarray, q: float) -> tuple[float, float, float]:
    ref_q = float(np.quantile(ref, q))
    pred_q = float(np.quantile(pred, q))
    rel = np.nan if ref_q == 0 else (pred_q / ref_q - 1.0) * 100.0
    return ref_q, pred_q, rel


def summarize_p99_bias(metrics: pd.DataFrame, method_col: str) -> pd.DataFrame:
    work = metrics.copy()
    work = work[np.isfinite(work[method_col])]
    if work.empty:
        return pd.DataFrame()
    g = (
        work.groupby(["method", "domain", "delta_min"], dropna=False)
        .agg(
            n_station_phase=("st", "count"),
            median_rel_bias_pct=(method_col, "median"),
            q25_rel_bias_pct=(method_col, lambda s: pd.Series(s).quantile(0.25)),
            q75_rel_bias_pct=(method_col, lambda s: pd.Series(s).quantile(0.75)),
            median_n_domain_hours=("n_domain_hours", "median"),
            total_n_domain_hours=("n_domain_hours", "sum"),
        )
        .reset_index()
    )
    g["iqr_rel_bias_pct"] = g["q75_rel_bias_pct"] - g["q25_rel_bias_pct"]
    return g


def summarize_undercount(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for qname in ("q99", "q995"):
        ratio_col = f"m1_undercount_ratio_{qname}"
        pred_col = f"m1_count_pred_{qname}"
        ref_col = f"count_ref_{qname}"
        if ratio_col not in metrics.columns:
            continue
        sub = metrics[np.isfinite(metrics[ratio_col])].copy()
        if sub.empty:
            continue
        agg = (
            sub.groupby(["domain", "delta_min"], dropna=False)
            .agg(
                n_station_phase=("st", "count"),
                median_ratio=(ratio_col, "median"),
                q25_ratio=(ratio_col, lambda s: pd.Series(s).quantile(0.25)),
                q75_ratio=(ratio_col, lambda s: pd.Series(s).quantile(0.75)),
                total_ref=(ref_col, "sum"),
                total_pred=(pred_col, "sum"),
            )
            .reset_index()
        )
        agg["iqr_ratio"] = agg["q75_ratio"] - agg["q25_ratio"]
        agg["threshold_quantile"] = qname
        rows.extend(agg.to_dict(orient="records"))
    return pd.DataFrame(rows)


def main() -> None:
    args = build_parser().parse_args()

    years = sorted(parse_int_list(args.years))
    if not years:
        raise ValueError("No years provided.")
    if args.n_stations <= 0:
        raise ValueError("--n-stations must be positive.")
    if not (0 <= args.availability_threshold <= 1):
        raise ValueError("--availability-threshold must be in [0,1].")

    output_dir = args.output_dir
    cache_dir = args.cache_dir
    raw_zip_dir = cache_dir / "raw"
    norm_dir = cache_dir / "normalized"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_zip_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    period_start = pd.Timestamp(f"{min(years)}-01-01 00:00:00", tz="UTC")
    period_end_excl = pd.Timestamp(f"{max(years) + 1}-01-01 00:00:00", tz="UTC")
    t0_sec = int(period_start.value // 1_000_000_000)
    t1_sec = int(period_end_excl.value // 1_000_000_000)
    total_minutes = int((t1_sec - t0_sec) // 60)
    total_hours = int((t1_sec - t0_sec) // 3600)

    print("Fetching DWD station metadata and yearly file listings...")
    meta_text = fetch_text(META_URL)
    meta_df = parse_station_metadata(meta_text)
    if meta_df.empty:
        raise RuntimeError("No station metadata parsed from DWD station description.")

    year_files: dict[int, dict[str, list[str]]] = {}
    for y in years:
        print(f"Listing historical files for year {y}...")
        year_files[y] = list_year_files(y)

    all_stations = sorted(set(meta_df["st"].astype(str).tolist()))
    recs: list[dict[str, object]] = []
    start_ymd = f"{min(years)}0101"
    end_ymd = f"{max(years)}1231"
    meta_idx = meta_df.set_index("st")

    for st in all_stations:
        if st not in meta_idx.index:
            continue
        row = meta_idx.loc[st]
        file_count_total = 0
        months_complete_all = True
        per_year_counts: dict[int, int] = {}
        per_year_months: dict[int, int] = {}
        for y in years:
            files = year_files[y].get(st, [])
            c = len(files)
            m = station_month_count(files)
            file_count_total += c
            per_year_counts[y] = c
            per_year_months[y] = m
            if m < 12:
                months_complete_all = False
        rec = {
            "st": st,
            "von": str(row["von"]),
            "bis": str(row["bis"]),
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "file_count_total": file_count_total,
            "months_complete_all_years": months_complete_all,
            "period_ok": (str(row["von"]) <= start_ymd) and (str(row["bis"]) >= end_ymd),
        }
        for y in years:
            rec[f"file_count_{y}"] = per_year_counts[y]
            rec[f"month_count_{y}"] = per_year_months[y]
        recs.append(rec)

    inventory_df = pd.DataFrame(recs)
    inventory_path = output_dir / "dwd_external_station_inventory.csv"
    inventory_df.to_csv(inventory_path, index=False)
    print(f"Saved: {inventory_path}")

    eligible = inventory_df[
        inventory_df["period_ok"]
        & inventory_df["months_complete_all_years"]
        & np.isfinite(inventory_df["lat"])
        & np.isfinite(inventory_df["lon"])
        & (inventory_df["file_count_total"] > 0)
    ].copy()
    if eligible.empty:
        raise RuntimeError("No eligible DWD stations after period/month completeness filter.")

    ranked_ids = spatial_rank(eligible, priority_col="file_count_total")
    eligible = eligible.set_index("st")

    availability_rows: list[dict[str, object]] = []
    processed: set[str] = set()
    passed_ids: set[str] = set()

    first_batch = max(args.candidate_pool, args.n_stations)
    cursor = 0
    batch_no = 0
    while len(passed_ids) < args.n_stations and cursor < len(ranked_ids):
        batch_no += 1
        batch_size = first_batch if batch_no == 1 else max(10, args.n_stations // 2)
        batch_ids = [st for st in ranked_ids[cursor : cursor + batch_size] if st not in processed]
        cursor += batch_size
        if not batch_ids:
            continue

        print(f"Batch {batch_no}: evaluating {len(batch_ids)} candidate stations...")

        download_tasks: list[tuple[str, Path]] = []
        for st in batch_ids:
            for y in years:
                for filename in year_files[y].get(st, []):
                    url = f"{BASE_URL}/historical/{y}/{filename}"
                    dest = raw_zip_dir / str(y) / filename
                    download_tasks.append((url, dest))
        dedup: dict[Path, str] = {}
        for url, dest in download_tasks:
            dedup[dest] = url
        download_tasks = [(url, dest) for dest, url in dedup.items()]

        if download_tasks:
            with cf.ThreadPoolExecutor(max_workers=max(1, args.download_workers)) as ex:
                fut_to_path = {
                    ex.submit(download_one, url, dest, args.force_redownload): dest for url, dest in download_tasks
                }
                for fut in cf.as_completed(fut_to_path):
                    dest = fut_to_path[fut]
                    try:
                        fut.result()
                    except urllib.error.URLError as exc:
                        raise RuntimeError(f"Download failed for {dest}: {exc}") from exc
                    except Exception as exc:
                        raise RuntimeError(f"Download failed for {dest}: {exc}") from exc

        for st in batch_ids:
            processed.add(st)
            zip_paths: list[Path] = []
            for y in years:
                for filename in year_files[y].get(st, []):
                    zp = raw_zip_dir / str(y) / filename
                    if zp.exists():
                        zip_paths.append(zp)
            intervals = build_station_intervals(st, zip_paths)
            norm_path = norm_dir / f"{st}.parquet"
            intervals.to_parquet(norm_path, index=False)

            known_sec = compute_known_seconds(intervals, t0_sec=t0_sec, t1_sec=t1_sec)
            availability = known_sec / (t1_sec - t0_sec) if (t1_sec > t0_sec) else np.nan
            rec = {
                "st": st,
                "availability_ratio": availability,
                "known_minutes": known_sec / 60.0,
                "total_minutes": total_minutes,
                "n_interval_rows": int(len(intervals)),
                "cache_parquet": str(norm_path.as_posix()),
                "lat": float(eligible.loc[st, "lat"]),
                "lon": float(eligible.loc[st, "lon"]),
                "file_count_total": int(eligible.loc[st, "file_count_total"]),
            }
            for y in years:
                rec[f"file_count_{y}"] = int(eligible.loc[st, f"file_count_{y}"])
                rec[f"month_count_{y}"] = int(eligible.loc[st, f"month_count_{y}"])
            availability_rows.append(rec)
            if np.isfinite(availability) and availability >= args.availability_threshold:
                passed_ids.add(st)

        print(
            f"  Progress: processed={len(processed)} passed_availability={len(passed_ids)} target={args.n_stations}"
        )

    availability_df = pd.DataFrame(availability_rows)
    avail_path = output_dir / "dwd_external_station_availability.csv"
    availability_df.to_csv(avail_path, index=False)
    print(f"Saved: {avail_path}")

    passed_df = availability_df[
        np.isfinite(availability_df["availability_ratio"])
        & (availability_df["availability_ratio"] >= args.availability_threshold)
    ].copy()
    if len(passed_df) < args.n_stations:
        raise RuntimeError(
            f"Not enough stations above availability threshold {args.availability_threshold:.3f}: "
            f"{len(passed_df)} found, {args.n_stations} required."
        )

    final_rank = spatial_rank(passed_df, priority_col="availability_ratio")
    final_ids = final_rank[: args.n_stations]
    final_df = passed_df.set_index("st").loc[final_ids].reset_index()
    selected_path = output_dir / "dwd_external_selected_stations.csv"
    final_df.to_csv(selected_path, index=False)
    print(f"Saved: {selected_path}")

    print("Running coarsening and metrics on final station set...")
    metric_rows: list[dict[str, object]] = []

    for i, st in enumerate(final_ids, start=1):
        norm_path = norm_dir / f"{st}.parquet"
        intervals = pd.read_parquet(norm_path)
        mass_min, known_min = build_minute_arrays(intervals, t0_sec=t0_sec, t1_sec=t1_sec)
        mass5, known5_sec, ref_sum_h, ref_peak_h, wet_h = build_reference_hourly_from_minutes(mass_min, known_min)

        for delta_min in (15, 30, 60):
            for phase_min in range(0, delta_min, 5):
                starts_5m, ends_5m, m_delta, k_delta = coarsen_5min(
                    mass5=mass5,
                    known5_sec=known5_sec,
                    delta_min=delta_min,
                    phase_min=phase_min,
                )
                _, m0_peak_h, _, m1_peak_h = reconstruct_hourly_from_coarse(
                    starts_5m=starts_5m,
                    ends_5m=ends_5m,
                    mass=m_delta,
                    known_sec=k_delta,
                    t0_sec=t0_sec,
                    n_hours=total_hours,
                    delta_min=delta_min,
                )
                valid_base = np.isfinite(ref_peak_h) & np.isfinite(m1_peak_h)
                n_wet = int(np.sum(valid_base & wet_h))
                domain_defs = [
                    ("wet_ge_1mm_refsum", valid_base & wet_h),
                    ("all_hours", valid_base),
                ]

                for domain_name, domain_mask in domain_defs:
                    n_domain = int(np.sum(domain_mask))

                    if n_domain > 0:
                        ref_d = ref_peak_h[domain_mask]
                        m1_d = m1_peak_h[domain_mask]
                        m0_d = m0_peak_h[domain_mask]
                        p99_ref, p99_m1, rel_m1 = quantile_bias(ref_d, m1_d, 0.99)
                        _, p99_m0, rel_m0 = quantile_bias(ref_d, m0_d, 0.99)

                        thr99 = float(np.quantile(ref_d, 0.99))
                        thr995 = float(np.quantile(ref_d, 0.995))
                        count_ref_q99 = int(np.sum(ref_d >= thr99))
                        count_m1_q99 = int(np.sum(m1_d >= thr99))
                        count_ref_q995 = int(np.sum(ref_d >= thr995))
                        count_m1_q995 = int(np.sum(m1_d >= thr995))
                        ratio_q99 = np.nan if count_ref_q99 == 0 else count_m1_q99 / count_ref_q99
                        ratio_q995 = np.nan if count_ref_q995 == 0 else count_m1_q995 / count_ref_q995
                    else:
                        p99_ref = np.nan
                        p99_m1 = np.nan
                        p99_m0 = np.nan
                        rel_m1 = np.nan
                        rel_m0 = np.nan
                        thr99 = np.nan
                        thr995 = np.nan
                        count_ref_q99 = 0
                        count_m1_q99 = 0
                        count_ref_q995 = 0
                        count_m1_q995 = 0
                        ratio_q99 = np.nan
                        ratio_q995 = np.nan

                    metric_rows.append(
                        {
                            "st": st,
                            "delta_min": delta_min,
                            "phase_min": phase_min,
                            "method": "M1_overlap",
                            "domain": domain_name,
                            "n_hours_total": total_hours,
                            "n_domain_hours": n_domain,
                            "n_wet_hours": n_wet,
                            "p99_ref": p99_ref,
                            "p99_m1": p99_m1,
                            "p99_m0": p99_m0,
                            "m1_p99_rel_bias_pct": rel_m1,
                            "m0_p99_rel_bias_pct": rel_m0,
                            "ref_threshold_q99": thr99,
                            "ref_threshold_q995": thr995,
                            "count_ref_q99": count_ref_q99,
                            "m1_count_pred_q99": count_m1_q99,
                            "count_ref_q995": count_ref_q995,
                            "m1_count_pred_q995": count_m1_q995,
                            "m1_undercount_ratio_q99": ratio_q99,
                            "m1_undercount_ratio_q995": ratio_q995,
                            "wet_domain_definition": "ref_precip_sum_hourly_ge_1mm",
                        }
                    )

        print(f"  Station {i}/{len(final_ids)} processed: {st}")

    metrics_df = pd.DataFrame(metric_rows)
    station_phase_path = output_dir / "dwd_external_station_phase_metrics.csv"
    metrics_df.to_csv(station_phase_path, index=False)
    print(f"Saved: {station_phase_path}")

    p99_summary = summarize_p99_bias(metrics_df, method_col="m1_p99_rel_bias_pct")
    p99_summary_path = output_dir / "dwd_external_summary_p99_bias.csv"
    p99_summary.to_csv(p99_summary_path, index=False)
    print(f"Saved: {p99_summary_path}")

    undercount_summary = summarize_undercount(metrics_df)
    undercount_summary_path = output_dir / "dwd_external_summary_undercount.csv"
    undercount_summary.to_csv(undercount_summary_path, index=False)
    print(f"Saved: {undercount_summary_path}")

    diagnostics = {
        "years": years,
        "period_start_utc": str(period_start),
        "period_end_exclusive_utc": str(period_end_excl),
        "total_minutes": total_minutes,
        "total_hours": total_hours,
        "eligible_inventory_count": int(len(eligible)),
        "stations_processed_for_availability": int(len(availability_df)),
        "stations_passing_availability": int(len(passed_df)),
        "stations_selected_final": int(len(final_ids)),
        "availability_threshold": float(args.availability_threshold),
        "wet_domain_for_metrics": "reference hourly precip_sum >= 1 mm",
        "metric2_domains": ["wet_ge_1mm_refsum", "all_hours"],
        "notes": [
            "DWD interval end timestamps treated as inclusive; converted to exclusive by +60 seconds.",
            "Metric 1 reported on wet-hour domain defined by reference hourly accumulation >= 1 mm.",
            "Metric 2 undercount reported for both wet domain and all-hours domain.",
            "Metric 2 uses station-phase relative thresholds from reference (q99 and q99.5).",
        ],
    }
    diag_path = output_dir / "dwd_external_diagnostics.json"
    diag_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(f"Saved: {diag_path}")


if __name__ == "__main__":
    main()
