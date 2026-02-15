from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build overlap-aware hourly reference (ground truth) for Paper 1."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("avamet_all.parquet"),
        help="Input parquet path.",
    )
    parser.add_argument(
        "--stations-csv",
        type=Path,
        default=Path("paper 1/results/truth_subset_stations.csv"),
        help="Selected truth-subset stations CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper 1/results"),
        help="Output directory.",
    )
    parser.add_argument(
        "--prec-sum-diff-tol",
        type=float,
        default=0.2,
        help="Tolerance for abs(d(prec_tot_sum)-prec_tot) diagnostic flag.",
    )
    return parser


def aggregate_hourly_overlap(
    ts_sec: np.ndarray,
    precip_inc: np.ndarray,
    gust: np.ndarray,
) -> pd.DataFrame:
    if len(ts_sec) == 0:
        return pd.DataFrame(
            columns=[
                "hour",
                "precip_sum_h",
                "precip_max_h",
                "gust_h",
                "coverage_h",
                "max_gap_h_min",
                "n_obs_h",
            ]
        )

    start_hour = int((ts_sec.min() // 3600) * 3600)
    end_hour = int((ts_sec.max() // 3600) * 3600)
    n_hours = int((end_hour - start_hour) // 3600 + 1)
    hour_sec = start_hour + np.arange(n_hours, dtype=np.int64) * 3600

    precip_sum = np.zeros(n_hours, dtype=float)
    precip_max = np.full(n_hours, np.nan, dtype=float)
    coverage_sec = np.zeros(n_hours, dtype=float)
    max_gap_sec = np.zeros(n_hours, dtype=float)
    n_obs_h = np.zeros(n_hours, dtype=np.int64)
    gust_max = np.full(n_hours, np.nan, dtype=float)

    obs_hour_idx = ((ts_sec // 3600) - (start_hour // 3600)).astype(np.int64)
    np.add.at(n_obs_h, obs_hour_idx, 1)

    gust_valid = np.isfinite(gust)
    if np.any(gust_valid):
        tmp = np.full(n_hours, -np.inf, dtype=float)
        np.maximum.at(tmp, obs_hour_idx[gust_valid], gust[gust_valid])
        tmp[tmp == -np.inf] = np.nan
        gust_max = tmp

    if len(ts_sec) >= 2:
        t0 = ts_sec[:-1]
        t1 = ts_sec[1:]
        dt = t1 - t0
        m = precip_inc[1:]

        valid = np.isfinite(m) & (m >= 0) & (dt > 0)
        if np.any(valid):
            t0v = t0[valid]
            t1v = t1[valid]
            dtv = dt[valid].astype(float)
            mv = m[valid].astype(float)
            intensity = mv / (dtv / 3600.0)

            h0 = (t0v // 3600) * 3600
            h1 = ((t1v - 1) // 3600) * 3600
            i0 = ((h0 - start_hour) // 3600).astype(np.int64)
            i1 = ((h1 - start_hour) // 3600).astype(np.int64)

            same = i0 == i1
            if np.any(same):
                np.add.at(precip_sum, i0[same], mv[same])
                np.add.at(coverage_sec, i0[same], dtv[same])
                np.maximum.at(max_gap_sec, i0[same], dtv[same])

                tmp = np.nan_to_num(precip_max, nan=-np.inf)
                np.maximum.at(tmp, i0[same], intensity[same])
                tmp[tmp == -np.inf] = np.nan
                precip_max = tmp

            cross = ~same
            if np.any(cross):
                short2 = cross & (i1 == i0 + 1)
                if np.any(short2):
                    overlap0 = (h0[short2] + 3600 - t0v[short2]).astype(float)
                    overlap1 = (t1v[short2] - h1[short2]).astype(float)
                    frac0 = overlap0 / dtv[short2]
                    frac1 = overlap1 / dtv[short2]

                    np.add.at(precip_sum, i0[short2], mv[short2] * frac0)
                    np.add.at(precip_sum, i1[short2], mv[short2] * frac1)
                    np.add.at(coverage_sec, i0[short2], overlap0)
                    np.add.at(coverage_sec, i1[short2], overlap1)
                    np.maximum.at(max_gap_sec, i0[short2], dtv[short2])
                    np.maximum.at(max_gap_sec, i1[short2], dtv[short2])

                    tmp = np.nan_to_num(precip_max, nan=-np.inf)
                    np.maximum.at(tmp, i0[short2], intensity[short2])
                    np.maximum.at(tmp, i1[short2], intensity[short2])
                    tmp[tmp == -np.inf] = np.nan
                    precip_max = tmp

                long_cross = cross & (i1 > i0 + 1)
                if np.any(long_cross):
                    idx = np.where(long_cross)[0]
                    for pos in idx:
                        left = int(i0[pos])
                        right = int(i1[pos])
                        gap = float(dtv[pos])
                        mass = float(mv[pos])
                        inten = float(intensity[pos])
                        t_left = int(t0v[pos])
                        t_right = int(t1v[pos])

                        for hidx in range(left, right + 1):
                            hs = start_hour + hidx * 3600
                            he = hs + 3600
                            overlap = max(0, min(t_right, he) - max(t_left, hs))
                            if overlap <= 0:
                                continue
                            precip_sum[hidx] += mass * (overlap / gap)
                            coverage_sec[hidx] += overlap
                            if gap > max_gap_sec[hidx]:
                                max_gap_sec[hidx] = gap
                            current = precip_max[hidx]
                            precip_max[hidx] = inten if np.isnan(current) else max(current, inten)

    out = pd.DataFrame(
        {
            "hour": pd.to_datetime(hour_sec, unit="s", utc=False),
            "precip_sum_h": precip_sum,
            "precip_max_h": precip_max,
            "gust_h": gust_max,
            "coverage_h": np.clip(coverage_sec / 3600.0, 0.0, 1.0),
            "max_gap_h_min": max_gap_sec / 60.0,
            "n_obs_h": n_obs_h,
        }
    )
    return out


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stations_df = pd.read_csv(args.stations_csv)
    stations = stations_df["st"].dropna().astype(str).unique().tolist()
    if not stations:
        raise RuntimeError("No stations found in stations CSV.")

    stations_sql = ",".join(["'" + s.replace("'", "''") + "'" for s in stations])
    con = duckdb.connect()
    q = f"""
    WITH raw AS (
      SELECT
        station_id AS st,
        TRY_CAST(obs_time AS TIMESTAMP) AS ts,
        TRY_CAST(inserted_at AS TIMESTAMP) AS inserted_ts,
        TRY_CAST(REPLACE(NULLIF(TRIM(json_extract_string(payload_json, '$."prec tot"')), 'None'), ',', '.') AS DOUBLE) AS precip,
        TRY_CAST(REPLACE(NULLIF(TRIM(json_extract_string(payload_json, '$."prec tot_sum"')), 'None'), ',', '.') AS DOUBLE) AS precip_sum,
        TRY_CAST(REPLACE(NULLIF(TRIM(json_extract_string(payload_json, '$."vent vel_max"')), 'None'), ',', '.') AS DOUBLE) AS gust
      FROM read_parquet('{args.input.as_posix()}')
      WHERE station_id IN ({stations_sql})
        AND TRY_CAST(obs_time AS TIMESTAMP) IS NOT NULL
    ),
    dedup AS (
      SELECT st, ts, inserted_ts, precip, precip_sum, gust
      FROM (
        SELECT
          *,
          ROW_NUMBER() OVER (
            PARTITION BY st, ts
            ORDER BY inserted_ts DESC NULLS LAST
          ) AS rn
        FROM raw
      ) x
      WHERE rn = 1
    )
    SELECT st, ts, precip, precip_sum, gust
    FROM dedup
    ORDER BY st, ts
    """
    obs = con.execute(q).fetchdf()

    if obs.empty:
        raise RuntimeError("No observations returned after filtering.")

    obs["ts"] = pd.to_datetime(obs["ts"])
    obs["precip"] = pd.to_numeric(obs["precip"], errors="coerce")
    obs["precip_sum"] = pd.to_numeric(obs["precip_sum"], errors="coerce")
    obs["gust"] = pd.to_numeric(obs["gust"], errors="coerce")

    clean = obs.copy()
    clean.loc[clean["precip"] < 0, "precip"] = np.nan
    clean.loc[clean["gust"] < 0, "gust"] = np.nan

    qc_rows = []
    hourly_frames = []
    total_rows = len(clean)
    neg_prec_rows = int((obs["precip"] < 0).sum(skipna=True))
    neg_gust_rows = int((obs["gust"] < 0).sum(skipna=True))

    for st, grp in clean.groupby("st", sort=False):
        g = grp.sort_values("ts").reset_index(drop=True)
        d_prec_sum = g["precip_sum"].diff()
        diff_ok = d_prec_sum.notna() & g["precip"].notna()
        diff_abs = (d_prec_sum - g["precip"]).abs()
        mismatch = diff_ok & (diff_abs > args.prec_sum_diff_tol)

        ts_ns = g["ts"].astype("datetime64[ns]").astype("int64").to_numpy(dtype=np.int64)
        ts_sec = ts_ns // 1_000_000_000
        precip = g["precip"].to_numpy(dtype=float)
        gust = g["gust"].to_numpy(dtype=float)
        hourly = aggregate_hourly_overlap(ts_sec=ts_sec, precip_inc=precip, gust=gust)
        hourly.insert(0, "st", st)

        hourly["wet_ge_0_1"] = hourly["precip_sum_h"] >= 0.1
        hourly["wet_ge_1_0"] = hourly["precip_sum_h"] >= 1.0
        hourly["wet_ge_5_0"] = hourly["precip_sum_h"] >= 5.0
        hourly_frames.append(hourly)

        qc_rows.append(
            {
                "st": st,
                "n_obs": len(g),
                "n_precip_nonnull": int(g["precip"].notna().sum()),
                "n_gust_nonnull": int(g["gust"].notna().sum()),
                "n_diff_comparable": int(diff_ok.sum()),
                "n_precsum_diff_mismatch": int(mismatch.sum()),
                "pct_precsum_diff_mismatch": float(mismatch.mean() * 100.0) if diff_ok.any() else np.nan,
                "median_abs_diff_precsum_minus_prec": float(diff_abs[diff_ok].median()) if diff_ok.any() else np.nan,
                "p95_abs_diff_precsum_minus_prec": float(diff_abs[diff_ok].quantile(0.95)) if diff_ok.any() else np.nan,
                "active_days": int(g["ts"].dt.date.nunique()),
                "min_ts": g["ts"].min(),
                "max_ts": g["ts"].max(),
            }
        )

    reference_hourly = pd.concat(hourly_frames, ignore_index=True)
    station_qc = pd.DataFrame(qc_rows)

    clean_obs_path = args.output_dir / "truth_clean_observations.parquet"
    ref_hourly_path = args.output_dir / "truth_reference_hourly_overlap.parquet"
    station_qc_path = args.output_dir / "truth_reference_station_qc.csv"
    diag_path = args.output_dir / "truth_reference_build_diagnostics.json"

    clean.to_parquet(clean_obs_path, index=False)
    reference_hourly.to_parquet(ref_hourly_path, index=False)
    station_qc.to_csv(station_qc_path, index=False)

    diag = {
        "input": str(args.input),
        "stations_requested": len(stations),
        "stations_built": int(reference_hourly["st"].nunique()),
        "rows_total_after_dedup": int(total_rows),
        "precip_negative_rows_flagged": int(neg_prec_rows),
        "gust_negative_rows_flagged": int(neg_gust_rows),
        "precsum_diff_tolerance": float(args.prec_sum_diff_tol),
        "reference_hour_rows": int(len(reference_hourly)),
        "station_qc_rows": int(len(station_qc)),
    }
    diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print(f"Saved: {clean_obs_path}")
    print(f"Saved: {ref_hourly_path}")
    print(f"Saved: {station_qc_path}")
    print(f"Saved: {diag_path}")
    print(f"Stations built: {diag['stations_built']}")
    print(f"Reference hourly rows: {diag['reference_hour_rows']}")


if __name__ == "__main__":
    main()
