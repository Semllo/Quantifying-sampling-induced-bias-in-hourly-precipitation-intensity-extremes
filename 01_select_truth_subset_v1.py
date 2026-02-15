from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select high-frequency truth-subset stations for Paper 1 (v1 protocol)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("avamet_all.parquet"),
        help="Input parquet path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper 1/results"),
        help="Directory for output files.",
    )
    parser.add_argument(
        "--n-target",
        type=int,
        default=30,
        help="Target number of selected stations.",
    )
    parser.add_argument(
        "--dt5-min-pct",
        type=float,
        default=99.0,
        help="Minimum dt=5min dominance percentage.",
    )
    parser.add_argument(
        "--min-active-day-ratio",
        type=float,
        default=0.70,
        help="Minimum active-day coverage ratio in [0,1].",
    )
    parser.add_argument(
        "--min-active-days",
        type=int,
        default=700,
        help="Minimum number of active days per station.",
    )
    return parser


def run_selection(
    parquet_path: Path,
    n_target: int,
    dt5_min_pct: float,
    min_active_day_ratio: float,
    min_active_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    query = f"""
    WITH raw AS (
      SELECT
        station_id AS st,
        TRY_CAST(obs_time AS TIMESTAMP) AS ts,
        TRY_CAST(inserted_at AS TIMESTAMP) AS inserted_ts,
        TRY_CAST(REPLACE(NULLIF(TRIM(json_extract_string(payload_json, '$."prec tot"')), 'None'), ',', '.') AS DOUBLE) AS precip,
        TRY_CAST(REPLACE(NULLIF(TRIM(json_extract_string(payload_json, '$."vent vel_max"')), 'None'), ',', '.') AS DOUBLE) AS gust
      FROM read_parquet('{parquet_path.as_posix()}')
    ),
    filtered AS (
      SELECT *
      FROM raw
      WHERE ts IS NOT NULL
    ),
    dedup AS (
      SELECT st, ts, inserted_ts, precip, gust
      FROM (
        SELECT
          *,
          ROW_NUMBER() OVER (
            PARTITION BY st, ts
            ORDER BY inserted_ts DESC NULLS LAST
          ) AS rn
        FROM filtered
      ) x
      WHERE rn = 1
    ),
    qc AS (
      SELECT
        st,
        ts,
        CASE WHEN precip >= 0 THEN precip ELSE NULL END AS precip,
        CASE WHEN gust >= 0 THEN gust ELSE NULL END AS gust
      FROM dedup
    ),
    dts AS (
      SELECT
        st,
        DATE_DIFF('minute', LAG(ts) OVER (PARTITION BY st ORDER BY ts), ts) AS dt
      FROM qc
    ),
    dt_counts AS (
      SELECT st, dt, COUNT(*) AS n
      FROM dts
      WHERE dt IS NOT NULL AND dt > 0
      GROUP BY st, dt
    ),
    dt_summary AS (
      SELECT
        st,
        SUM(n) AS n_intervals,
        SUM(CASE WHEN dt = 5 THEN n ELSE 0 END) AS n_dt5,
        MAX(n) AS n_mode,
        MIN_BY(dt, -n) AS mode_dt
      FROM dt_counts
      GROUP BY st
    ),
    span AS (
      SELECT
        st,
        COUNT(*) AS n_obs_after_dedup,
        MIN(ts) AS min_ts,
        MAX(ts) AS max_ts,
        COUNT(DISTINCT CAST(ts AS DATE)) AS active_days,
        DATE_DIFF('day', MIN(CAST(ts AS DATE)), MAX(CAST(ts AS DATE))) + 1 AS span_days,
        COUNT(*) FILTER (WHERE precip IS NOT NULL) AS n_precip_valid,
        COUNT(*) FILTER (WHERE gust IS NOT NULL) AS n_gust_valid
      FROM qc
      GROUP BY st
    ),
    metrics AS (
      SELECT
        s.st,
        s.n_obs_after_dedup,
        s.min_ts,
        s.max_ts,
        s.active_days,
        s.span_days,
        s.active_days * 1.0 / NULLIF(s.span_days, 0) AS active_day_ratio,
        s.n_precip_valid,
        s.n_gust_valid,
        d.mode_dt,
        d.n_intervals,
        d.n_dt5,
        100.0 * d.n_dt5 / NULLIF(d.n_intervals, 0) AS pct_dt5,
        100.0 * d.n_mode / NULLIF(d.n_intervals, 0) AS pct_mode
      FROM span s
      LEFT JOIN dt_summary d ON d.st = s.st
    )
    SELECT *
    FROM metrics
    ORDER BY pct_dt5 DESC NULLS LAST, active_day_ratio DESC, n_obs_after_dedup DESC
    """
    metrics_df = con.execute(query).fetchdf()

    selected_df = metrics_df[
        (metrics_df["pct_dt5"] >= dt5_min_pct)
        & (metrics_df["active_day_ratio"] >= min_active_day_ratio)
        & (metrics_df["active_days"] >= min_active_days)
    ].copy()

    selected_df = selected_df.sort_values(
        ["pct_dt5", "active_day_ratio", "n_obs_after_dedup"],
        ascending=[False, False, False],
    ).head(n_target)

    return metrics_df, selected_df


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df, selected_df = run_selection(
        parquet_path=args.input,
        n_target=args.n_target,
        dt5_min_pct=args.dt5_min_pct,
        min_active_day_ratio=args.min_active_day_ratio,
        min_active_days=args.min_active_days,
    )

    metrics_path = args.output_dir / "truth_subset_station_metrics.csv"
    selected_path = args.output_dir / "truth_subset_stations.csv"
    protocol_json_path = args.output_dir / "experiment_protocol_v1.json"

    metrics_df.to_csv(metrics_path, index=False)
    selected_df.to_csv(selected_path, index=False)

    protocol_payload = {
        "timestamp_source": "obs_time",
        "hour_binning": "date_trunc_hour_obs_time_no_tz_conversion",
        "primary_variable": "prec tot",
        "secondary_variable": "vent vel_max",
        "wet_hour_thresholds_mm": [0.1, 1.0, 5.0],
        "extreme_quantiles": [0.95, 0.99, 0.999],
        "missed_top_k": [1, 5, 10],
        "truth_subset_constraints": {
            "dt5_min_pct": args.dt5_min_pct,
            "min_active_day_ratio": args.min_active_day_ratio,
            "min_active_days": args.min_active_days,
            "n_target": args.n_target,
        },
        "minimum_qc": {
            "dedup_key": ["station_id", "obs_time"],
            "dedup_rule": "keep_latest_by_inserted_at",
            "filters": ["precip>=0", "gust>=0"],
            "advanced_corrections": False,
        },
    }
    protocol_json_path.write_text(
        json.dumps(protocol_payload, indent=2),
        encoding="utf-8",
    )

    print(f"Saved: {metrics_path}")
    print(f"Saved: {selected_path}")
    print(f"Saved: {protocol_json_path}")
    print(
        "Stations eligible: "
        f"{len(metrics_df[(metrics_df['pct_dt5'] >= args.dt5_min_pct) & (metrics_df['active_day_ratio'] >= args.min_active_day_ratio) & (metrics_df['active_days'] >= args.min_active_days)])}"
    )
    print(f"Stations selected: {len(selected_df)}")


if __name__ == "__main__":
    main()
