from __future__ import annotations

import argparse
import json
import math
import zlib
from pathlib import Path

import numpy as np
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run frozen-protocol experiment (M0 vs M1) for Paper 1."
    )
    parser.add_argument(
        "--clean-obs",
        type=Path,
        default=Path("paper 1/results/truth_clean_observations.parquet"),
        help="Clean observations parquet (obs_time based).",
    )
    parser.add_argument(
        "--ref-hourly",
        type=Path,
        default=Path("paper 1/results/truth_reference_hourly_overlap.parquet"),
        help="Reference hourly parquet (overlap-aware ground truth).",
    )
    parser.add_argument(
        "--stations-csv",
        type=Path,
        default=Path("paper 1/results/truth_subset_stations.csv"),
        help="Truth subset stations CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper 1/results"),
        help="Output directory.",
    )
    parser.add_argument(
        "--deltas-min",
        type=str,
        default="15,30,60",
        help="Comma-separated target cadences.",
    )
    parser.add_argument(
        "--quantiles",
        type=str,
        default="0.95,0.99,0.999",
        help="Comma-separated precipitation quantiles (used for P_sum and P_int_max).",
    )
    parser.add_argument(
        "--topk",
        type=str,
        default="1,5",
        help="Comma-separated top-k values (k=10 optional if eligible).",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="M0_naive,M1_overlap",
        help="Comma-separated methods to run: M0_naive,M1_overlap,M2_cov0.8,M2_cov0.9,M3_cafe.",
    )
    parser.add_argument(
        "--include-jitter",
        action="store_true",
        help="Include secondary jitter scenarios (J1). By default only J0 is run.",
    )
    parser.add_argument(
        "--jitter-abs-min",
        type=float,
        default=2.0,
        help="Absolute jitter range in minutes for J1 when --include-jitter is set.",
    )
    parser.add_argument(
        "--period-start-utc",
        type=str,
        default="2023-01-01 00:00:00",
        help="Fixed UTC start timestamp (inclusive).",
    )
    parser.add_argument(
        "--period-end-utc",
        type=str,
        default="2025-12-31 23:59:59",
        help="Fixed UTC end timestamp (inclusive).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for jitter scenarios.",
    )
    return parser


def parse_int_list(raw: str) -> list[int]:
    values = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            values.append(int(token))
    return values


def parse_float_list(raw: str) -> list[float]:
    values = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    return values


def parse_utc_timestamp(raw: str) -> pd.Timestamp:
    ts = pd.Timestamp(raw)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def stable_seed(base_seed: int, station: str, delta_min: int, phase_min: int) -> int:
    payload = f"{station}|{delta_min}|{phase_min}".encode("utf-8")
    return int((base_seed + zlib.crc32(payload)) % (2**32 - 1))


def make_schedule_bounds(
    min_sec: int,
    max_sec: int,
    delta_min: int,
    phase_min: int,
) -> np.ndarray:
    delta_sec = int(delta_min * 60)
    phase_sec = int(phase_min * 60)
    base_hour = (min_sec // 3600) * 3600
    anchor = base_hour + phase_sec
    k = math.floor((min_sec - anchor) / delta_sec)
    start = anchor + k * delta_sec
    stop = max_sec + delta_sec
    bounds = np.arange(start, stop + 1, delta_sec, dtype=np.int64)
    if bounds.size < 2:
        bounds = np.array([start, start + delta_sec], dtype=np.int64)
    return bounds


def apply_jitter(bounds: np.ndarray, jitter_abs_min: float, rng: np.random.Generator) -> np.ndarray:
    if jitter_abs_min <= 0:
        return bounds.copy()
    jitter_abs_sec = jitter_abs_min * 60.0
    noise = rng.uniform(-jitter_abs_sec, jitter_abs_sec, size=bounds.size)
    jittered = np.rint(bounds.astype(float) + noise).astype(np.int64)
    for i in range(1, jittered.size):
        if jittered[i] <= jittered[i - 1]:
            jittered[i] = jittered[i - 1] + 1
    return jittered


def build_cumulative_model(ts_sec: np.ndarray, precip_obs: np.ndarray) -> dict[str, np.ndarray | float]:
    starts = ts_sec[:-1].astype(np.int64)
    ends = ts_sec[1:].astype(np.int64)
    dt = (ends - starts).astype(np.float64)

    raw_mass = precip_obs[1:].astype(np.float64)
    valid = np.isfinite(raw_mass) & (raw_mass >= 0) & (dt > 0)

    mass = np.where(valid, raw_mass, 0.0)
    known_sec = np.where(valid, dt, 0.0)

    cum_mass_before = np.zeros_like(mass, dtype=np.float64)
    cum_known_before = np.zeros_like(known_sec, dtype=np.float64)
    if mass.size > 1:
        np.cumsum(mass[:-1], out=cum_mass_before[1:])
        np.cumsum(known_sec[:-1], out=cum_known_before[1:])

    total_mass = float(cum_mass_before[-1] + mass[-1]) if mass.size else 0.0
    total_known_sec = float(cum_known_before[-1] + known_sec[-1]) if known_sec.size else 0.0

    return {
        "starts": starts,
        "ends": ends,
        "dt": dt,
        "mass": mass,
        "known_sec": known_sec,
        "cum_mass_before": cum_mass_before,
        "cum_known_before": cum_known_before,
        "total_mass": total_mass,
        "total_known_sec": total_known_sec,
    }


def eval_cumulative_piecewise(
    query_sec: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    dt: np.ndarray,
    value: np.ndarray,
    cum_before: np.ndarray,
    total_value: float,
) -> np.ndarray:
    q = np.asarray(query_sec, dtype=np.int64)
    out = np.empty(q.size, dtype=np.float64)

    if value.size == 0:
        out.fill(0.0)
        return out

    mask_low = q <= starts[0]
    mask_high = q >= ends[-1]
    mask_mid = ~(mask_low | mask_high)

    out[mask_low] = 0.0
    out[mask_high] = total_value

    if np.any(mask_mid):
        q_mid = q[mask_mid]
        idx = np.searchsorted(ends, q_mid, side="left")
        frac = (q_mid - starts[idx]) / dt[idx]
        frac = np.clip(frac, 0.0, 1.0)
        out[mask_mid] = cum_before[idx] + value[idx] * frac

    return out


def interval_max_gust(
    obs_ts_sec: np.ndarray,
    gust_obs: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    n_intervals = starts.size
    out = np.full(n_intervals, np.nan, dtype=np.float64)
    if n_intervals == 0:
        return out

    valid = np.isfinite(gust_obs)
    if not np.any(valid):
        return out

    ts = obs_ts_sec[valid]
    gust = gust_obs[valid]
    interval_idx = np.searchsorted(ends, ts, side="left")
    valid_interval = (interval_idx >= 0) & (interval_idx < n_intervals)
    if not np.any(valid_interval):
        return out

    ts = ts[valid_interval]
    gust = gust[valid_interval]
    interval_idx = interval_idx[valid_interval]

    strict_inside = ts > starts[interval_idx]
    if not np.any(strict_inside):
        return out

    interval_idx = interval_idx[strict_inside]
    gust = gust[strict_inside]

    tmp = np.full(n_intervals, -np.inf, dtype=np.float64)
    np.maximum.at(tmp, interval_idx, gust)
    tmp[tmp == -np.inf] = np.nan
    return tmp


def aggregate_hourly_overlap(ts_sec: np.ndarray, precip_inc: np.ndarray, gust: np.ndarray) -> pd.DataFrame:
    if len(ts_sec) == 0:
        return pd.DataFrame(
            columns=[
                "hour",
                "precip_sum_h_m1",
                "precip_max_h_m1",
                "gust_h_m1",
                "coverage_h_m1",
                "max_gap_h_min_m1",
                "n_obs_h_m1",
            ]
        )

    start_hour = int((ts_sec.min() // 3600) * 3600)
    end_hour = int((ts_sec.max() // 3600) * 3600)
    n_hours = int((end_hour - start_hour) // 3600 + 1)
    hour_sec = start_hour + np.arange(n_hours, dtype=np.int64) * 3600

    precip_sum = np.zeros(n_hours, dtype=np.float64)
    precip_max = np.full(n_hours, np.nan, dtype=np.float64)
    coverage_sec = np.zeros(n_hours, dtype=np.float64)
    max_gap_sec = np.zeros(n_hours, dtype=np.float64)
    n_obs_h = np.zeros(n_hours, dtype=np.int64)
    gust_max = np.full(n_hours, np.nan, dtype=np.float64)

    obs_hour_idx = ((ts_sec // 3600) - (start_hour // 3600)).astype(np.int64)
    np.add.at(n_obs_h, obs_hour_idx, 1)

    gust_valid = np.isfinite(gust)
    if np.any(gust_valid):
        tmp = np.full(n_hours, -np.inf, dtype=np.float64)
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
            dtv = dt[valid].astype(np.float64)
            mv = m[valid].astype(np.float64)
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
                    overlap0 = (h0[short2] + 3600 - t0v[short2]).astype(np.float64)
                    overlap1 = (t1v[short2] - h1[short2]).astype(np.float64)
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

    return pd.DataFrame(
        {
            "hour": pd.to_datetime(hour_sec, unit="s"),
            "precip_sum_h_m1": precip_sum,
            "precip_max_h_m1": precip_max,
            "gust_h_m1": gust_max,
            "coverage_h_m1": np.clip(coverage_sec / 3600.0, 0.0, 1.0),
            "max_gap_h_min_m1": max_gap_sec / 60.0,
            "n_obs_h_m1": n_obs_h,
        }
    )


def aggregate_hourly_naive(ts_sec: np.ndarray, precip_inc: np.ndarray, gust: np.ndarray) -> pd.DataFrame:
    if len(ts_sec) < 2:
        return pd.DataFrame(
            columns=[
                "hour",
                "precip_sum_h_m0",
                "precip_max_h_m0",
                "gust_h_m0",
                "n_obs_h_m0",
                "n_precip_nonzero_h_m0",
                "intermittency_proxy_h",
                "concentration_proxy_h",
            ]
        )

    df = pd.DataFrame(
        {
            "ts_sec": ts_sec[1:],
            "precip": precip_inc[1:],
            "gust": gust[1:],
            "dt_sec": np.diff(ts_sec).astype(np.float64),
        }
    )
    df["precip_intensity"] = np.divide(
        df["precip"].to_numpy(dtype=np.float64) * 3600.0,
        df["dt_sec"].to_numpy(dtype=np.float64),
        out=np.full(len(df), np.nan, dtype=np.float64),
        where=df["dt_sec"].to_numpy(dtype=np.float64) > 0,
    )
    df["hour"] = pd.to_datetime((df["ts_sec"] // 3600) * 3600, unit="s")
    df["precip_nonzero"] = (np.isfinite(df["precip"]) & (df["precip"] > 0)).astype(np.int64)

    g = df.groupby("hour", sort=False)
    out = pd.DataFrame(
        {
            "precip_sum_h_m0": g["precip"].sum(min_count=1),
            "precip_max_h_m0": g["precip_intensity"].max(),
            "gust_h_m0": g["gust"].max(),
            "n_obs_h_m0": g.size(),
            "n_precip_nonzero_h_m0": g["precip_nonzero"].sum(),
        }
    ).reset_index()

    out["intermittency_proxy_h"] = np.divide(
        out["n_precip_nonzero_h_m0"].to_numpy(dtype=np.float64),
        out["n_obs_h_m0"].to_numpy(dtype=np.float64),
        out=np.zeros(len(out), dtype=np.float64),
        where=out["n_obs_h_m0"].to_numpy(dtype=np.float64) > 0,
    )
    precip_sum_arr = out["precip_sum_h_m0"].to_numpy(dtype=np.float64)
    precip_max_arr = out["precip_max_h_m0"].to_numpy(dtype=np.float64)
    out["concentration_proxy_h"] = np.divide(
        precip_max_arr,
        precip_sum_arr,
        out=np.zeros(len(out), dtype=np.float64),
        where=precip_sum_arr > 0,
    )
    out["concentration_proxy_h"] = out["concentration_proxy_h"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["concentration_proxy_h"] = out["concentration_proxy_h"].clip(lower=0.0, upper=1.0)
    return out


def quantile_metrics(ref: np.ndarray, pred: np.ndarray, domain_mask: np.ndarray, q: float) -> dict[str, float | int]:
    valid = domain_mask & np.isfinite(ref) & np.isfinite(pred)
    n = int(valid.sum())
    if n == 0:
        return {
            "n_hours": 0,
            "ref_q": np.nan,
            "pred_q": np.nan,
            "abs_bias": np.nan,
            "rel_bias_pct": np.nan,
        }

    ref_q = float(np.quantile(ref[valid], q))
    pred_q = float(np.quantile(pred[valid], q))
    abs_bias = pred_q - ref_q
    rel_bias = np.nan if ref_q == 0 else (pred_q / ref_q - 1.0) * 100.0
    return {
        "n_hours": n,
        "ref_q": ref_q,
        "pred_q": pred_q,
        "abs_bias": abs_bias,
        "rel_bias_pct": rel_bias,
    }


def topk_metrics(ref: np.ndarray, pred: np.ndarray, domain_mask: np.ndarray, k: int) -> dict[str, float | int | bool]:
    valid = domain_mask & np.isfinite(ref) & np.isfinite(pred)
    n = int(valid.sum())
    if n < k:
        return {
            "n_hours": n,
            "eligible": False,
            "overlap_count": np.nan,
            "missed_count": np.nan,
            "missed_rate": np.nan,
            "cutoff_pred_k": np.nan,
        }

    idx = np.flatnonzero(valid)
    ref_v = ref[valid]
    pred_v = pred[valid]
    order_ref = np.lexsort((idx, -ref_v))
    order_pred = np.lexsort((idx, -pred_v))
    top_ref = idx[order_ref[:k]]
    top_pred = idx[order_pred[:k]]
    overlap = int(np.intersect1d(top_ref, top_pred).size)
    missed = int(k - overlap)
    cutoff = float(pred_v[order_pred[k - 1]])
    return {
        "n_hours": n,
        "eligible": True,
        "overlap_count": overlap,
        "missed_count": missed,
        "missed_rate": missed / k,
        "cutoff_pred_k": cutoff,
    }


def _build_bin_column(values: pd.Series, bins: list[float]) -> pd.Series:
    out = pd.cut(values, bins=bins, labels=False, include_lowest=True, right=False)
    return out.astype("float64").fillna(-1.0).astype("int16")


def add_cafe_feature_bins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["coverage_bin"] = _build_bin_column(out["coverage_h_m1"], [0.0, 0.6, 0.8, 0.9, 0.95, 0.99, 1.000001])
    out["max_gap_bin"] = _build_bin_column(out["max_gap_h_min_m1"], [0.0, 5.0, 10.0, 20.0, 30.0, 60.0, 180.0, 1.0e9])
    out["n_obs_bin"] = _build_bin_column(out["n_obs_h_m1"].astype(float), [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 12.0, 1.0e9])
    out["conc_bin"] = _build_bin_column(out["concentration_proxy_h"], [0.0, 0.1, 0.25, 0.5, 0.75, 1.000001])
    out["interm_bin"] = _build_bin_column(out["intermittency_proxy_h"], [0.0, 0.2, 0.4, 0.6, 0.8, 1.000001])
    return out


def _fit_quantile_table(
    train: pd.DataFrame,
    group_cols: list[str],
    err_col: str,
    min_count: int,
) -> pd.DataFrame:
    if train.empty:
        return pd.DataFrame(columns=group_cols + ["err_p10", "err_p50", "err_p90", "n"])
    q = (
        train.groupby(group_cols, observed=True)[err_col]
        .quantile([0.1, 0.5, 0.9])
        .unstack()
        .rename(columns={0.1: "err_p10", 0.5: "err_p50", 0.9: "err_p90"})
    )
    n = train.groupby(group_cols, observed=True)[err_col].size().rename("n")
    table = q.join(n).reset_index()
    return table[table["n"] >= min_count].reset_index(drop=True)


def fit_apply_cafe(
    df: pd.DataFrame,
    target_ref_col: str,
    target_m1_col: str,
    method_suffix: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    out = df.copy()
    valid = np.isfinite(out[target_ref_col]) & np.isfinite(out[target_m1_col])
    train = out.loc[valid].copy()
    train["err"] = train[target_ref_col] - train[target_m1_col]

    if train.empty:
        out[f"{method_suffix}_pred"] = out[target_m1_col]
        out[f"{method_suffix}_p10"] = out[target_m1_col]
        out[f"{method_suffix}_p90"] = out[target_m1_col]
        return out, {"global_p10": 0.0, "global_p50": 0.0, "global_p90": 0.0}

    levels = [
        (
            [
                "delta_min",
                "phase_min",
                "jitter_proxy",
                "coverage_bin",
                "max_gap_bin",
                "n_obs_bin",
                "conc_bin",
                "interm_bin",
            ],
            80,
        ),
        (
            ["delta_min", "phase_min", "jitter_proxy", "coverage_bin", "max_gap_bin", "n_obs_bin"],
            40,
        ),
        (["delta_min", "phase_min", "jitter_proxy", "coverage_bin"], 20),
        (["delta_min", "phase_min", "jitter_proxy"], 10),
    ]

    tables: list[tuple[list[str], pd.DataFrame]] = []
    for cols, min_n in levels:
        table = _fit_quantile_table(train=train, group_cols=cols, err_col="err", min_count=min_n)
        if not table.empty:
            tables.append((cols, table))

    global_p10, global_p50, global_p90 = np.quantile(train["err"].to_numpy(dtype=np.float64), [0.1, 0.5, 0.9])

    corr_p10 = pd.Series(np.nan, index=out.index, dtype="float64")
    corr_p50 = pd.Series(np.nan, index=out.index, dtype="float64")
    corr_p90 = pd.Series(np.nan, index=out.index, dtype="float64")

    for cols, table in tables:
        merged = out[cols].merge(table, on=cols, how="left")
        mask = corr_p50.isna() & merged["err_p50"].notna()
        if mask.any():
            corr_p10.loc[mask] = merged.loc[mask, "err_p10"].to_numpy(dtype=np.float64)
            corr_p50.loc[mask] = merged.loc[mask, "err_p50"].to_numpy(dtype=np.float64)
            corr_p90.loc[mask] = merged.loc[mask, "err_p90"].to_numpy(dtype=np.float64)

    corr_p10 = corr_p10.fillna(float(global_p10))
    corr_p50 = corr_p50.fillna(float(global_p50))
    corr_p90 = corr_p90.fillna(float(global_p90))

    out[f"{method_suffix}_pred"] = out[target_m1_col] + corr_p50
    out[f"{method_suffix}_p10"] = out[target_m1_col] + corr_p10
    out[f"{method_suffix}_p90"] = out[target_m1_col] + corr_p90

    return out, {
        "global_p10": float(global_p10),
        "global_p50": float(global_p50),
        "global_p90": float(global_p90),
    }


def build_station_models(
    clean: pd.DataFrame,
    ref: pd.DataFrame,
    stations: list[str],
) -> dict[str, dict[str, object]]:
    models: dict[str, dict[str, object]] = {}
    for st in stations:
        obs_st = clean[clean["st"] == st].copy()
        ref_st = ref[ref["st"] == st].copy()
        if obs_st.empty or ref_st.empty or len(obs_st) < 3:
            continue

        obs_st = obs_st.sort_values("ts").drop_duplicates(subset=["ts"], keep="last").reset_index(drop=True)
        ts_sec = (
            obs_st["ts"].astype("datetime64[ns]").astype("int64").to_numpy(dtype=np.int64) // 1_000_000_000
        )
        if np.any(np.diff(ts_sec) <= 0):
            continue

        precip_obs = pd.to_numeric(obs_st["precip"], errors="coerce").to_numpy(dtype=np.float64)
        gust_obs = pd.to_numeric(obs_st["gust"], errors="coerce").to_numpy(dtype=np.float64)
        model = build_cumulative_model(ts_sec=ts_sec, precip_obs=precip_obs)
        if len(model["starts"]) == 0:
            continue

        ref_station = ref_st[
            [
                "hour",
                "precip_sum_h",
                "precip_max_h",
                "gust_h",
                "coverage_h",
                "max_gap_h_min",
                "n_obs_h",
            ]
        ].rename(
            columns={
                "precip_sum_h": "precip_sum_h_ref",
                "precip_max_h": "precip_max_h_ref",
                "gust_h": "gust_h_ref",
                "coverage_h": "coverage_h_ref",
                "max_gap_h_min": "max_gap_h_min_ref",
                "n_obs_h": "n_obs_h_ref",
            }
        )
        ref_station["hour"] = pd.to_datetime(ref_station["hour"])
        ref_station = ref_station.sort_values("hour").reset_index(drop=True)

        models[st] = {
            "ts_sec": ts_sec,
            "precip_obs": precip_obs,
            "gust_obs": gust_obs,
            "ref_station": ref_station,
            "min_sec": int(ts_sec[0]),
            "max_sec": int(ts_sec[-1]),
            **model,
        }
    return models


def build_station_scenario_pairs(
    station_model: dict[str, object],
    delta_min: int,
    phase_min: int,
    jitter_mode: str,
    jitter_abs_min: float,
    seed: int,
    station_id: str,
) -> pd.DataFrame:
    ts_sec = station_model["ts_sec"]  # type: ignore[index]
    gust_obs = station_model["gust_obs"]  # type: ignore[index]
    ref_station = station_model["ref_station"]  # type: ignore[index]

    base_bounds = make_schedule_bounds(
        min_sec=int(station_model["min_sec"]),  # type: ignore[index]
        max_sec=int(station_model["max_sec"]),  # type: ignore[index]
        delta_min=delta_min,
        phase_min=phase_min,
    )
    if jitter_mode == "J1":
        rng = np.random.default_rng(stable_seed(seed, station_id, delta_min, phase_min))
        bounds = apply_jitter(base_bounds, jitter_abs_min, rng)
    else:
        bounds = base_bounds

    if bounds.size < 2:
        return pd.DataFrame()

    cum_mass_at_bounds = eval_cumulative_piecewise(
        query_sec=bounds,
        starts=station_model["starts"],  # type: ignore[index]
        ends=station_model["ends"],  # type: ignore[index]
        dt=station_model["dt"],  # type: ignore[index]
        value=station_model["mass"],  # type: ignore[index]
        cum_before=station_model["cum_mass_before"],  # type: ignore[index]
        total_value=float(station_model["total_mass"]),  # type: ignore[index]
    )
    cum_known_at_bounds = eval_cumulative_piecewise(
        query_sec=bounds,
        starts=station_model["starts"],  # type: ignore[index]
        ends=station_model["ends"],  # type: ignore[index]
        dt=station_model["dt"],  # type: ignore[index]
        value=station_model["known_sec"],  # type: ignore[index]
        cum_before=station_model["cum_known_before"],  # type: ignore[index]
        total_value=float(station_model["total_known_sec"]),  # type: ignore[index]
    )

    precip_inc = np.full(bounds.size, np.nan, dtype=np.float64)
    interval_mass = np.diff(cum_mass_at_bounds)
    interval_known_sec = np.diff(cum_known_at_bounds)
    interval_dt_sec = np.diff(bounds).astype(np.float64)

    small_neg = (interval_mass < 0) & (interval_mass >= -1e-8)
    large_neg = interval_mass < -1e-8
    if np.any(small_neg):
        interval_mass[small_neg] = 0.0
    if np.any(large_neg):
        interval_mass[large_neg] = np.nan
    precip_inc[1:] = interval_mass

    gust_interval = interval_max_gust(
        obs_ts_sec=ts_sec,  # type: ignore[arg-type]
        gust_obs=gust_obs,  # type: ignore[arg-type]
        starts=bounds[:-1],
        ends=bounds[1:],
    )
    gust_deg = np.full(bounds.size, np.nan, dtype=np.float64)
    gust_deg[1:] = gust_interval

    m0_hourly = aggregate_hourly_naive(ts_sec=bounds, precip_inc=precip_inc, gust=gust_deg)
    m1_hourly = aggregate_hourly_overlap(ts_sec=bounds, precip_inc=precip_inc, gust=gust_deg)

    paired = (
        ref_station.merge(m0_hourly, on="hour", how="inner")
        .merge(m1_hourly, on="hour", how="inner")
        .sort_values("hour")
        .reset_index(drop=True)
    )
    if paired.empty:
        return paired

    paired["st"] = station_id
    paired["delta_min"] = int(delta_min)
    paired["phase_min"] = int(phase_min)
    paired["jitter_mode"] = jitter_mode
    paired["jitter_proxy"] = 1 if jitter_mode == "J1" else 0
    paired["median_interval_min"] = float(np.nanmedian(interval_dt_sec / 60.0))
    paired["p95_interval_min"] = float(np.nanquantile(interval_dt_sec / 60.0, 0.95))
    paired["mean_interval_coverage"] = float(
        np.nanmean(
            np.divide(
                interval_known_sec,
                interval_dt_sec,
                out=np.zeros_like(interval_known_sec, dtype=np.float64),
                where=interval_dt_sec > 0,
            )
        )
    )
    paired["n_large_negative_interval_mass"] = int(np.sum(large_neg))
    return paired


def evaluate_station_method(
    st_df: pd.DataFrame,
    method_name: str,
    pred_cols: dict[str, str],
    precip_quantiles: list[float],
    topk_values: list[int],
    coverage_tau: float | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object] | None]:
    if coverage_tau is not None:
        keep_mask = st_df["coverage_h_m1"] >= coverage_tau
    else:
        keep_mask = pd.Series(True, index=st_df.index)

    discard_row = None
    if coverage_tau is not None:
        n_total = int(len(st_df))
        n_keep = int(keep_mask.sum())
        discard_row = {
            "method": method_name,
            "tau": coverage_tau,
            "st": st_df["st"].iloc[0],
            "delta_min": int(st_df["delta_min"].iloc[0]),
            "phase_min": int(st_df["phase_min"].iloc[0]),
            "jitter_mode": st_df["jitter_mode"].iloc[0],
            "n_total_hours": n_total,
            "n_kept_hours": n_keep,
            "pct_hours_discarded": np.nan if n_total == 0 else (n_total - n_keep) * 100.0 / n_total,
        }

    q_rows: list[dict[str, object]] = []
    t_rows: list[dict[str, object]] = []
    e_rows: list[dict[str, object]] = []

    ref_precip_sum = st_df["precip_sum_h_ref"].to_numpy(dtype=np.float64)
    ref_gust = st_df["gust_h_ref"].to_numpy(dtype=np.float64)
    wet_masks = [
        ("wet_ge_0.1mm", 0.1, ref_precip_sum >= 0.1),
        ("wet_ge_1.0mm", 1.0, ref_precip_sum >= 1.0),
        ("wet_ge_5.0mm", 5.0, ref_precip_sum >= 5.0),
    ]
    wind_quantiles = [0.95, 0.99]
    months = st_df["hour"].dt.month.to_numpy(dtype=np.int64)
    season_defs = [
        ("ALL", np.ones(len(st_df), dtype=bool)),
        ("DJF", np.isin(months, [12, 1, 2])),
        ("JJA", np.isin(months, [6, 7, 8])),
    ]

    base_meta = {
        "method": method_name,
        "st": st_df["st"].iloc[0],
        "delta_min": int(st_df["delta_min"].iloc[0]),
        "phase_min": int(st_df["phase_min"].iloc[0]),
        "jitter_mode": st_df["jitter_mode"].iloc[0],
    }

    keep_arr = keep_mask.to_numpy(dtype=bool)
    ref_cols = {
        "precip_sum_h": "precip_sum_h_ref",
        "precip_max_h": "precip_max_h_ref",
        "gust_h": "gust_h_ref",
    }

    for season_name, season_mask in season_defs:
        # precipitation quantiles only on wet domains
        for variable in ("precip_sum_h", "precip_max_h"):
            ref_vals = st_df[ref_cols[variable]].to_numpy(dtype=np.float64)
            pred_vals = st_df[pred_cols[variable]].to_numpy(dtype=np.float64)
            for domain_name, wet_thr, wet_mask in wet_masks:
                domain_mask = wet_mask & keep_arr & season_mask
                for q in precip_quantiles:
                    qm = quantile_metrics(ref=ref_vals, pred=pred_vals, domain_mask=domain_mask, q=q)
                    q_rows.append(
                        {
                            **base_meta,
                            "season": season_name,
                            "variable": variable,
                            "domain": domain_name,
                            "wet_threshold_mm": wet_thr,
                            "quantile": q,
                            **qm,
                        }
                    )

        # wind quantiles on all-hours + high-wind domain
        ref_vals_g = st_df["gust_h_ref"].to_numpy(dtype=np.float64)
        pred_vals_g = st_df[pred_cols["gust_h"]].to_numpy(dtype=np.float64)
        all_mask = keep_arr & season_mask
        valid_thr = all_mask & np.isfinite(ref_vals_g)
        high_mask = np.zeros(len(st_df), dtype=bool)
        if np.any(valid_thr):
            thr = float(np.quantile(ref_vals_g[valid_thr], 0.9))
            high_mask = all_mask & (ref_vals_g >= thr) & np.isfinite(ref_vals_g)
        wind_domains = [("all_hours", None, all_mask), ("high_wind_p90", None, high_mask)]
        for domain_name, wet_thr, domain_mask in wind_domains:
            for q in wind_quantiles:
                qm = quantile_metrics(ref=ref_vals_g, pred=pred_vals_g, domain_mask=domain_mask, q=q)
                q_rows.append(
                    {
                        **base_meta,
                        "season": season_name,
                        "variable": "gust_h",
                        "domain": domain_name,
                        "wet_threshold_mm": wet_thr,
                        "quantile": q,
                        **qm,
                    }
                )

        # top-k only for precipitation intensity maxima in wet domains
        ref_vals_max = st_df["precip_max_h_ref"].to_numpy(dtype=np.float64)
        pred_vals_max = st_df[pred_cols["precip_max_h"]].to_numpy(dtype=np.float64)
        for domain_name, wet_thr, wet_mask in wet_masks:
            domain_mask = wet_mask & keep_arr & season_mask
            for k in topk_values:
                tk = topk_metrics(ref=ref_vals_max, pred=pred_vals_max, domain_mask=domain_mask, k=k)
                t_rows.append(
                    {
                        **base_meta,
                        "season": season_name,
                        "variable": "precip_max_h",
                        "domain": domain_name,
                        "wet_threshold_mm": wet_thr,
                        "k": k,
                        **tk,
                    }
                )

        # exceedance distortion on precipitation intensity maxima
        thresholds = [5.0, 10.0, 20.0]
        for domain_name, wet_thr, wet_mask in wet_masks:
            domain_mask = wet_mask & keep_arr & season_mask
            valid = domain_mask & np.isfinite(ref_vals_max) & np.isfinite(pred_vals_max)
            for u in thresholds:
                ref_count = int(np.sum(valid & (ref_vals_max >= u)))
                pred_count = int(np.sum(valid & (pred_vals_max >= u)))
                delta_rel = np.nan if ref_count == 0 else (pred_count - ref_count) / ref_count
                e_rows.append(
                    {
                        **base_meta,
                        "season": season_name,
                        "variable": "precip_max_h",
                        "domain": domain_name,
                        "wet_threshold_mm": wet_thr,
                        "threshold_mm_per_h": u,
                        "n_hours": int(np.sum(valid)),
                        "count_ref": ref_count,
                        "count_pred": pred_count,
                        "delta_count_rel": delta_rel,
                    }
                )

    return q_rows, t_rows, e_rows, discard_row


def summarize_quantiles(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    return (
        df.groupby(
            ["method", "season", "variable", "domain", "wet_threshold_mm", "quantile", "delta_min", "jitter_mode"],
            dropna=False,
        )
        .agg(
            n_groups=("n_hours", "count"),
            n_groups_n_ge_100=("n_hours", lambda s: int((s >= 100).sum())),
            n_groups_valid_bias=("rel_bias_pct", lambda s: int(pd.Series(s).notna().sum())),
            median_rel_bias_pct=("rel_bias_pct", "median"),
            mean_rel_bias_pct=("rel_bias_pct", "mean"),
            p10_rel_bias_pct=("rel_bias_pct", lambda s: pd.Series(s).quantile(0.10)),
            p90_rel_bias_pct=("rel_bias_pct", lambda s: pd.Series(s).quantile(0.90)),
            median_abs_bias=("abs_bias", "median"),
            median_n_hours=("n_hours", "median"),
            min_n_hours=("n_hours", "min"),
        )
        .reset_index()
    )


def summarize_topk(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    return (
        df.groupby(
            ["method", "season", "variable", "domain", "wet_threshold_mm", "k", "delta_min", "jitter_mode"],
            dropna=False,
        )
        .agg(
            n_groups=("n_hours", "count"),
            n_eligible=("eligible", lambda s: int(pd.Series(s).fillna(False).sum())),
            median_missed_rate=("missed_rate", "median"),
            mean_missed_rate=("missed_rate", "mean"),
            p10_missed_rate=("missed_rate", lambda s: pd.Series(s).quantile(0.10)),
            p90_missed_rate=("missed_rate", lambda s: pd.Series(s).quantile(0.90)),
            median_overlap_count=("overlap_count", "median"),
            median_n_hours=("n_hours", "median"),
            min_n_hours=("n_hours", "min"),
        )
        .reset_index()
    )


def summarize_exceedance(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    return (
        df.groupby(
            ["method", "season", "variable", "domain", "wet_threshold_mm", "threshold_mm_per_h", "delta_min", "jitter_mode"],
            dropna=False,
        )
        .agg(
            n_groups=("n_hours", "count"),
            n_groups_ref_count_gt0=("count_ref", lambda s: int((s > 0).sum())),
            median_delta_count_rel=("delta_count_rel", "median"),
            mean_delta_count_rel=("delta_count_rel", "mean"),
            p10_delta_count_rel=("delta_count_rel", lambda s: pd.Series(s).quantile(0.10)),
            p90_delta_count_rel=("delta_count_rel", lambda s: pd.Series(s).quantile(0.90)),
            median_n_hours=("n_hours", "median"),
            min_n_hours=("n_hours", "min"),
        )
        .reset_index()
    )


def summarize_phase_sensitivity(quantiles_df: pd.DataFrame, topk_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if quantiles_df.empty:
        q_phase = pd.DataFrame()
    else:
        q_phase = (
            quantiles_df.groupby(
                [
                    "method",
                    "season",
                    "variable",
                    "domain",
                    "wet_threshold_mm",
                    "quantile",
                    "st",
                    "delta_min",
                    "jitter_mode",
                ],
                dropna=False,
            )["rel_bias_pct"]
            .agg(
                phase_median="median",
                phase_p10=lambda s: pd.Series(s).quantile(0.10),
                phase_p90=lambda s: pd.Series(s).quantile(0.90),
                phase_range=lambda s: pd.Series(s).quantile(0.90) - pd.Series(s).quantile(0.10),
            )
            .reset_index()
        )

    if topk_df.empty:
        t_phase = pd.DataFrame()
    else:
        t_phase = (
            topk_df.groupby(
                [
                    "method",
                    "season",
                    "variable",
                    "domain",
                    "wet_threshold_mm",
                    "k",
                    "st",
                    "delta_min",
                    "jitter_mode",
                ],
                dropna=False,
            )["missed_rate"]
            .agg(
                phase_median="median",
                phase_p10=lambda s: pd.Series(s).quantile(0.10),
                phase_p90=lambda s: pd.Series(s).quantile(0.90),
                phase_range=lambda s: pd.Series(s).quantile(0.90) - pd.Series(s).quantile(0.10),
            )
            .reset_index()
        )

    return q_phase, t_phase


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    deltas = parse_int_list(args.deltas_min)
    precip_quantiles = parse_float_list(args.quantiles)
    topk_values = parse_int_list(args.topk)
    methods_requested = [m.strip() for m in args.methods.split(",") if m.strip()]
    valid_methods = {"M0_naive", "M1_overlap", "M2_cov0.8", "M2_cov0.9", "M3_cafe"}
    unknown_methods = [m for m in methods_requested if m not in valid_methods]
    if unknown_methods:
        raise ValueError(f"Unknown methods: {unknown_methods}. Valid: {sorted(valid_methods)}")
    if not methods_requested:
        raise ValueError("No methods requested.")

    if any(delta <= 0 for delta in deltas):
        raise ValueError("All deltas must be positive.")
    if any((delta % 5) != 0 for delta in deltas):
        raise ValueError("All deltas must be multiples of 5 minutes.")
    if any((q <= 0) or (q >= 1) for q in precip_quantiles):
        raise ValueError("Precipitation quantiles must be in (0,1).")

    period_start_utc = parse_utc_timestamp(args.period_start_utc)
    period_end_utc = parse_utc_timestamp(args.period_end_utc)
    if period_end_utc < period_start_utc:
        raise ValueError("period_end_utc must be >= period_start_utc.")
    period_start = period_start_utc.tz_convert("UTC").tz_localize(None)
    period_end = period_end_utc.tz_convert("UTC").tz_localize(None)
    period_total_hours = int(((period_end - period_start).total_seconds() // 3600) + 1)
    period_total_days = int(((period_end.normalize() - period_start.normalize()).days) + 1)

    stations_df = pd.read_csv(args.stations_csv)
    stations = stations_df["st"].dropna().astype(str).unique().tolist()
    if not stations:
        raise RuntimeError("No stations found in stations CSV.")

    clean = pd.read_parquet(args.clean_obs)
    ref = pd.read_parquet(args.ref_hourly)
    clean["ts"] = pd.to_datetime(clean["ts"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
    ref["hour"] = pd.to_datetime(ref["hour"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
    clean = clean[clean["st"].astype(str).isin(stations)].copy()
    ref = ref[ref["st"].astype(str).isin(stations)].copy()
    clean = clean[(clean["ts"] >= period_start) & (clean["ts"] <= period_end)].copy()
    ref = ref[(ref["hour"] >= period_start.floor("h")) & (ref["hour"] <= period_end.floor("h"))].copy()

    # Station-level availability and timing diagnostics for the frozen 3-year window.
    station_meta_rows: list[dict[str, object]] = []
    for st in stations:
        obs_st = clean[clean["st"] == st].copy()
        ref_st = ref[ref["st"] == st].copy()
        if obs_st.empty:
            station_meta_rows.append(
                {
                    "st": st,
                    "period_start_utc": period_start,
                    "period_end_utc": period_end,
                    "n_obs": 0,
                    "n_ref_hours": int(len(ref_st)),
                    "effective_hour_ratio": 0.0 if period_total_hours > 0 else np.nan,
                    "active_days": 0,
                    "active_day_ratio": 0.0 if period_total_days > 0 else np.nan,
                    "min_ts": pd.NaT,
                    "max_ts": pd.NaT,
                    "pct_dt5": np.nan,
                    "pct_offgrid_5min": np.nan,
                    "median_abs_jitter_min_5grid": np.nan,
                    "p95_abs_jitter_min_5grid": np.nan,
                    "max_gap_min": np.nan,
                    "p95_gap_min": np.nan,
                    "n_gaps_gt_30min": 0,
                }
            )
            continue

        obs_st = obs_st.sort_values("ts").drop_duplicates(subset=["ts"], keep="last").reset_index(drop=True)
        ts = obs_st["ts"]
        ts_ns = ts.astype("datetime64[ns]").astype("int64").to_numpy(dtype=np.int64)
        ts_sec = (ts_ns // 1_000_000_000).astype(np.int64)
        dt_min = np.diff(ts_sec) / 60.0
        valid_dt = dt_min[dt_min > 0]
        pct_dt5 = float(np.mean((valid_dt >= 4.5) & (valid_dt < 5.5)) * 100.0) if valid_dt.size else np.nan

        # Empirical jitter against 5-minute grid (timestamp offset to nearest 5-min boundary).
        sec_of_day = (ts_sec % 86400).astype(np.int64)
        offset_sec = np.abs((sec_of_day % 300).astype(np.int64))
        offset_sec = np.minimum(offset_sec, 300 - offset_sec)
        abs_jitter_min = offset_sec / 60.0
        pct_offgrid = float(np.mean(offset_sec > 0) * 100.0) if offset_sec.size else np.nan

        active_days = int(ts.dt.date.nunique())
        station_meta_rows.append(
            {
                "st": st,
                "period_start_utc": period_start,
                "period_end_utc": period_end,
                "n_obs": int(len(obs_st)),
                "n_ref_hours": int(len(ref_st)),
                "effective_hour_ratio": np.nan if period_total_hours <= 0 else len(ref_st) / period_total_hours,
                "active_days": active_days,
                "active_day_ratio": np.nan if period_total_days <= 0 else active_days / period_total_days,
                "min_ts": ts.min(),
                "max_ts": ts.max(),
                "pct_dt5": pct_dt5,
                "pct_offgrid_5min": pct_offgrid,
                "median_abs_jitter_min_5grid": float(np.median(abs_jitter_min)) if abs_jitter_min.size else np.nan,
                "p95_abs_jitter_min_5grid": float(np.quantile(abs_jitter_min, 0.95)) if abs_jitter_min.size else np.nan,
                "max_gap_min": float(np.max(valid_dt)) if valid_dt.size else np.nan,
                "p95_gap_min": float(np.quantile(valid_dt, 0.95)) if valid_dt.size else np.nan,
                "n_gaps_gt_30min": int(np.sum(valid_dt > 30.0)) if valid_dt.size else 0,
            }
        )
    station_meta_df = pd.DataFrame(station_meta_rows)

    station_models = build_station_models(clean=clean, ref=ref, stations=stations)
    stations_used = sorted(station_models.keys())
    if not stations_used:
        raise RuntimeError("No stations available after building station models.")

    jitter_modes = ["J0", "J1"] if args.include_jitter else ["J0"]
    scenario_defs: list[tuple[int, int, str]] = []
    for delta_min in deltas:
        phases = list(range(0, delta_min, 5))
        for phase_min in phases:
            for jitter_mode in jitter_modes:
                scenario_defs.append((delta_min, phase_min, jitter_mode))

    quantile_rows: list[dict[str, object]] = []
    topk_rows: list[dict[str, object]] = []
    exceed_rows: list[dict[str, object]] = []
    coverage_rows: list[dict[str, object]] = []
    interval_rows: list[dict[str, object]] = []
    scenario_diag_rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []

    for delta_min, phase_min, jitter_mode in scenario_defs:
        station_frames: list[pd.DataFrame] = []
        for st in stations_used:
            try:
                frame = build_station_scenario_pairs(
                    station_model=station_models[st],
                    delta_min=delta_min,
                    phase_min=phase_min,
                    jitter_mode=jitter_mode,
                    jitter_abs_min=args.jitter_abs_min,
                    seed=args.seed,
                    station_id=st,
                )
                if frame.empty:
                    failures.append(
                        {
                            "st": st,
                            "delta_min": delta_min,
                            "phase_min": phase_min,
                            "jitter_mode": jitter_mode,
                            "type": "empty_paired",
                        }
                    )
                    continue
                station_frames.append(frame)
            except Exception as exc:
                failures.append(
                    {
                        "st": st,
                        "delta_min": delta_min,
                        "phase_min": phase_min,
                        "jitter_mode": jitter_mode,
                        "type": "scenario_exception",
                        "reason": str(exc),
                    }
                )

        if not station_frames:
            continue

        scenario_df = pd.concat(station_frames, ignore_index=True)
        cafe_sum_diag = {"global_p50": np.nan}
        cafe_max_diag = {"global_p50": np.nan}
        if "M3_cafe" in methods_requested:
            scenario_df = add_cafe_feature_bins(scenario_df)
            scenario_df, cafe_sum_diag = fit_apply_cafe(
                df=scenario_df,
                target_ref_col="precip_sum_h_ref",
                target_m1_col="precip_sum_h_m1",
                method_suffix="cafe_precip_sum",
            )
            scenario_df, cafe_max_diag = fit_apply_cafe(
                df=scenario_df,
                target_ref_col="precip_max_h_ref",
                target_m1_col="precip_max_h_m1",
                method_suffix="cafe_precip_max",
            )

        scenario_diag_rows.append(
            {
                "delta_min": delta_min,
                "phase_min": phase_min,
                "jitter_mode": jitter_mode,
                "n_rows": int(len(scenario_df)),
                "n_stations": int(scenario_df["st"].nunique()),
                "median_interval_min": float(scenario_df["median_interval_min"].median()),
                "median_coverage_h_m1": float(scenario_df["coverage_h_m1"].median()),
                "p10_coverage_h_m1": float(scenario_df["coverage_h_m1"].quantile(0.10)),
                "cafe_sum_global_p50_err": cafe_sum_diag["global_p50"],
                "cafe_max_global_p50_err": cafe_max_diag["global_p50"],
                "n_large_negative_interval_mass_total": int(scenario_df["n_large_negative_interval_mass"].sum()),
            }
        )

        for st, st_df in scenario_df.groupby("st", sort=False):
            st_df = st_df.sort_values("hour").reset_index(drop=True)

            method_specs = [
                (
                    "M0_naive",
                    {
                        "precip_sum_h": "precip_sum_h_m0",
                        "precip_max_h": "precip_max_h_m0",
                        "gust_h": "gust_h_m0",
                    },
                    None,
                ),
                (
                    "M1_overlap",
                    {
                        "precip_sum_h": "precip_sum_h_m1",
                        "precip_max_h": "precip_max_h_m1",
                        "gust_h": "gust_h_m1",
                    },
                    None,
                ),
                (
                    "M2_cov0.8",
                    {
                        "precip_sum_h": "precip_sum_h_m1",
                        "precip_max_h": "precip_max_h_m1",
                        "gust_h": "gust_h_m1",
                    },
                    0.8,
                ),
                (
                    "M2_cov0.9",
                    {
                        "precip_sum_h": "precip_sum_h_m1",
                        "precip_max_h": "precip_max_h_m1",
                        "gust_h": "gust_h_m1",
                    },
                    0.9,
                ),
                (
                    "M3_cafe",
                    {
                        "precip_sum_h": "cafe_precip_sum_pred",
                        "precip_max_h": "cafe_precip_max_pred",
                        "gust_h": "gust_h_m1",
                    },
                    None,
                ),
            ]

            for method_name, pred_cols, tau in method_specs:
                if method_name not in methods_requested:
                    continue
                q_rows, t_rows, e_rows, discard_row = evaluate_station_method(
                    st_df=st_df,
                    method_name=method_name,
                    pred_cols=pred_cols,
                    precip_quantiles=precip_quantiles,
                    topk_values=topk_values,
                    coverage_tau=tau,
                )
                quantile_rows.extend(q_rows)
                topk_rows.extend(t_rows)
                exceed_rows.extend(e_rows)
                if discard_row is not None:
                    coverage_rows.append(discard_row)

            if "M3_cafe" in methods_requested:
                valid_sum = (
                    np.isfinite(st_df["precip_sum_h_ref"].to_numpy(dtype=np.float64))
                    & np.isfinite(st_df["cafe_precip_sum_p10"].to_numpy(dtype=np.float64))
                    & np.isfinite(st_df["cafe_precip_sum_p90"].to_numpy(dtype=np.float64))
                )
                if valid_sum.any():
                    lo = st_df.loc[valid_sum, "cafe_precip_sum_p10"].to_numpy(dtype=np.float64)
                    hi = st_df.loc[valid_sum, "cafe_precip_sum_p90"].to_numpy(dtype=np.float64)
                    refv = st_df.loc[valid_sum, "precip_sum_h_ref"].to_numpy(dtype=np.float64)
                    interval_rows.append(
                        {
                            "method": "M3_cafe",
                            "target": "precip_sum_h",
                            "st": st,
                            "delta_min": delta_min,
                            "phase_min": phase_min,
                            "jitter_mode": jitter_mode,
                            "n_hours": int(valid_sum.sum()),
                            "interval_coverage_rate": float(np.mean((refv >= lo) & (refv <= hi))),
                            "median_interval_width": float(np.median(hi - lo)),
                        }
                    )

                valid_max = (
                    np.isfinite(st_df["precip_max_h_ref"].to_numpy(dtype=np.float64))
                    & np.isfinite(st_df["cafe_precip_max_p10"].to_numpy(dtype=np.float64))
                    & np.isfinite(st_df["cafe_precip_max_p90"].to_numpy(dtype=np.float64))
                )
                if valid_max.any():
                    lo = st_df.loc[valid_max, "cafe_precip_max_p10"].to_numpy(dtype=np.float64)
                    hi = st_df.loc[valid_max, "cafe_precip_max_p90"].to_numpy(dtype=np.float64)
                    refv = st_df.loc[valid_max, "precip_max_h_ref"].to_numpy(dtype=np.float64)
                    interval_rows.append(
                        {
                            "method": "M3_cafe",
                            "target": "precip_max_h",
                            "st": st,
                            "delta_min": delta_min,
                            "phase_min": phase_min,
                            "jitter_mode": jitter_mode,
                            "n_hours": int(valid_max.sum()),
                            "interval_coverage_rate": float(np.mean((refv >= lo) & (refv <= hi))),
                            "median_interval_width": float(np.median(hi - lo)),
                        }
                    )

    quantiles_df = pd.DataFrame(quantile_rows)
    topk_df = pd.DataFrame(topk_rows)
    exceed_df = pd.DataFrame(exceed_rows)
    coverage_df = pd.DataFrame(coverage_rows)
    interval_df = pd.DataFrame(interval_rows)
    scenario_diag_df = pd.DataFrame(scenario_diag_rows)

    quantiles_summary = summarize_quantiles(quantiles_df)
    topk_summary = summarize_topk(topk_df)
    exceed_summary = summarize_exceedance(exceed_df)
    phase_q_df, phase_t_df = summarize_phase_sensitivity(quantiles_df, topk_df)

    if not phase_q_df.empty:
        phase_q_summary = (
            phase_q_df.groupby(
                ["method", "season", "variable", "domain", "wet_threshold_mm", "quantile", "delta_min", "jitter_mode"],
                dropna=False,
            )
            .agg(
                median_phase_median=("phase_median", "median"),
                p10_phase_median=("phase_median", lambda s: pd.Series(s).quantile(0.10)),
                p90_phase_median=("phase_median", lambda s: pd.Series(s).quantile(0.90)),
                median_phase_range=("phase_range", "median"),
            )
            .reset_index()
        )
    else:
        phase_q_summary = pd.DataFrame()

    if not phase_t_df.empty:
        phase_t_summary = (
            phase_t_df.groupby(
                ["method", "season", "variable", "domain", "wet_threshold_mm", "k", "delta_min", "jitter_mode"],
                dropna=False,
            )
            .agg(
                median_phase_median=("phase_median", "median"),
                p10_phase_median=("phase_median", lambda s: pd.Series(s).quantile(0.10)),
                p90_phase_median=("phase_median", lambda s: pd.Series(s).quantile(0.90)),
                median_phase_range=("phase_range", "median"),
            )
            .reset_index()
        )
    else:
        phase_t_summary = pd.DataFrame()

    q_path = args.output_dir / "protocol_frozen_quantiles_station_phase.csv"
    t_path = args.output_dir / "protocol_frozen_topk_station_phase.csv"
    e_path = args.output_dir / "protocol_frozen_exceedance_station_phase.csv"
    c_path = args.output_dir / "protocol_frozen_m2_coverage_filter_stats.csv"
    i_path = args.output_dir / "protocol_frozen_cafe_interval_station_phase.csv"
    sdiag_path = args.output_dir / "protocol_frozen_scenario_diagnostics.csv"
    station_meta_path = args.output_dir / "protocol_frozen_station_period_coverage.csv"
    qsum_path = args.output_dir / "protocol_frozen_quantiles_summary.csv"
    tsum_path = args.output_dir / "protocol_frozen_topk_summary.csv"
    esum_path = args.output_dir / "protocol_frozen_exceedance_summary.csv"
    qphase_path = args.output_dir / "protocol_frozen_phase_sensitivity_quantiles.csv"
    tphase_path = args.output_dir / "protocol_frozen_phase_sensitivity_topk.csv"
    d_path = args.output_dir / "protocol_frozen_diagnostics.json"

    quantiles_df.to_csv(q_path, index=False)
    topk_df.to_csv(t_path, index=False)
    exceed_df.to_csv(e_path, index=False)
    coverage_df.to_csv(c_path, index=False)
    interval_df.to_csv(i_path, index=False)
    scenario_diag_df.to_csv(sdiag_path, index=False)
    station_meta_df.to_csv(station_meta_path, index=False)
    quantiles_summary.to_csv(qsum_path, index=False)
    topk_summary.to_csv(tsum_path, index=False)
    exceed_summary.to_csv(esum_path, index=False)
    phase_q_summary.to_csv(qphase_path, index=False)
    phase_t_summary.to_csv(tphase_path, index=False)

    warnings: list[dict[str, object]] = []
    if not quantiles_df.empty:
        low = quantiles_df[quantiles_df["n_hours"] < 100]
        if not low.empty:
            w = (
                low.groupby(
                    ["method", "season", "variable", "domain", "quantile", "delta_min", "jitter_mode"], dropna=False
                )
                .size()
                .reset_index(name="n_groups_lt100")
            )
            warnings.append({"type": "low_sample_quantile_groups", "details": w.to_dict(orient="records")})

    if not coverage_df.empty:
        cov_s = (
            coverage_df.groupby(["method", "tau", "delta_min", "jitter_mode"], dropna=False)
            .agg(
                median_pct_discarded=("pct_hours_discarded", "median"),
                mean_pct_discarded=("pct_hours_discarded", "mean"),
            )
            .reset_index()
        )
    else:
        cov_s = pd.DataFrame()

    diagnostics = {
        "clean_obs_input": str(args.clean_obs),
        "ref_hourly_input": str(args.ref_hourly),
        "time_base": "UTC_fixed",
        "period_start_utc": str(period_start_utc),
        "period_end_utc": str(period_end_utc),
        "period_total_hours": period_total_hours,
        "period_total_days": period_total_days,
        "stations_requested": len(stations),
        "stations_used": len(stations_used),
        "methods": methods_requested,
        "deltas_min": deltas,
        "precip_quantiles": precip_quantiles,
        "wind_quantiles": [0.95, 0.99],
        "topk": topk_values,
        "include_jitter": bool(args.include_jitter),
        "jitter_abs_min": args.jitter_abs_min,
        "seed": args.seed,
        "n_scenarios_defined": len(scenario_defs),
        "n_scenarios_built": int(len(scenario_diag_df)),
        "n_quantile_rows": int(len(quantiles_df)),
        "n_topk_rows": int(len(topk_df)),
        "n_exceed_rows": int(len(exceed_df)),
        "n_coverage_rows": int(len(coverage_df)),
        "n_interval_rows": int(len(interval_df)),
        "n_station_meta_rows": int(len(station_meta_df)),
        "n_failures": int(len(failures)),
        "failures": failures[:300],
        "coverage_filter_summary": cov_s.to_dict(orient="records"),
        "effective_hour_ratio_summary": (
            station_meta_df["effective_hour_ratio"].describe().to_dict()
            if "effective_hour_ratio" in station_meta_df.columns
            else {}
        ),
        "warnings": warnings,
    }
    d_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    print(f"Saved: {q_path}")
    print(f"Saved: {t_path}")
    print(f"Saved: {e_path}")
    print(f"Saved: {c_path}")
    print(f"Saved: {i_path}")
    print(f"Saved: {sdiag_path}")
    print(f"Saved: {station_meta_path}")
    print(f"Saved: {qsum_path}")
    print(f"Saved: {tsum_path}")
    print(f"Saved: {esum_path}")
    print(f"Saved: {qphase_path}")
    print(f"Saved: {tphase_path}")
    print(f"Saved: {d_path}")
    print(f"Stations used: {len(stations_used)}")
    print(f"Scenarios built: {len(scenario_diag_df)}/{len(scenario_defs)}")
    print(f"Failures logged: {len(failures)}")


if __name__ == "__main__":
    main()
