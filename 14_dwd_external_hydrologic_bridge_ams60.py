from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "DWD external hydrologic bridge: pooled annual maxima (AMS60) and "
            "empirical short return levels (2-5 years) under cadence degradation."
        )
    )
    parser.add_argument(
        "--protocol-script",
        type=Path,
        default=Path("paper 1/src/07_protocol_frozen_experiment.py"),
        help="Path to protocol script (source of helper functions).",
    )
    parser.add_argument(
        "--normalized-dir",
        type=Path,
        default=Path("paper 1/data/dwd_rr_1min/normalized"),
        help="Directory with per-station normalized interval parquet files from DWD replication.",
    )
    parser.add_argument(
        "--selected-stations-csv",
        type=Path,
        default=Path("paper 1/results/dwd_external_selected_stations.csv"),
        help="Selected DWD external stations CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper 1/results"),
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("paper 1/figures"),
    )
    parser.add_argument(
        "--deltas-min",
        type=str,
        default="15,30,60",
        help="Comma-separated target cadences.",
    )
    parser.add_argument(
        "--step-min",
        type=int,
        default=5,
        help="Step (minutes) used for 60-min moving-window accumulation.",
    )
    parser.add_argument(
        "--window-min",
        type=int,
        default=60,
        help="Accumulation duration (minutes).",
    )
    parser.add_argument(
        "--return-periods",
        type=str,
        default="2,5",
        help="Comma-separated return periods (years) for empirical RLs.",
    )
    parser.add_argument(
        "--period-start-utc",
        type=str,
        default="2023-01-01 00:00:00",
    )
    parser.add_argument(
        "--period-end-exclusive-utc",
        type=str,
        default="2025-01-01 00:00:00",
        help="Exclusive period end (UTC). Default corresponds to full 2023-2024 window.",
    )
    return parser


def parse_int_list(raw: str) -> list[int]:
    values: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            values.append(int(token))
    return values


def load_protocol_module(path: Path):
    spec = importlib.util.spec_from_file_location("protocol_frozen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sanitize_increments(inc: np.ndarray) -> np.ndarray:
    out = inc.astype(np.float64, copy=True)
    small_neg = (out < 0) & (out >= -1e-8)
    large_neg = out < -1e-8
    if np.any(small_neg):
        out[small_neg] = 0.0
    if np.any(large_neg):
        out[large_neg] = np.nan
    return out


def annual_maxima_from_series(ts: pd.Series, values: np.ndarray) -> pd.DataFrame:
    vals = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(vals)
    if not np.any(mask):
        return pd.DataFrame(columns=["year", "ams_mm"])
    d = pd.DataFrame({"ts": pd.to_datetime(ts[mask]), "v": vals[mask]})
    d["year"] = d["ts"].dt.year.astype(int)
    return d.groupby("year", as_index=False)["v"].max().rename(columns={"v": "ams_mm"})


def build_ams_products_from_cumulative_model(
    pf,
    model: dict[str, object],
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    step_min: int,
    window_min: int,
) -> dict[str, pd.DataFrame]:
    step_sec = int(step_min * 60)
    window_bins = int(window_min // step_min)
    if step_sec <= 0 or window_bins <= 0:
        return {
            "fixed_hour_60min": pd.DataFrame(columns=["year", "ams_mm"]),
            "moving_window_60min": pd.DataFrame(columns=["year", "ams_mm"]),
        }

    period_start_sec = int(period_start.timestamp())
    period_end_sec = int(period_end.timestamp())
    start_sec = max(int(model["starts"][0]), period_start_sec)
    end_sec = min(int(model["ends"][-1]), period_end_sec)
    first_anchor = ((start_sec + step_sec - 1) // step_sec) * step_sec
    last_anchor = (end_sec // step_sec) * step_sec
    if last_anchor - first_anchor < window_bins * step_sec:
        return {
            "fixed_hour_60min": pd.DataFrame(columns=["year", "ams_mm"]),
            "moving_window_60min": pd.DataFrame(columns=["year", "ams_mm"]),
        }

    t = np.arange(first_anchor, last_anchor + step_sec, step_sec, dtype=np.int64)
    cum = pf.eval_cumulative_piecewise(
        query_sec=t,
        starts=model["starts"],
        ends=model["ends"],
        dt=model["dt"],
        value=model["mass"],
        cum_before=model["cum_mass_before"],
        total_value=float(model["total_mass"]),
    )
    inc = sanitize_increments(np.diff(cum))
    ts_end = pd.to_datetime(t[1:], unit="s")
    valid_period = ts_end < period_end
    if not np.any(valid_period):
        return {
            "fixed_hour_60min": pd.DataFrame(columns=["year", "ams_mm"]),
            "moving_window_60min": pd.DataFrame(columns=["year", "ams_mm"]),
        }
    inc = inc[valid_period]
    ts_end = ts_end[valid_period]

    # Fixed UTC hour accumulation.
    fixed = (
        pd.DataFrame(
            {
                "hour": pd.to_datetime((t[1:][valid_period] // 3600) * 3600, unit="s"),
                "inc": inc,
            }
        )
        .groupby("hour", as_index=False)["inc"]
        .sum()
        .rename(columns={"inc": "acc60_mm"})
    )
    fixed_ams = annual_maxima_from_series(ts=fixed["hour"], values=fixed["acc60_mm"].to_numpy(dtype=np.float64))

    # Moving-window (rolling) 60-min accumulation at step_min resolution.
    moving_vals = pd.Series(inc).rolling(window=window_bins, min_periods=window_bins).sum().to_numpy(dtype=np.float64)
    moving_ams = annual_maxima_from_series(ts=ts_end, values=moving_vals)

    return {
        "fixed_hour_60min": fixed_ams,
        "moving_window_60min": moving_ams,
    }


def build_degraded_cumulative_model(pf, station_model: dict[str, object], delta_min: int, phase_min: int) -> dict[str, object]:
    bounds = pf.make_schedule_bounds(
        min_sec=int(station_model["min_sec"]),
        max_sec=int(station_model["max_sec"]),
        delta_min=delta_min,
        phase_min=phase_min,
    )
    cum_mass_at_bounds = pf.eval_cumulative_piecewise(
        query_sec=bounds,
        starts=station_model["starts"],
        ends=station_model["ends"],
        dt=station_model["dt"],
        value=station_model["mass"],
        cum_before=station_model["cum_mass_before"],
        total_value=float(station_model["total_mass"]),
    )
    interval_mass = sanitize_increments(np.diff(cum_mass_at_bounds))
    precip_inc = np.full(bounds.size, np.nan, dtype=np.float64)
    precip_inc[1:] = interval_mass
    return pf.build_cumulative_model(ts_sec=bounds, precip_obs=precip_inc)


def build_reference_station_model_from_intervals(
    pf,
    intervals: pd.DataFrame,
    t0_sec: int,
    t1_sec_excl: int,
) -> dict[str, object] | None:
    if t1_sec_excl <= t0_sec:
        return None
    n_min = int((t1_sec_excl - t0_sec) // 60)
    if n_min <= 0:
        return None

    mass_min = np.zeros(n_min, dtype=np.float64)
    if not intervals.empty:
        s = intervals["start_sec"].to_numpy(dtype=np.int64)
        e = intervals["end_sec"].to_numpy(dtype=np.int64)
        p = intervals["precip_mm"].to_numpy(dtype=np.float64)
        valid = np.isfinite(p) & (e > s)
        if np.any(valid):
            s = np.clip(s[valid], t0_sec, t1_sec_excl)
            e = np.clip(e[valid], t0_sec, t1_sec_excl)
            p = p[valid]
            valid2 = e > s
            s = s[valid2]
            e = e[valid2]
            p = p[valid2]
            i0 = ((s - t0_sec) // 60).astype(np.int64)
            i1 = ((e - t0_sec) // 60).astype(np.int64)
            for a, b, mm in zip(i0, i1, p):
                aa = int(a)
                bb = int(b)
                if bb <= aa:
                    continue
                dur = bb - aa
                mass_min[aa:bb] += float(mm) / dur

    ts_sec = np.arange(t0_sec, t1_sec_excl + 60, 60, dtype=np.int64)
    if ts_sec.size < 2:
        return None
    precip_obs = np.full(ts_sec.size, np.nan, dtype=np.float64)
    precip_obs[1:] = mass_min
    model = pf.build_cumulative_model(ts_sec=ts_sec, precip_obs=precip_obs)
    if len(model["starts"]) == 0:
        return None
    return {
        "ts_sec": ts_sec,
        "precip_obs": precip_obs,
        "min_sec": int(ts_sec[0]),
        "max_sec": int(ts_sec[-1]),
        **model,
    }


def empirical_return_level(values: np.ndarray, return_period_years: int) -> float:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    x = np.sort(x)
    n = x.size
    p = np.arange(1, n + 1, dtype=np.float64) / (n + 1.0)  # Weibull plotting position
    target_p = 1.0 - 1.0 / float(return_period_years)
    target_p = float(np.clip(target_p, p.min(), p.max()))
    return float(np.interp(target_p, p, x))


def summarize_pooled_ams(pooled_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window_type in sorted(pooled_df["window_type"].dropna().unique().tolist()):
        w = pooled_df[pooled_df["window_type"] == window_type].copy()
        ref_unique = w[["st", "year", "ams_ref_mm"]].drop_duplicates()
        ref_vals = ref_unique["ams_ref_mm"].to_numpy(dtype=np.float64)

        # Reference row.
        rows.append(
            {
                "window_type": window_type,
                "product": "REF",
                "delta_min": np.nan,
                "n_station_year": int(np.isfinite(ref_vals).sum()),
                "median_ams_mm": float(np.nanmedian(ref_vals)),
                "p90_ams_mm": float(np.nanquantile(ref_vals, 0.90)),
                "p95_ams_mm": float(np.nanquantile(ref_vals, 0.95)),
                "bias_median_pct": 0.0,
                "bias_p90_pct": 0.0,
                "bias_p95_pct": 0.0,
            }
        )

        for delta in sorted(w["delta_min"].dropna().unique().tolist()):
            wd = w[w["delta_min"] == delta].copy()
            pred_vals = wd["ams_deg_mm"].to_numpy(dtype=np.float64)
            med_ref = float(np.nanmedian(wd["ams_ref_mm"].to_numpy(dtype=np.float64)))
            p90_ref = float(np.nanquantile(wd["ams_ref_mm"].to_numpy(dtype=np.float64), 0.90))
            p95_ref = float(np.nanquantile(wd["ams_ref_mm"].to_numpy(dtype=np.float64), 0.95))
            med_deg = float(np.nanmedian(pred_vals))
            p90_deg = float(np.nanquantile(pred_vals, 0.90))
            p95_deg = float(np.nanquantile(pred_vals, 0.95))

            rows.append(
                {
                    "window_type": window_type,
                    "product": f"DELTA_{int(delta)}",
                    "delta_min": int(delta),
                    "n_station_year": int(np.isfinite(pred_vals).sum()),
                    "median_ams_mm": med_deg,
                    "p90_ams_mm": p90_deg,
                    "p95_ams_mm": p95_deg,
                    "bias_median_pct": np.nan if med_ref == 0 else (med_deg / med_ref - 1.0) * 100.0,
                    "bias_p90_pct": np.nan if p90_ref == 0 else (p90_deg / p90_ref - 1.0) * 100.0,
                    "bias_p95_pct": np.nan if p95_ref == 0 else (p95_deg / p95_ref - 1.0) * 100.0,
                }
            )

    return pd.DataFrame(rows).sort_values(["window_type", "delta_min"], na_position="first").reset_index(drop=True)


def summarize_return_levels(pooled_df: pd.DataFrame, return_periods: list[int]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window_type in sorted(pooled_df["window_type"].dropna().unique().tolist()):
        w = pooled_df[pooled_df["window_type"] == window_type].copy()
        ref_unique = w[["st", "year", "ams_ref_mm"]].drop_duplicates()
        ref_vals = ref_unique["ams_ref_mm"].to_numpy(dtype=np.float64)
        ref_rl = {T: empirical_return_level(ref_vals, T) for T in return_periods}

        base_row = {
            "window_type": window_type,
            "product": "REF",
            "delta_min": np.nan,
            "n_station_year": int(np.isfinite(ref_vals).sum()),
        }
        for T in return_periods:
            base_row[f"rl{T}_mm"] = ref_rl[T]
            base_row[f"bias_rl{T}_pct"] = 0.0
        rows.append(base_row)

        for delta in sorted(w["delta_min"].dropna().unique().tolist()):
            wd = w[w["delta_min"] == delta].copy()
            pred_vals = wd["ams_deg_mm"].to_numpy(dtype=np.float64)
            row = {
                "window_type": window_type,
                "product": f"DELTA_{int(delta)}",
                "delta_min": int(delta),
                "n_station_year": int(np.isfinite(pred_vals).sum()),
            }
            for T in return_periods:
                rl = empirical_return_level(pred_vals, T)
                row[f"rl{T}_mm"] = rl
                ref_t = ref_rl[T]
                row[f"bias_rl{T}_pct"] = np.nan if ref_t == 0 else (rl / ref_t - 1.0) * 100.0
            rows.append(row)

    return pd.DataFrame(rows).sort_values(["window_type", "delta_min"], na_position="first").reset_index(drop=True)


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    x = np.sort(x)
    y = np.arange(1, x.size + 1, dtype=np.float64) / (x.size + 1.0)
    return x, y


def make_figure(
    pooled_df: pd.DataFrame,
    rl_df: pd.DataFrame,
    output_base: Path,
    return_periods: list[int],
) -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "lines.linewidth": 2.2,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 10.5))

    # Panel A: ECDF of pooled AMS for moving-window definition.
    ax = axes[0]
    panel_a_title = "Pooled station-year AMS (moving-window 60-min)"
    moving = pooled_df[pooled_df["window_type"] == "moving_window_60min"].copy()
    rl_ref_moving = rl_df[(rl_df["window_type"] == "moving_window_60min") & (rl_df["product"] == "REF")]
    if not moving.empty:
        ref_vals = (
            moving[["st", "year", "ams_ref_mm"]]
            .drop_duplicates()["ams_ref_mm"]
            .to_numpy(dtype=np.float64)
        )
        series: list[tuple[str, np.ndarray, str, float]] = [("REF", ref_vals, "black", 2.2)]
        colors = {15: "#1f77b4", 30: "#ff7f0e", 60: "#d62728"}
        for delta in [15, 30, 60]:
            s = moving[moving["delta_min"] == delta]["ams_deg_mm"].to_numpy(dtype=np.float64)
            series.append((f"Delta {delta}", s, colors[delta], 1.9))

        for label, vals, c, lw in series:
            x, y = ecdf(vals)
            if x.size == 0:
                continue
            ax.plot(x, y, color=c, linewidth=lw, label=label)

        # Visual bridge to Panel B: empirical reference RL markers.
        if not rl_ref_moving.empty:
            rl2 = float(rl_ref_moving[f"rl{return_periods[0]}_mm"].iloc[0])
            rl5 = float(rl_ref_moving[f"rl{return_periods[1]}_mm"].iloc[0])
            ax.axvline(rl2, color="#2ca02c", linestyle=":", linewidth=1.1)
            ax.axvline(rl5, color="#9467bd", linestyle=":", linewidth=1.1)

        # Zoom inset to avoid compression by very large rare values.
        inset = ax.inset_axes([0.48, 0.05, 0.50, 0.50])
        for label, vals, c, lw in series:
            x, y = ecdf(vals)
            if x.size == 0:
                continue
            inset.plot(x, y, color=c, linewidth=lw)
        inset.set_xlim(0, 200)
        inset.set_ylim(0, 1.0)
        inset.set_xticks([0, 50, 100, 150, 200])
        inset.set_yticks([0.0, 0.5, 1.0])
        inset.tick_params(labelsize=9)
        inset.grid(alpha=0.25)
        inset.set_title("Zoom 0-200 mm", fontsize=10)

        if not rl_ref_moving.empty:
            rl2 = float(rl_ref_moving[f"rl{return_periods[0]}_mm"].iloc[0])
            rl5 = float(rl_ref_moving[f"rl{return_periods[1]}_mm"].iloc[0])
            if 0 <= rl2 <= 200:
                inset.axvline(rl2, color="#2ca02c", linestyle=":", linewidth=1.0)
            if 0 <= rl5 <= 200:
                inset.axvline(rl5, color="#9467bd", linestyle=":", linewidth=1.0)

        n_station_year = int(np.isfinite(ref_vals).sum())
        panel_a_title = (
            "Pooled station-year AMS (moving-window 60-min)\n"
            f"n={n_station_year} station-year values"
        )

    ax.set_xlabel("AMS 60-min accumulation (mm)")
    ax.set_ylabel("ECDF")
    ax.set_title(panel_a_title)
    ax.grid(alpha=0.25)
    ax.legend(
        frameon=False,
        fontsize=10,
        loc="lower right",
        borderaxespad=0.0,
        ncol=2,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    # Panel B: RL bias by Delta, comparing fixed vs moving windows.
    ax = axes[1]
    color_by_t = {return_periods[0]: "#2ca02c", return_periods[1]: "#9467bd"}
    linestyle_by_window = {"moving_window_60min": "-", "fixed_hour_60min": "--"}
    marker_by_window = {"moving_window_60min": "o", "fixed_hour_60min": "^"}
    window_label = {"moving_window_60min": "moving", "fixed_hour_60min": "fixed"}

    legend_handles = []
    legend_labels = []
    # Legend order requested: RL2 moving/fixed, then RL5 moving/fixed.
    for T in return_periods:
        for window_type in ["moving_window_60min", "fixed_hour_60min"]:
            s = rl_df[
                (rl_df["window_type"] == window_type)
                & (rl_df["product"] != "REF")
            ].sort_values("delta_min")
            if s.empty:
                continue
            (line,) = ax.plot(
                s["delta_min"].to_numpy(dtype=float),
                s[f"bias_rl{T}_pct"].to_numpy(dtype=float),
                marker=marker_by_window[window_type],
                linewidth=2.0,
                color=color_by_t[T],
                linestyle=linestyle_by_window[window_type],
                label=f"RL{T} {window_label[window_type]}",
            )
            legend_handles.append(line)
            legend_labels.append(f"RL{T} {window_label[window_type]}")

            # Delta=60 callouts (main argument values).
            s60 = s[s["delta_min"] == 60]
            if not s60.empty:
                y60 = float(s60[f"bias_rl{T}_pct"].iloc[0])
                xoff, yoff = {
                    (return_periods[0], "moving_window_60min"): (8, 10),
                    (return_periods[0], "fixed_hour_60min"): (-62, 10),
                    (return_periods[1], "moving_window_60min"): (8, -8),
                    (return_periods[1], "fixed_hour_60min"): (-62, -8),
                }[(T, window_type)]
                ax.annotate(
                    f"{y60:.1f}%",
                    xy=(60, y60),
                    xytext=(xoff, yoff),
                    textcoords="offset points",
                    fontsize=10,
                    color=color_by_t[T],
                    arrowprops={
                        "arrowstyle": "-",
                        "color": color_by_t[T],
                        "lw": 0.7,
                    },
                    bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none"},
                )

    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
    ax.set_xticks([15, 30, 60])
    ax.set_xlim(14, 62.5)
    ax.set_ylim(-25, 2)
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("RL relative difference vs REF (%)")
    ax.set_title("Empirical short return levels (pooled AMS)")
    ax.grid(alpha=0.25)
    ax.legend(
        legend_handles,
        legend_labels,
        frameon=False,
        fontsize=10,
        ncol=2,
        loc="lower left",
        borderaxespad=0.0,
    )

    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    pf = load_protocol_module(args.protocol_script)
    deltas = parse_int_list(args.deltas_min)
    return_periods = parse_int_list(args.return_periods)
    if len(return_periods) != 2:
        raise ValueError("For the current figure design, provide exactly two return periods (default: 2,5).")
    if any(d <= 0 for d in deltas):
        raise ValueError("All deltas must be positive.")
    if args.step_min <= 0 or args.window_min <= 0:
        raise ValueError("step_min and window_min must be positive.")
    if (args.window_min % args.step_min) != 0:
        raise ValueError("window_min must be a multiple of step_min.")

    period_start_utc = pf.parse_utc_timestamp(args.period_start_utc)
    period_end_excl_utc = pf.parse_utc_timestamp(args.period_end_exclusive_utc)
    if period_end_excl_utc <= period_start_utc:
        raise ValueError("period_end_exclusive_utc must be > period_start_utc.")
    period_start = period_start_utc.tz_convert("UTC").tz_localize(None)
    period_end_excl = period_end_excl_utc.tz_convert("UTC").tz_localize(None)
    t0_sec = int(period_start.timestamp())
    t1_sec_excl = int(period_end_excl.timestamp())

    stations_df = pd.read_csv(args.selected_stations_csv, dtype={"st": str})
    if "st" not in stations_df.columns:
        raise RuntimeError(f"Column 'st' not found in {args.selected_stations_csv}.")
    stations = stations_df["st"].dropna().astype(str).str.zfill(5).unique().tolist()
    if not stations:
        raise RuntimeError("No stations found in selected stations CSV.")

    models: dict[str, dict[str, object]] = {}
    missing_files: list[str] = []
    empty_models: list[str] = []
    for st in stations:
        p = args.normalized_dir / f"{st}.parquet"
        if not p.exists():
            missing_files.append(st)
            continue
        intervals = pd.read_parquet(p)
        model = build_reference_station_model_from_intervals(
            pf=pf,
            intervals=intervals,
            t0_sec=t0_sec,
            t1_sec_excl=t1_sec_excl,
        )
        if model is None:
            empty_models.append(st)
            continue
        models[st] = model

    if not models:
        raise RuntimeError("No station models were built from normalized external DWD files.")
    stations_used = sorted(models.keys())

    # Reference AMS (no phase, no delta) for each station-year and window type.
    ref_rows: list[dict[str, object]] = []
    for st in stations_used:
        sm = models.get(st)
        if sm is None:
            continue
        products = build_ams_products_from_cumulative_model(
            pf=pf,
            model=sm,
            period_start=period_start,
            period_end=period_end_excl,
            step_min=args.step_min,
            window_min=args.window_min,
        )
        for window_type, adf in products.items():
            if adf.empty:
                continue
            for _, r in adf.iterrows():
                ref_rows.append(
                    {
                        "st": st,
                        "year": int(r["year"]),
                        "window_type": window_type,
                        "ams_ref_mm": float(r["ams_mm"]),
                    }
                )
    ref_station_year = pd.DataFrame(ref_rows)
    if ref_station_year.empty:
        raise RuntimeError("No reference AMS rows produced.")

    # Degraded AMS for each station-year-phase.
    deg_rows: list[dict[str, object]] = []
    for st in stations_used:
        sm = models.get(st)
        if sm is None:
            continue
        for delta in deltas:
            for phase in range(0, delta, args.step_min):
                dm = build_degraded_cumulative_model(
                    pf=pf,
                    station_model=sm,
                    delta_min=delta,
                    phase_min=phase,
                )
                products = build_ams_products_from_cumulative_model(
                    pf=pf,
                    model=dm,
                    period_start=period_start,
                    period_end=period_end_excl,
                    step_min=args.step_min,
                    window_min=args.window_min,
                )
                for window_type, adf in products.items():
                    if adf.empty:
                        continue
                    for _, r in adf.iterrows():
                        deg_rows.append(
                            {
                                "st": st,
                                "year": int(r["year"]),
                                "delta_min": int(delta),
                                "phase_min": int(phase),
                                "window_type": window_type,
                                "ams_deg_mm": float(r["ams_mm"]),
                            }
                        )
    deg_station_year_phase = pd.DataFrame(deg_rows)
    if deg_station_year_phase.empty:
        raise RuntimeError("No degraded AMS rows produced.")

    deg_station_year_phase_median = (
        deg_station_year_phase.groupby(["st", "year", "delta_min", "window_type"], as_index=False)
        .agg(
            ams_deg_mm=("ams_deg_mm", "median"),
            n_phases=("phase_min", "count"),
        )
        .sort_values(["st", "year", "delta_min", "window_type"])
        .reset_index(drop=True)
    )

    pooled = (
        deg_station_year_phase_median.merge(
            ref_station_year,
            on=["st", "year", "window_type"],
            how="inner",
            validate="many_to_one",
        )
        .sort_values(["window_type", "delta_min", "st", "year"])
        .reset_index(drop=True)
    )
    if pooled.empty:
        raise RuntimeError("Pooled AMS table is empty after merging degraded and reference station-years.")

    pooled_summary = summarize_pooled_ams(pooled)
    rl_summary = summarize_return_levels(pooled, return_periods=return_periods)

    ref_path = args.output_dir / "dwd_external_hydro_bridge_ams60_ref_station_year.csv"
    deg_phase_path = args.output_dir / "dwd_external_hydro_bridge_ams60_deg_station_year_phase.csv"
    deg_med_path = args.output_dir / "dwd_external_hydro_bridge_ams60_deg_station_year_phase_median.csv"
    pooled_path = args.output_dir / "dwd_external_hydro_bridge_ams60_pooled.csv"
    pooled_sum_path = args.output_dir / "dwd_external_hydro_bridge_ams60_pooled_summary.csv"
    rl_path = args.output_dir / "dwd_external_hydro_bridge_ams60_return_levels_empirical.csv"
    diag_path = args.output_dir / "dwd_external_hydro_bridge_ams60_diagnostics.json"
    fig_base = args.figure_dir / "figure_dwd_external_hydrologic_bridge_ams60"

    ref_station_year.to_csv(ref_path, index=False)
    deg_station_year_phase.to_csv(deg_phase_path, index=False)
    deg_station_year_phase_median.to_csv(deg_med_path, index=False)
    pooled.to_csv(pooled_path, index=False)
    pooled_summary.to_csv(pooled_sum_path, index=False)
    rl_summary.to_csv(rl_path, index=False)
    make_figure(pooled_df=pooled, rl_df=rl_summary, output_base=fig_base, return_periods=return_periods)

    diagnostics = {
        "period_start_utc": str(period_start_utc),
        "period_end_exclusive_utc": str(period_end_excl_utc),
        "n_stations_requested": int(len(stations)),
        "n_stations_used": int(len(stations_used)),
        "stations_missing_normalized_file": missing_files,
        "stations_empty_after_model_build": empty_models,
        "n_ref_rows": int(len(ref_station_year)),
        "n_deg_station_year_phase_rows": int(len(deg_station_year_phase)),
        "n_pooled_rows": int(len(pooled)),
        "n_ref_station_year_unique": int(
            ref_station_year[["st", "year"]].drop_duplicates().shape[0]
        ),
    }
    diag_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    print(f"Saved: {ref_path}")
    print(f"Saved: {deg_phase_path}")
    print(f"Saved: {deg_med_path}")
    print(f"Saved: {pooled_path}")
    print(f"Saved: {pooled_sum_path}")
    print(f"Saved: {rl_path}")
    print(f"Saved: {diag_path}")
    print(f"Saved: {fig_base.with_suffix('.png')}")
    print(f"Saved: {fig_base.with_suffix('.svg')}")

    for window_type in ["moving_window_60min", "fixed_hour_60min"]:
        s = rl_summary[(rl_summary["window_type"] == window_type) & (rl_summary["product"] != "REF")].sort_values("delta_min")
        if s.empty:
            continue
        for _, r in s.iterrows():
            delta = int(r["delta_min"])
            print(
                f"{window_type} Delta {delta}: "
                f"bias RL{return_periods[0]}={r[f'bias_rl{return_periods[0]}_pct']:.2f}% ; "
                f"bias RL{return_periods[1]}={r[f'bias_rl{return_periods[1]}_pct']:.2f}%"
            )


if __name__ == "__main__":
    main()
