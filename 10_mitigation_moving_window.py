from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate mitigation by comparing fixed-hour 60-min windows vs moving-window "
            "60-min windows derived from 5-min reconstruction."
        )
    )
    parser.add_argument(
        "--protocol-script",
        type=Path,
        default=Path("paper 1/src/07_protocol_frozen_experiment.py"),
        help="Path to protocol script used as source of core helper functions.",
    )
    parser.add_argument(
        "--clean-obs",
        type=Path,
        default=Path("paper 1/results/truth_clean_observations.parquet"),
    )
    parser.add_argument(
        "--ref-hourly",
        type=Path,
        default=Path("paper 1/results/truth_reference_hourly_overlap.parquet"),
    )
    parser.add_argument(
        "--stations-csv",
        type=Path,
        default=Path("paper 1/results/truth_subset_stations.csv"),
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
        "--quantile",
        type=float,
        default=0.99,
        help="Quantile to evaluate for attenuation (default: 0.99).",
    )
    parser.add_argument(
        "--wet-threshold-mm",
        type=float,
        default=1.0,
        help="Wet threshold on 60-min accumulation in mm (reference side).",
    )
    parser.add_argument(
        "--step-min",
        type=int,
        default=5,
        help="Base reconstruction step in minutes for moving windows.",
    )
    parser.add_argument(
        "--window-min",
        type=int,
        default=60,
        help="Moving window size in minutes.",
    )
    parser.add_argument(
        "--period-start-utc",
        type=str,
        default="2023-01-01 00:00:00",
    )
    parser.add_argument(
        "--period-end-utc",
        type=str,
        default="2025-12-31 23:59:59",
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
    interval_mass = np.diff(cum_mass_at_bounds).astype(np.float64)
    small_neg = (interval_mass < 0) & (interval_mass >= -1e-8)
    large_neg = interval_mass < -1e-8
    if np.any(small_neg):
        interval_mass[small_neg] = 0.0
    if np.any(large_neg):
        interval_mass[large_neg] = np.nan

    precip_inc = np.full(bounds.size, np.nan, dtype=np.float64)
    precip_inc[1:] = interval_mass
    return pf.build_cumulative_model(ts_sec=bounds, precip_obs=precip_inc)


def compute_bias_metrics_for_station_phase(
    pf,
    ref_model: dict[str, object],
    deg_model: dict[str, object],
    quantile: float,
    wet_threshold_mm: float,
    step_min: int,
    window_min: int,
) -> list[dict[str, float | int | str]]:
    step_sec = int(step_min * 60)
    if step_sec <= 0:
        return []
    if window_min <= 0 or (window_min % step_min) != 0:
        return []
    window_bins = int(window_min // step_min)

    start_sec = max(int(ref_model["starts"][0]), int(deg_model["starts"][0]))
    end_sec = min(int(ref_model["ends"][-1]), int(deg_model["ends"][-1]))
    first_anchor = ((start_sec + step_sec - 1) // step_sec) * step_sec
    last_anchor = (end_sec // step_sec) * step_sec
    if last_anchor - first_anchor < window_bins * step_sec:
        return []

    t = np.arange(first_anchor, last_anchor + step_sec, step_sec, dtype=np.int64)
    cum_ref = pf.eval_cumulative_piecewise(
        query_sec=t,
        starts=ref_model["starts"],
        ends=ref_model["ends"],
        dt=ref_model["dt"],
        value=ref_model["mass"],
        cum_before=ref_model["cum_mass_before"],
        total_value=float(ref_model["total_mass"]),
    )
    cum_deg = pf.eval_cumulative_piecewise(
        query_sec=t,
        starts=deg_model["starts"],
        ends=deg_model["ends"],
        dt=deg_model["dt"],
        value=deg_model["mass"],
        cum_before=deg_model["cum_mass_before"],
        total_value=float(deg_model["total_mass"]),
    )

    inc_ref = np.diff(cum_ref).astype(np.float64)
    inc_deg = np.diff(cum_deg).astype(np.float64)
    ts_end = pd.to_datetime(t[1:], unit="s")
    hour = pd.to_datetime((t[1:] // 3600) * 3600, unit="s")

    fixed_df = (
        pd.DataFrame(
            {
                "hour": hour,
                "ref_60m": inc_ref,
                "deg_60m": inc_deg,
            }
        )
        .groupby("hour", as_index=False)
        .agg(ref_60m=("ref_60m", "sum"), deg_60m=("deg_60m", "sum"))
    )
    fixed_ref = fixed_df["ref_60m"].to_numpy(dtype=np.float64)
    fixed_deg = fixed_df["deg_60m"].to_numpy(dtype=np.float64)
    fixed_wet = fixed_ref >= wet_threshold_mm
    fixed_q = pf.quantile_metrics(ref=fixed_ref, pred=fixed_deg, domain_mask=fixed_wet, q=quantile)

    moving_ref = pd.Series(inc_ref).rolling(window=window_bins, min_periods=window_bins).sum().to_numpy(dtype=np.float64)
    moving_deg = pd.Series(inc_deg).rolling(window=window_bins, min_periods=window_bins).sum().to_numpy(dtype=np.float64)
    moving_wet = moving_ref >= wet_threshold_mm
    moving_q = pf.quantile_metrics(ref=moving_ref, pred=moving_deg, domain_mask=moving_wet, q=quantile)

    return [
        {
            "window_type": "fixed_hour_60min",
            "n_samples": int(fixed_q["n_hours"]),
            "ref_q": float(fixed_q["ref_q"]),
            "pred_q": float(fixed_q["pred_q"]),
            "abs_bias": float(fixed_q["abs_bias"]),
            "rel_bias_pct": float(fixed_q["rel_bias_pct"]),
        },
        {
            "window_type": "moving_window_60min",
            "n_samples": int(moving_q["n_hours"]),
            "ref_q": float(moving_q["ref_q"]),
            "pred_q": float(moving_q["pred_q"]),
            "abs_bias": float(moving_q["abs_bias"]),
            "rel_bias_pct": float(moving_q["rel_bias_pct"]),
        },
    ]


def summarize_attenuation(station_phase_df: pd.DataFrame) -> pd.DataFrame:
    phase_median = (
        station_phase_df.groupby(["window_type", "delta_min", "phase_min"], as_index=False)["rel_bias_pct"]
        .median()
        .rename(columns={"rel_bias_pct": "phase_median_rel_bias_pct"})
    )
    out = (
        phase_median.groupby(["window_type", "delta_min"], as_index=False)["phase_median_rel_bias_pct"]
        .agg(
            median_rel_bias_pct="median",
            p10_rel_bias_pct=lambda s: pd.Series(s).quantile(0.10),
            p90_rel_bias_pct=lambda s: pd.Series(s).quantile(0.90),
            n_phase_offsets="count",
        )
        .sort_values(["window_type", "delta_min"])
    )
    return out


def summarize_phase_sensitivity(station_phase_df: pd.DataFrame) -> pd.DataFrame:
    by_station = (
        station_phase_df.groupby(["window_type", "st", "delta_min"], as_index=False)["rel_bias_pct"]
        .agg(
            phase_median_rel_bias_pct="median",
            phase_range_rel_bias_pct=lambda s: pd.Series(s).quantile(0.90) - pd.Series(s).quantile(0.10),
        )
    )
    out = (
        by_station.groupby(["window_type", "delta_min"], as_index=False)
        .agg(
            n_stations=("st", "count"),
            median_phase_range_rel_bias_pct=("phase_range_rel_bias_pct", "median"),
            p10_phase_range_rel_bias_pct=("phase_range_rel_bias_pct", lambda s: pd.Series(s).quantile(0.10)),
            p90_phase_range_rel_bias_pct=("phase_range_rel_bias_pct", lambda s: pd.Series(s).quantile(0.90)),
            median_phase_median_rel_bias_pct=("phase_median_rel_bias_pct", "median"),
        )
        .sort_values(["window_type", "delta_min"])
    )
    return out


def make_figure(attenuation: pd.DataFrame, phase_sens: pd.DataFrame, output_base: Path, quantile: float, wet_thr_mm: float) -> None:
    color = {
        "fixed_hour_60min": "#d62728",
        "moving_window_60min": "#1f77b4",
    }
    label = {
        "fixed_hour_60min": "Fixed-hour 60-min",
        "moving_window_60min": "Moving-window 60-min (5-min step)",
    }
    order = ["fixed_hour_60min", "moving_window_60min"]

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
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 9.8), sharex=True)

    ax = axes[0]
    for w in order:
        s = attenuation[attenuation["window_type"] == w].sort_values("delta_min")
        if s.empty:
            continue
        x = s["delta_min"].to_numpy(dtype=float)
        y = s["median_rel_bias_pct"].to_numpy(dtype=float)
        y0 = s["p10_rel_bias_pct"].to_numpy(dtype=float)
        y1 = s["p90_rel_bias_pct"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=2.0, color=color[w], label=label[w])
        ax.fill_between(x, y0, y1, color=color[w], alpha=0.16)
    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
    ax.set_xticks([15, 30, 60])
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("Relative difference (%)")
    ax.set_title(f"Attenuation at q={quantile:g} (wet >= {wet_thr_mm:g} mm)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    for w in order:
        s = phase_sens[phase_sens["window_type"] == w].sort_values("delta_min")
        if s.empty:
            continue
        x = s["delta_min"].to_numpy(dtype=float)
        y = s["median_phase_range_rel_bias_pct"].to_numpy(dtype=float)
        y0 = s["p10_phase_range_rel_bias_pct"].to_numpy(dtype=float)
        y1 = s["p90_phase_range_rel_bias_pct"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=2.0, color=color[w], label=label[w])
        ax.fill_between(x, y0, y1, color=color[w], alpha=0.16)
    ax.set_xticks([15, 30, 60])
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("Phase sensitivity (p90-p10, pp)")
    ax.set_title("Sensitivity to phase offset (station-median)")
    ax.grid(alpha=0.25)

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
    if any(d <= 0 for d in deltas):
        raise ValueError("All deltas must be positive.")
    if args.step_min <= 0 or args.window_min <= 0:
        raise ValueError("step_min and window_min must be positive.")
    if (args.window_min % args.step_min) != 0:
        raise ValueError("window_min must be a multiple of step_min.")

    period_start_utc = pf.parse_utc_timestamp(args.period_start_utc)
    period_end_utc = pf.parse_utc_timestamp(args.period_end_utc)
    if period_end_utc < period_start_utc:
        raise ValueError("period_end_utc must be >= period_start_utc.")
    period_start = period_start_utc.tz_convert("UTC").tz_localize(None)
    period_end = period_end_utc.tz_convert("UTC").tz_localize(None)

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

    models = pf.build_station_models(clean=clean, ref=ref, stations=stations)
    rows: list[dict[str, object]] = []

    for st in stations:
        station_model = models.get(st)
        if station_model is None:
            continue
        for delta_min in deltas:
            for phase_min in range(0, delta_min, args.step_min):
                deg_model = build_degraded_cumulative_model(
                    pf=pf,
                    station_model=station_model,
                    delta_min=delta_min,
                    phase_min=phase_min,
                )
                metrics = compute_bias_metrics_for_station_phase(
                    pf=pf,
                    ref_model=station_model,
                    deg_model=deg_model,
                    quantile=args.quantile,
                    wet_threshold_mm=args.wet_threshold_mm,
                    step_min=args.step_min,
                    window_min=args.window_min,
                )
                for m in metrics:
                    rows.append(
                        {
                            "st": st,
                            "delta_min": int(delta_min),
                            "phase_min": int(phase_min),
                            "jitter_mode": "J0",
                            "quantile": float(args.quantile),
                            "wet_threshold_mm": float(args.wet_threshold_mm),
                            **m,
                        }
                    )

    station_phase = pd.DataFrame(rows)
    if station_phase.empty:
        raise RuntimeError("No rows produced for mitigation evaluation.")

    attenuation = summarize_attenuation(station_phase)
    phase_sens = summarize_phase_sensitivity(station_phase)

    station_phase_path = args.output_dir / "protocol_frozen_mitigation_mw60_station_phase.csv"
    attenuation_path = args.output_dir / "protocol_frozen_mitigation_mw60_attenuation_summary.csv"
    phase_sens_path = args.output_dir / "protocol_frozen_mitigation_mw60_phase_sensitivity_summary.csv"
    figure_path = args.figure_dir / "figure5_mitigation_fixed_vs_moving60"

    station_phase.to_csv(station_phase_path, index=False)
    attenuation.to_csv(attenuation_path, index=False)
    phase_sens.to_csv(phase_sens_path, index=False)
    make_figure(
        attenuation=attenuation,
        phase_sens=phase_sens,
        output_base=figure_path,
        quantile=args.quantile,
        wet_thr_mm=args.wet_threshold_mm,
    )

    print(f"Saved: {station_phase_path}")
    print(f"Saved: {attenuation_path}")
    print(f"Saved: {phase_sens_path}")
    print(f"Saved: {figure_path.with_suffix('.png')}")
    print(f"Saved: {figure_path.with_suffix('.svg')}")

    for delta in [30, 60]:
        fixed_bias = attenuation[
            (attenuation["window_type"] == "fixed_hour_60min") & (attenuation["delta_min"] == delta)
        ]["median_rel_bias_pct"]
        moving_bias = attenuation[
            (attenuation["window_type"] == "moving_window_60min") & (attenuation["delta_min"] == delta)
        ]["median_rel_bias_pct"]
        fixed_phase = phase_sens[
            (phase_sens["window_type"] == "fixed_hour_60min") & (phase_sens["delta_min"] == delta)
        ]["median_phase_range_rel_bias_pct"]
        moving_phase = phase_sens[
            (phase_sens["window_type"] == "moving_window_60min") & (phase_sens["delta_min"] == delta)
        ]["median_phase_range_rel_bias_pct"]
        if not fixed_bias.empty and not moving_bias.empty and not fixed_phase.empty and not moving_phase.empty:
            print(
                f"Delta {delta}: bias fixed={fixed_bias.iloc[0]:.2f}% vs moving={moving_bias.iloc[0]:.2f}%; "
                f"phase-range fixed={fixed_phase.iloc[0]:.2f} pp vs moving={moving_phase.iloc[0]:.2f} pp"
            )


if __name__ == "__main__":
    main()
