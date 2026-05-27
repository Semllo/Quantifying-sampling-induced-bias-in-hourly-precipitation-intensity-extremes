from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.titlesize": 12,
            "lines.linewidth": 2.2,
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reviewer-hardening experiments for Paper 1: cadence/phase decomposition, "
            "rainfall-regime stratification, TP-40 comparison, and cadence-aware correction."
        )
    )
    parser.add_argument(
        "--protocol-script",
        type=Path,
        default=Path("paper 1/src/07_protocol_frozen_experiment.py"),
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
        "--results-dir",
        type=Path,
        default=Path("paper 1/results"),
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("paper 1/figures"),
    )
    parser.add_argument("--deltas-min", type=str, default="15,30,60")
    parser.add_argument("--quantile", type=float, default=0.99)
    parser.add_argument("--wet-threshold-mm", type=float, default=1.0)
    parser.add_argument("--period-start-utc", type=str, default="2023-01-01 00:00:00")
    parser.add_argument("--period-end-utc", type=str, default="2025-12-31 23:59:59")
    return parser


def parse_int_list(raw: str) -> list[int]:
    return [int(t.strip()) for t in raw.split(",") if t.strip()]


def load_protocol_module(path: Path):
    spec = importlib.util.spec_from_file_location("protocol_frozen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load protocol module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def quantile10(s: pd.Series) -> float:
    return float(pd.Series(s).quantile(0.10))


def quantile90(s: pd.Series) -> float:
    return float(pd.Series(s).quantile(0.90))


def classify_reference_regime(df: pd.DataFrame) -> pd.Series:
    """Classify wet hours using only 5-min benchmark diagnostics."""
    psum = pd.to_numeric(df["precip_sum_h_ref"], errors="coerce")
    imax = pd.to_numeric(df["precip_max_h_ref"], errors="coerce")
    max5_mm = imax / 12.0
    concentration5 = max5_mm / psum.replace(0.0, np.nan)

    out = pd.Series("not_wet_or_unclassified", index=df.index, dtype="object")
    wet = psum >= 1.0
    concentrated = wet & ((concentration5 >= 0.40) | (imax >= 20.0))
    distributed = wet & (concentration5 <= 0.20) & (imax <= 10.0)
    mixed = wet & ~(concentrated | distributed)

    out.loc[concentrated] = "concentrated"
    out.loc[distributed] = "distributed"
    out.loc[mixed] = "mixed"
    return out


def add_regime_columns(paired: pd.DataFrame) -> pd.DataFrame:
    paired = paired.copy()
    paired["regime"] = classify_reference_regime(paired)
    paired["max5_share_of_hour"] = (
        (paired["precip_max_h_ref"].astype(float) / 12.0)
        / paired["precip_sum_h_ref"].astype(float).replace(0.0, np.nan)
    )
    return paired


def metric_rows_by_regime(pf, paired: pd.DataFrame, method: str, pred_col: str, q: float) -> tuple[list[dict], list[dict]]:
    q_rows: list[dict] = []
    e_rows: list[dict] = []
    ref = paired["precip_max_h_ref"].to_numpy(dtype=np.float64)
    pred = paired[pred_col].to_numpy(dtype=np.float64)
    base = {
        "method": method,
        "st": paired["st"].iloc[0],
        "delta_min": int(paired["delta_min"].iloc[0]),
        "phase_min": int(paired["phase_min"].iloc[0]),
        "jitter_mode": paired["jitter_mode"].iloc[0],
        "variable": "precip_max_h",
        "quantile": float(q),
        "wet_threshold_mm": 1.0,
    }
    for regime in ["concentrated", "mixed", "distributed"]:
        mask = paired["regime"].eq(regime).to_numpy()
        qm = pf.quantile_metrics(ref=ref, pred=pred, domain_mask=mask, q=q)
        q_rows.append({**base, "regime": regime, **qm})
        valid = mask & np.isfinite(ref) & np.isfinite(pred)
        for threshold in [5.0, 10.0, 20.0]:
            count_ref = int(np.sum(valid & (ref >= threshold)))
            count_pred = int(np.sum(valid & (pred >= threshold)))
            delta_rel = np.nan if count_ref == 0 else (count_pred - count_ref) / count_ref
            e_rows.append(
                {
                    **base,
                    "regime": regime,
                    "threshold_mm_per_h": threshold,
                    "n_hours": int(np.sum(valid)),
                    "count_ref": count_ref,
                    "count_pred": count_pred,
                    "delta_count_rel": delta_rel,
                }
            )
    return q_rows, e_rows


def build_decomposition(results_dir: Path, q: float, wet_thr: float) -> pd.DataFrame:
    qdf = pd.read_csv(results_dir / "protocol_frozen_quantiles_station_phase.csv")
    edf = pd.read_csv(results_dir / "protocol_frozen_exceedance_station_phase.csv")
    rows: list[dict] = []

    qsel = qdf[
        (qdf["jitter_mode"] == "J0")
        & (qdf["method"].isin(["M0_naive", "M1_overlap"]))
        & (qdf["season"] == "ALL")
        & (qdf["variable"] == "precip_max_h")
        & (qdf["wet_threshold_mm"] == wet_thr)
        & (qdf["quantile"] == q)
    ].copy()
    for (method, delta, st), g in qsel.groupby(["method", "delta_min", "st"], dropna=False):
        zero = g[g["phase_min"] == 0]["rel_bias_pct"]
        rows.append(
            {
                "metric": f"p{int(q * 100):02d}_bias_pct",
                "method": method,
                "delta_min": int(delta),
                "st": st,
                "zero_offset_value": float(zero.iloc[0]) if len(zero) else np.nan,
                "offset_median_value": float(g["rel_bias_pct"].median()),
                "phase_p10_value": float(g["rel_bias_pct"].quantile(0.10)),
                "phase_p90_value": float(g["rel_bias_pct"].quantile(0.90)),
                "phase_spread_value": float(g["rel_bias_pct"].quantile(0.90) - g["rel_bias_pct"].quantile(0.10)),
            }
        )

    esel = edf[
        (edf["jitter_mode"] == "J0")
        & (edf["method"].isin(["M0_naive", "M1_overlap"]))
        & (edf["season"] == "ALL")
        & (edf["variable"] == "precip_max_h")
        & (edf["wet_threshold_mm"] == wet_thr)
        & (edf["threshold_mm_per_h"].isin([10.0, 20.0]))
    ].copy()
    for (method, delta, st, threshold), g in esel.groupby(
        ["method", "delta_min", "st", "threshold_mm_per_h"], dropna=False
    ):
        zero = g[g["phase_min"] == 0]["delta_count_rel"]
        rows.append(
            {
                "metric": f"exceedance_{threshold:g}_delta_rel",
                "method": method,
                "delta_min": int(delta),
                "st": st,
                "zero_offset_value": float(zero.iloc[0]) if len(zero) else np.nan,
                "offset_median_value": float(g["delta_count_rel"].median()),
                "phase_p10_value": float(g["delta_count_rel"].quantile(0.10)),
                "phase_p90_value": float(g["delta_count_rel"].quantile(0.90)),
                "phase_spread_value": float(g["delta_count_rel"].quantile(0.90) - g["delta_count_rel"].quantile(0.10)),
            }
        )

    station = pd.DataFrame(rows)
    summary = (
        station.groupby(["metric", "method", "delta_min"], as_index=False)
        .agg(
            n_stations=("st", "count"),
            median_zero_offset=("zero_offset_value", "median"),
            median_offset_median=("offset_median_value", "median"),
            median_phase_spread=("phase_spread_value", "median"),
            p10_phase_spread=("phase_spread_value", quantile10),
            p90_phase_spread=("phase_spread_value", quantile90),
        )
        .sort_values(["metric", "method", "delta_min"])
    )
    return summary


def summarize_regime_metrics(q_rows: pd.DataFrame, e_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    qsum = (
        q_rows.groupby(["method", "regime", "delta_min"], as_index=False)
        .agg(
            n_station_phase=("rel_bias_pct", "count"),
            median_ref_q=("ref_q", "median"),
            median_pred_q=("pred_q", "median"),
            median_rel_bias_pct=("rel_bias_pct", "median"),
            p10_rel_bias_pct=("rel_bias_pct", quantile10),
            p90_rel_bias_pct=("rel_bias_pct", quantile90),
            median_n_hours=("n_hours", "median"),
        )
        .sort_values(["method", "regime", "delta_min"])
    )
    esum = (
        e_rows.groupby(["method", "regime", "threshold_mm_per_h", "delta_min"], as_index=False)
        .agg(
            n_station_phase=("delta_count_rel", "count"),
            median_delta_count_rel=("delta_count_rel", "median"),
            p10_delta_count_rel=("delta_count_rel", quantile10),
            p90_delta_count_rel=("delta_count_rel", quantile90),
            median_count_ref=("count_ref", "median"),
            median_count_pred=("count_pred", "median"),
        )
        .sort_values(["method", "regime", "threshold_mm_per_h", "delta_min"])
    )
    return qsum, esum


def build_cadence_correction(q_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    data = q_rows[
        (q_rows["method"] == "M1_overlap")
        & (q_rows["regime"].isin(["concentrated", "mixed", "distributed"]))
        & np.isfinite(q_rows["ref_q"])
        & np.isfinite(q_rows["pred_q"])
        & (q_rows["pred_q"] > 0)
    ].copy()
    data["raw_bias_pct"] = (data["pred_q"] / data["ref_q"] - 1.0) * 100.0
    for (delta, regime), g in data.groupby(["delta_min", "regime"], dropna=False):
        stations = sorted(g["st"].dropna().unique().tolist())
        for st in stations:
            train = g[g["st"] != st].copy()
            test = g[g["st"] == st].copy()
            if train.empty or test.empty:
                continue
            factor = float(np.nanmedian(train["ref_q"] / train["pred_q"]))
            corrected = test["pred_q"] * factor
            for idx, row in test.iterrows():
                corrected_bias = (float(corrected.loc[idx]) / float(row["ref_q"]) - 1.0) * 100.0
                rows.append(
                    {
                        "delta_min": int(delta),
                        "regime": regime,
                        "st": st,
                        "phase_min": int(row["phase_min"]),
                        "ref_q": float(row["ref_q"]),
                        "pred_q": float(row["pred_q"]),
                        "raw_bias_pct": float(row["raw_bias_pct"]),
                        "correction_factor_loso": factor,
                        "corrected_q": float(corrected.loc[idx]),
                        "corrected_bias_pct": corrected_bias,
                    }
                )
    return pd.DataFrame(rows)


def build_tp40_comparison(results_dir: Path) -> pd.DataFrame:
    station = pd.read_csv(results_dir / "protocol_frozen_mitigation_mw60_station_phase.csv")
    station = station[station["jitter_mode"].eq("J0")].copy()
    rows: list[dict] = []
    for window_type in ["fixed_hour_60min", "moving_window_60min"]:
        w = station[station["window_type"] == window_type].copy()
        for delta, g_delta in w.groupby("delta_min"):
            g60 = g_delta[g_delta["delta_min"] == 60]
            source = g60 if int(delta) == 60 else g_delta
            rows.append(
                {
                    "window_type": window_type,
                    "delta_min": int(delta),
                    "median_observed_bias_pct": float(source["rel_bias_pct"].median()),
                    "p10_observed_bias_pct": float(source["rel_bias_pct"].quantile(0.10)),
                    "p90_observed_bias_pct": float(source["rel_bias_pct"].quantile(0.90)),
                    "classical_fixed_to_moving_factor": 1.13,
                    "classical_fixed_window_bias_pct": (1.0 / 1.13 - 1.0) * 100.0 if window_type == "fixed_hour_60min" else 0.0,
                    "note": "TP-40 1.13 applies to fixed-window vs moving-window 60-min accumulation, not interval-rate maxima.",
                }
            )
    return pd.DataFrame(rows).sort_values(["window_type", "delta_min"])


def plot_decomposition(df: pd.DataFrame, output: Path) -> None:
    s = df[(df["metric"] == "p99_bias_pct") & (df["method"] == "M1_overlap")].sort_values("delta_min")
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    x = s["delta_min"].to_numpy(dtype=float)
    ax.plot(x, s["median_zero_offset"], marker="o", linewidth=2.0, label="zero offset")
    ax.plot(x, s["median_offset_median"], marker="s", linewidth=2.0, label="median over offsets")
    ax.plot(x, s["median_phase_spread"], marker="^", linewidth=2.0, label="phase spread p90-p10")
    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("p99 interval-rate diagnostic difference (%)")
    ax.set_title("Cadence and phase-alignment decomposition")
    ax.set_xticks([15, 30, 60])
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_regime(qsum: pd.DataFrame, output: Path) -> None:
    qsum = qsum[qsum["method"] == "M1_overlap"].copy()
    colors = {"concentrated": "#b2182b", "mixed": "#4d4d4d", "distributed": "#2166ac"}
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    for regime in ["concentrated", "mixed", "distributed"]:
        s = qsum[qsum["regime"] == regime].sort_values("delta_min")
        if s.empty:
            continue
        x = s["delta_min"].to_numpy(dtype=float)
        y = s["median_rel_bias_pct"].to_numpy(dtype=float)
        y0 = s["p10_rel_bias_pct"].to_numpy(dtype=float)
        y1 = s["p90_rel_bias_pct"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=2.0, color=colors[regime], label=regime)
        ax.fill_between(x, y0, y1, color=colors[regime], alpha=0.14)
    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.9)
    ax.set_xticks([15, 30, 60])
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("p99 interval-rate diagnostic difference (%)")
    ax.set_title("Regime dependence of cadence attenuation")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_tp40(df: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    colors = {"fixed_hour_60min": "#b2182b", "moving_window_60min": "#2166ac"}
    labels = {"fixed_hour_60min": "fixed-hour 60-min", "moving_window_60min": "moving-window 60-min"}
    for w in ["fixed_hour_60min", "moving_window_60min"]:
        s = df[df["window_type"] == w].sort_values("delta_min")
        ax.plot(
            s["delta_min"].to_numpy(dtype=float),
            s["median_observed_bias_pct"].to_numpy(dtype=float),
            marker="o",
            linewidth=2.0,
            color=colors[w],
            label=labels[w],
        )
    classical = float((1.0 / 1.13 - 1.0) * 100.0)
    ax.axhline(classical, color="0.2", linestyle="--", linewidth=1.1, label="TP-40 fixed/moving 1.13 equivalent")
    ax.scatter([60], [-69.6], marker="D", s=46, color="#4d4d4d", label="Pint,max p99 M1 median at 60 min")
    ax.scatter([60], [-76.0], marker="x", s=70, color="#4d4d4d", label="Pint,max p99 M1 zero offset at 60 min")
    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.9)
    ax.set_xticks([15, 30, 60])
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("p99 relative difference (%)")
    ax.set_title("Classical 1.13 adjustment benchmark")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_correction(corr: pd.DataFrame, output: Path) -> pd.DataFrame:
    summary = (
        corr.groupby(["regime", "delta_min"], as_index=False)
        .agg(
            median_raw_bias_pct=("raw_bias_pct", "median"),
            median_corrected_bias_pct=("corrected_bias_pct", "median"),
            median_abs_raw_bias_pct=("raw_bias_pct", lambda s: float(np.nanmedian(np.abs(s)))),
            median_abs_corrected_bias_pct=("corrected_bias_pct", lambda s: float(np.nanmedian(np.abs(s)))),
        )
        .sort_values(["regime", "delta_min"])
    )
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 9.8), sharey=True)
    for ax, regime in zip(axes, ["concentrated", "mixed", "distributed"]):
        s = summary[summary["regime"] == regime].sort_values("delta_min")
        x = np.arange(len(s))
        ax.bar(x - 0.18, s["median_abs_raw_bias_pct"], width=0.36, label="raw", color="#b2182b")
        ax.bar(x + 0.18, s["median_abs_corrected_bias_pct"], width=0.36, label="corrected", color="#2166ac")
        ax.set_xticks(x)
        ax.set_xticklabels(s["delta_min"].astype(int).astype(str).tolist())
        ax.set_title(regime)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Median absolute p99 difference (%)")
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("Delta (min)")
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    set_publication_style()
    args = build_parser().parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    pf = load_protocol_module(args.protocol_script)
    deltas = parse_int_list(args.deltas_min)
    stations = pd.read_csv(args.stations_csv)["st"].dropna().astype(str).unique().tolist()

    period_start = pf.parse_utc_timestamp(args.period_start_utc).tz_convert("UTC").tz_localize(None)
    period_end = pf.parse_utc_timestamp(args.period_end_utc).tz_convert("UTC").tz_localize(None)

    clean = pd.read_parquet(args.clean_obs)
    ref = pd.read_parquet(args.ref_hourly)
    clean["ts"] = pd.to_datetime(clean["ts"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
    ref["hour"] = pd.to_datetime(ref["hour"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
    clean = clean[clean["st"].astype(str).isin(stations)].copy()
    ref = ref[ref["st"].astype(str).isin(stations)].copy()
    clean = clean[(clean["ts"] >= period_start) & (clean["ts"] <= period_end)].copy()
    ref = ref[(ref["hour"] >= period_start.floor("h")) & (ref["hour"] <= period_end.floor("h"))].copy()

    decomposition = build_decomposition(args.results_dir, q=args.quantile, wet_thr=args.wet_threshold_mm)
    decomposition.to_csv(args.results_dir / "reviewer_exp2_cadence_phase_decomposition_summary.csv", index=False)
    plot_decomposition(decomposition, args.figure_dir / "reviewer_exp2_cadence_phase_decomposition")

    models = pf.build_station_models(clean=clean, ref=ref, stations=stations)
    q_rows: list[dict] = []
    e_rows: list[dict] = []
    regime_counts: list[dict] = []
    method_cols = {
        "M0_naive": "precip_max_h_m0",
        "M1_overlap": "precip_max_h_m1",
    }
    for st in stations:
        model = models.get(st)
        if model is None:
            continue
        for delta in deltas:
            for phase in range(0, delta, 5):
                paired = pf.build_station_scenario_pairs(
                    station_model=model,
                    delta_min=delta,
                    phase_min=phase,
                    jitter_mode="J0",
                    jitter_abs_min=0.0,
                    seed=42,
                    station_id=st,
                )
                if paired.empty:
                    continue
                paired = add_regime_columns(paired)
                counts = paired["regime"].value_counts().to_dict()
                regime_counts.append(
                    {
                        "st": st,
                        "delta_min": int(delta),
                        "phase_min": int(phase),
                        "n_concentrated": int(counts.get("concentrated", 0)),
                        "n_mixed": int(counts.get("mixed", 0)),
                        "n_distributed": int(counts.get("distributed", 0)),
                    }
                )
                for method, pred_col in method_cols.items():
                    qr, er = metric_rows_by_regime(pf, paired, method=method, pred_col=pred_col, q=args.quantile)
                    q_rows.extend(qr)
                    e_rows.extend(er)

    q_regime = pd.DataFrame(q_rows)
    e_regime = pd.DataFrame(e_rows)
    counts_df = pd.DataFrame(regime_counts)
    q_regime.to_csv(args.results_dir / "reviewer_exp1_regime_quantiles_station_phase.csv", index=False)
    e_regime.to_csv(args.results_dir / "reviewer_exp1_regime_exceedance_station_phase.csv", index=False)
    counts_df.to_csv(args.results_dir / "reviewer_exp1_regime_counts_station_phase.csv", index=False)

    qsum, esum = summarize_regime_metrics(q_regime, e_regime)
    qsum.to_csv(args.results_dir / "reviewer_exp1_regime_quantiles_summary.csv", index=False)
    esum.to_csv(args.results_dir / "reviewer_exp1_regime_exceedance_summary.csv", index=False)
    plot_regime(qsum, args.figure_dir / "reviewer_exp1_regime_stratification")

    tp40 = build_tp40_comparison(args.results_dir)
    tp40.to_csv(args.results_dir / "reviewer_exp3_tp40_comparison_summary.csv", index=False)
    plot_tp40(tp40, args.figure_dir / "reviewer_exp3_tp40_comparison")

    corr = build_cadence_correction(q_regime)
    corr.to_csv(args.results_dir / "reviewer_exp5_cadence_correction_loso_station_phase.csv", index=False)
    corr_summary = plot_correction(corr, args.figure_dir / "reviewer_exp5_cadence_correction")
    corr_summary.to_csv(args.results_dir / "reviewer_exp5_cadence_correction_summary.csv", index=False)

    diagnostics = {
        "n_stations_requested": int(len(stations)),
        "n_station_models": int(len(models)),
        "deltas_min": deltas,
        "quantile": float(args.quantile),
        "wet_threshold_mm": float(args.wet_threshold_mm),
        "n_regime_quantile_rows": int(len(q_regime)),
        "n_regime_exceedance_rows": int(len(e_regime)),
        "n_correction_rows": int(len(corr)),
    }
    pd.Series(diagnostics).to_json(args.results_dir / "reviewer_hardening_experiments_diagnostics.json", indent=2)


if __name__ == "__main__":
    main()
