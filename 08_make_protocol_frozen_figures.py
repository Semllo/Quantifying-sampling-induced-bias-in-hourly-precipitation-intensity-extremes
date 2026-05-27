from __future__ import annotations

import argparse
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
        description="Create final non-redundant figure set from protocol_frozen outputs."
    )
    parser.add_argument(
        "--quantiles-station-phase",
        type=Path,
        default=Path("paper 1/results/protocol_frozen_quantiles_station_phase.csv"),
    )
    parser.add_argument(
        "--topk-station-phase",
        type=Path,
        default=Path("paper 1/results/protocol_frozen_topk_station_phase.csv"),
    )
    parser.add_argument(
        "--exceedance-summary",
        type=Path,
        default=Path("paper 1/results/protocol_frozen_exceedance_summary.csv"),
    )
    parser.add_argument(
        "--quantiles-summary",
        type=Path,
        default=Path("paper 1/results/protocol_frozen_quantiles_summary.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper 1/figures"),
    )
    return parser


def save_fig(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _phase_band(
    qsp: pd.DataFrame,
    method: str,
    quantile: float,
    domain: str,
) -> pd.DataFrame:
    sub = qsp[
        (qsp["season"] == "ALL")
        & (qsp["jitter_mode"] == "J0")
        & (qsp["method"] == method)
        & (qsp["variable"] == "precip_max_h")
        & (qsp["domain"] == domain)
        & (qsp["quantile"] == quantile)
    ].copy()
    if sub.empty:
        return pd.DataFrame()

    phase_med = (
        sub.groupby(["delta_min", "phase_min"], as_index=False)["rel_bias_pct"]
        .median()
        .rename(columns={"rel_bias_pct": "phase_median_bias"})
    )
    out = (
        phase_med.groupby("delta_min")["phase_median_bias"]
        .agg(
            median="median",
            p10=lambda s: pd.Series(s).quantile(0.10),
            p90=lambda s: pd.Series(s).quantile(0.90),
        )
        .reset_index()
    )
    return out.sort_values("delta_min")


def make_figure1_bias_tail(qsp: pd.DataFrame, out_dir: Path) -> None:
    quantiles = [0.95, 0.99, 0.999]
    methods = ["M0_naive", "M1_overlap"]
    colors = {"M0_naive": "#d62728", "M1_overlap": "#1f77b4"}
    labels = {"M0_naive": "M0 Naive", "M1_overlap": "M1 Overlap-aware"}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), sharex=True, sharey=True)
    for ax, q in zip(axes, quantiles):
        for method in methods:
            band = _phase_band(qsp=qsp, method=method, quantile=q, domain="wet_ge_1.0mm")
            if band.empty:
                continue
            x = band["delta_min"].to_numpy(dtype=float)
            y = band["median"].to_numpy(dtype=float)
            y0 = band["p10"].to_numpy(dtype=float)
            y1 = band["p90"].to_numpy(dtype=float)
            ax.plot(x, y, marker="o", linewidth=2.0, color=colors[method], label=labels[method])
            ax.fill_between(x, y0, y1, color=colors[method], alpha=0.18)

        ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
        ax.set_title(f"q={q:g}")
        ax.set_xlabel("Target cadence Delta (minutes)")
        ax.grid(alpha=0.25)
        ax.set_xticks([15, 30, 60])
    axes[0].set_ylabel("Relative difference (%)")
    handles, lab = axes[0].get_legend_handles_labels()
    fig.legend(handles, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save_fig(fig, out_dir / "figure1_tail_bias_vs_delta_method")


def make_figure2_topk_overlap(tsp: pd.DataFrame, out_dir: Path) -> None:
    sub = tsp[
        (tsp["season"] == "ALL")
        & (tsp["jitter_mode"] == "J0")
        & (tsp["variable"] == "precip_max_h")
        & (tsp["domain"] == "wet_ge_1.0mm")
        & (tsp["k"].isin([1, 5]))
    ].copy()
    if sub.empty:
        return

    phase_med = (
        sub.groupby(["method", "delta_min", "k", "phase_min"], as_index=False)["missed_rate"]
        .median()
        .rename(columns={"missed_rate": "phase_median_missed"})
    )

    methods = ["M0_naive", "M1_overlap"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.1), sharey=True)
    width = 0.35
    for ax, method in zip(axes, methods):
        sm = phase_med[phase_med["method"] == method]
        for j, k in enumerate([1, 5]):
            data = []
            for d in [15, 30, 60]:
                vals = sm[(sm["delta_min"] == d) & (sm["k"] == k)]["phase_median_missed"].dropna().to_numpy()
                data.append(vals)
            positions = np.array([1, 2, 3], dtype=float) + (j - 0.5) * width
            bp = ax.boxplot(
                data,
                positions=positions,
                widths=0.28,
                patch_artist=True,
                showfliers=False,
                whis=(10, 90),
            )
            face = "#9ecae1" if k == 1 else "#fdae6b"
            for patch in bp["boxes"]:
                patch.set_facecolor(face)
                patch.set_alpha(0.85)
            for med in bp["medians"]:
                med.set_color("black")
                med.set_linewidth(1.3)

        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["15", "30", "60"])
        ax.set_xlabel("Target cadence Delta (minutes)")
        ax.set_title("M0 Naive" if method == "M0_naive" else "M1 Overlap-aware")
        ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("Top-k overlap loss (missed rate)")
    from matplotlib.patches import Patch
    fig.legend(
        handles=[
            Patch(facecolor="#9ecae1", edgecolor="black", alpha=0.85, label="k=1"),
            Patch(facecolor="#fdae6b", edgecolor="black", alpha=0.85, label="k=5"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save_fig(fig, out_dir / "figure2_topk_overlap_loss")


def make_figure3_exceedance(esum: pd.DataFrame, out_dir: Path) -> None:
    sub = esum[
        (esum["season"] == "ALL")
        & (esum["jitter_mode"] == "J0")
        & (esum["variable"] == "precip_max_h")
        & (esum["domain"] == "wet_ge_1.0mm")
        & (esum["threshold_mm_per_h"].isin([5.0, 10.0, 20.0]))
        & (esum["method"].isin(["M0_naive", "M1_overlap"]))
    ].copy()
    if sub.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), sharey=True)
    methods = ["M0_naive", "M1_overlap"]
    colors = {"M0_naive": "#d62728", "M1_overlap": "#1f77b4"}
    labels = {"M0_naive": "M0 Naive", "M1_overlap": "M1 Overlap-aware"}
    x = np.arange(3, dtype=float)
    width = 0.34
    for ax, thr in zip(axes, [5.0, 10.0, 20.0]):
        st = sub[sub["threshold_mm_per_h"] == thr]
        for i, method in enumerate(methods):
            sm = st[st["method"] == method].sort_values("delta_min")
            y = (sm["median_delta_count_rel"].to_numpy(dtype=float) * 100.0)
            ax.bar(x + (i - 0.5) * width, y, width=width, color=colors[method], alpha=0.85, label=labels[method])
        ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["15", "30", "60"])
        ax.set_xlabel("Target cadence Delta (minutes)")
        ax.set_title(f"Threshold >= {int(thr)} mm/h")
        ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("Exceedance-count change (%)")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save_fig(fig, out_dir / "figure3_exceedance_count_change")


def make_figure4_controls(qsum: pd.DataFrame, qsp: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.1), sharex=False)

    # 4A: P_sum vs P_int_max
    a = qsum[
        (qsum["season"] == "ALL")
        & (qsum["jitter_mode"] == "J0")
        & (qsum["quantile"] == 0.99)
        & (qsum["domain"] == "wet_ge_1.0mm")
        & (qsum["variable"].isin(["precip_sum_h", "precip_max_h"]))
        & (qsum["method"].isin(["M0_naive", "M1_overlap"]))
    ].copy()
    styles = {
        ("M0_naive", "precip_max_h"): ("#d62728", "-", "M0 P_int_max"),
        ("M1_overlap", "precip_max_h"): ("#1f77b4", "-", "M1 P_int_max"),
        ("M0_naive", "precip_sum_h"): ("#d62728", "--", "M0 P_sum"),
        ("M1_overlap", "precip_sum_h"): ("#1f77b4", "--", "M1 P_sum"),
    }
    ax = axes[0]
    for key, (color, ls, label) in styles.items():
        m, v = key
        s = a[(a["method"] == m) & (a["variable"] == v)].sort_values("delta_min")
        if s.empty:
            continue
        ax.plot(s["delta_min"], s["median_rel_bias_pct"], marker="o", linewidth=2.0, linestyle=ls, color=color, label=label)
    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
    ax.grid(alpha=0.25)
    ax.set_xticks([15, 30, 60])
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("Median relative difference (%)")
    ax.set_title("Accumulation vs interval-rate maximum")
    ax.legend(frameon=False, ncol=2)

    # 4B: Wind as control (M1)
    b = qsum[
        (qsum["season"] == "ALL")
        & (qsum["jitter_mode"] == "J0")
        & (qsum["method"] == "M1_overlap")
        & (qsum["variable"] == "gust_h")
        & (qsum["domain"].isin(["all_hours", "high_wind_p90"]))
        & (qsum["quantile"].isin([0.95, 0.99]))
    ].copy()
    ax = axes[1]
    for domain, color in [("all_hours", "#2ca02c"), ("high_wind_p90", "#9467bd")]:
        for q, ls in [(0.95, "-"), (0.99, "--")]:
            s = b[(b["domain"] == domain) & (b["quantile"] == q)].sort_values("delta_min")
            if s.empty:
                continue
            lab = f"{domain}, q={q:g}"
            ax.plot(s["delta_min"], s["median_rel_bias_pct"], marker="o", linewidth=2.0, linestyle=ls, color=color, label=lab)
    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
    ax.grid(alpha=0.25)
    ax.set_xticks([15, 30, 60])
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("Median relative difference (%)")
    ax.set_title("Wind-gust negative control")
    ax.legend(frameon=False)

    fig.tight_layout()
    save_fig(fig, out_dir / "figure4_controls_mass_vs_peak_and_wind")


def make_appendix_seasonal(qsum: pd.DataFrame, out_dir: Path) -> None:
    sub = qsum[
        (qsum["method"] == "M1_overlap")
        & (qsum["jitter_mode"] == "J0")
        & (qsum["variable"] == "precip_max_h")
        & (qsum["domain"] == "wet_ge_1.0mm")
        & (qsum["quantile"] == 0.99)
        & (qsum["season"].isin(["ALL", "DJF", "JJA"]))
    ].copy()
    if sub.empty:
        return

    colors = {"ALL": "#1f77b4", "DJF": "#ff7f0e", "JJA": "#d62728"}
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for season in ["ALL", "DJF", "JJA"]:
        s = sub[sub["season"] == season].sort_values("delta_min")
        if s.empty:
            continue
        x = s["delta_min"].to_numpy(dtype=float)
        y = s["median_rel_bias_pct"].to_numpy(dtype=float)
        y0 = s["p10_rel_bias_pct"].to_numpy(dtype=float)
        y1 = s["p90_rel_bias_pct"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=2.0, color=colors[season], label=season)
        ax.fill_between(x, y0, y1, color=colors[season], alpha=0.15)

    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
    ax.set_xticks([15, 30, 60])
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("Relative bias (%)")
    ax.set_title("Appendix A1. Seasonal robustness (M1, P_int_max p99, wet>=1 mm/h)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, out_dir / "appendix_a1_seasonal_m1_pintmax_p99")


def main() -> None:
    set_publication_style()
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    qsp = pd.read_csv(args.quantiles_station_phase)
    tsp = pd.read_csv(args.topk_station_phase)
    esum = pd.read_csv(args.exceedance_summary)
    qsum = pd.read_csv(args.quantiles_summary)

    make_figure1_bias_tail(qsp=qsp, out_dir=args.output_dir)
    make_figure2_topk_overlap(tsp=tsp, out_dir=args.output_dir)
    make_figure3_exceedance(esum=esum, out_dir=args.output_dir)
    make_figure4_controls(qsum=qsum, qsp=qsp, out_dir=args.output_dir)
    make_appendix_seasonal(qsum=qsum, out_dir=args.output_dir)

    print("Saved final figure set in", args.output_dir)


if __name__ == "__main__":
    main()
