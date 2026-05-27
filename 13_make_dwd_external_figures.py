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
        description="Create DWD external replication figures for the report appendix."
    )
    parser.add_argument(
        "--station-phase-metrics",
        type=Path,
        default=Path("paper 1/results/dwd_external_station_phase_metrics.csv"),
    )
    parser.add_argument(
        "--undercount-summary",
        type=Path,
        default=Path("paper 1/results/dwd_external_summary_undercount.csv"),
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


def make_dwd_tail_bias_p99(metrics: pd.DataFrame, out_dir: Path) -> None:
    sub = metrics[
        (metrics["domain"] == "wet_ge_1mm_refsum")
        & np.isfinite(metrics["m1_p99_rel_bias_pct"])
        & np.isfinite(metrics["m0_p99_rel_bias_pct"])
    ].copy()
    if sub.empty:
        return

    summary_rows: list[dict[str, float | int | str]] = []
    for method_name, col in (("M0_naive", "m0_p99_rel_bias_pct"), ("M1_overlap", "m1_p99_rel_bias_pct")):
        g = (
            sub.groupby("delta_min")[col]
            .agg(
                median="median",
                q25=lambda s: pd.Series(s).quantile(0.25),
                q75=lambda s: pd.Series(s).quantile(0.75),
            )
            .reset_index()
        )
        for _, r in g.iterrows():
            summary_rows.append(
                {
                    "method": method_name,
                    "delta_min": int(r["delta_min"]),
                    "median": float(r["median"]),
                    "q25": float(r["q25"]),
                    "q75": float(r["q75"]),
                }
            )
    plot_df = pd.DataFrame(summary_rows)

    colors = {"M0_naive": "#d62728", "M1_overlap": "#1f77b4"}
    labels = {"M0_naive": "M0 Naive", "M1_overlap": "M1 Overlap-aware"}

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    for method in ("M0_naive", "M1_overlap"):
        m = plot_df[plot_df["method"] == method].sort_values("delta_min")
        if m.empty:
            continue
        x = m["delta_min"].to_numpy(dtype=float)
        y = m["median"].to_numpy(dtype=float)
        y0 = m["q25"].to_numpy(dtype=float)
        y1 = m["q75"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=2.0, color=colors[method], label=labels[method])
        ax.fill_between(x, y0, y1, color=colors[method], alpha=0.16)

    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
    ax.set_xticks([15, 30, 60])
    ax.set_xlabel("Target cadence Delta (minutes)")
    ax.set_ylabel("Relative difference (%)")
    ax.set_title("DWD external replication: p99 relative difference (wet>=1 mm/h)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, out_dir / "figure_dwd_external_tail_bias_p99")


def make_dwd_undercount_domain_sensitivity(und: pd.DataFrame, out_dir: Path) -> None:
    sub = und[und["threshold_quantile"].isin(["q99", "q995"])].copy()
    if sub.empty:
        return
    sub["pooled_ratio"] = np.divide(
        sub["total_pred"].to_numpy(dtype=float),
        sub["total_ref"].to_numpy(dtype=float),
        out=np.full(len(sub), np.nan, dtype=float),
        where=sub["total_ref"].to_numpy(dtype=float) > 0,
    )

    domain_colors = {"wet_ge_1mm_refsum": "#1f77b4", "all_hours": "#2ca02c"}
    domain_labels = {"wet_ge_1mm_refsum": "Wet>=1 (ref)", "all_hours": "All hours"}
    thresh_labels = {"q99": "Threshold = ref q99", "q995": "Threshold = ref q99.5"}

    fig, axes = plt.subplots(2, 1, figsize=(8.8, 8.8), sharey=True)
    for ax, qname in zip(axes, ["q99", "q995"]):
        qsub = sub[sub["threshold_quantile"] == qname]
        for domain in ["wet_ge_1mm_refsum", "all_hours"]:
            d = qsub[qsub["domain"] == domain].sort_values("delta_min")
            if d.empty:
                continue
            x = d["delta_min"].to_numpy(dtype=float)
            y = d["median_ratio"].to_numpy(dtype=float)
            y0 = d["q25_ratio"].to_numpy(dtype=float)
            y1 = d["q75_ratio"].to_numpy(dtype=float)
            yp = d["pooled_ratio"].to_numpy(dtype=float)
            color = domain_colors[domain]
            label = domain_labels[domain]

            ax.plot(x, y, marker="o", linewidth=2.0, color=color, label=f"{label} median")
            ax.fill_between(x, y0, y1, color=color, alpha=0.15)
            ax.plot(x, yp, marker="s", linewidth=1.5, linestyle="--", color=color, label=f"{label} pooled")

        ax.set_title(thresh_labels[qname])
        ax.set_xticks([15, 30, 60])
        ax.grid(alpha=0.25)
        ax.set_ylim(0.0, 1.0)

    axes[0].set_ylabel("Exceedance count ratio (coarsened / reference)")
    axes[1].set_ylabel("Exceedance count ratio (coarsened / reference)")
    axes[1].set_xlabel("Target cadence Delta (minutes)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    save_fig(fig, out_dir / "figure_dwd_external_undercount_domain_sensitivity")


def main() -> None:
    set_publication_style()
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(args.station_phase_metrics)
    und = pd.read_csv(args.undercount_summary)

    make_dwd_tail_bias_p99(metrics=metrics, out_dir=args.output_dir)
    make_dwd_undercount_domain_sensitivity(und=und, out_dir=args.output_dir)


if __name__ == "__main__":
    main()
