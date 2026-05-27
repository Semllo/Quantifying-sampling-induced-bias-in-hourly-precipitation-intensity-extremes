from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def draw_interval(ax, x0, x1, y, color, label, height=0.18):
    ax.add_patch(Rectangle((x0, y - height / 2), x1 - x0, height, facecolor=color, edgecolor="black", lw=1.0))
    ax.text((x0 + x1) / 2, y, label, ha="center", va="center", fontsize=11)


def main() -> None:
    out_dir = Path("paper 1/figures")
    manuscript_dir = Path("paper 1/Manuscript")
    out_dir.mkdir(parents=True, exist_ok=True)
    manuscript_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )

    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.0), sharex=True)

    for ax in axes:
        ax.set_xlim(0, 120)
        ax.set_ylim(0, 1)
        ax.axvspan(0, 60, facecolor="#f1f1f1", edgecolor="none")
        ax.axvspan(60, 120, facecolor="#ffffff", edgecolor="none")
        ax.axvline(60, color="black", lw=1.2)
        ax.text(30, 0.94, "Hour h", ha="center", va="center", fontsize=11)
        ax.text(90, 0.94, "Hour h+1", ha="center", va="center", fontsize=11)
        ax.set_yticks([])
        ax.set_xticks([0, 30, 60, 90, 120])
        ax.set_xlabel("Minutes relative to hour h")
        ax.spines[["left", "right", "top"]].set_visible(False)

    ax = axes[0]
    ax.set_title("M0 naive timestamp binning", loc="left", fontsize=11, fontweight="bold")
    draw_interval(ax, 45, 75, 0.58, "#d9a441", "30-min report\n4 mm")
    ax.annotate(
        "Full amount assigned\nto timestamp hour",
        xy=(75, 0.58),
        xytext=(83, 0.38),
        arrowprops=dict(arrowstyle="->", lw=1.0),
        fontsize=11,
        ha="left",
        va="center",
    )
    ax.add_patch(Rectangle((60, 0.12), 60, 0.16, facecolor="#d9a441", edgecolor="black", lw=1.0))
    ax.text(90, 0.20, "4 mm in h+1", ha="center", va="center", fontsize=11)
    ax.text(30, 0.20, "0 mm in h", ha="center", va="center", fontsize=11)

    ax = axes[1]
    ax.set_title("M1 overlap-aware allocation", loc="left", fontsize=11, fontweight="bold")
    draw_interval(ax, 45, 75, 0.58, "#7bb6d9", "30-min report\n4 mm")
    ax.annotate(
        "Split by temporal overlap",
        xy=(60, 0.58),
        xytext=(70, 0.39),
        arrowprops=dict(arrowstyle="->", lw=1.0),
        fontsize=11,
        ha="left",
        va="center",
    )
    ax.add_patch(Rectangle((45, 0.12), 15, 0.16, facecolor="#7bb6d9", edgecolor="black", lw=1.0))
    ax.add_patch(Rectangle((60, 0.12), 15, 0.16, facecolor="#7bb6d9", edgecolor="black", lw=1.0))
    ax.text(52.5, 0.20, "2 mm", ha="center", va="center", fontsize=11)
    ax.text(67.5, 0.20, "2 mm", ha="center", va="center", fontsize=11)
    ax.text(30, 0.05, "Mass preserved in h", ha="center", va="center", fontsize=10)
    ax.text(90, 0.05, "Mass preserved in h+1", ha="center", va="center", fontsize=10)

    fig.suptitle("Boundary handling in hourly precipitation products", y=1.02, fontsize=12)
    fig.tight_layout()

    for base in [out_dir / "figure_method_m0_m1_schematic", manuscript_dir / "figure_method_m0_m1_schematic"]:
        fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches="tight")
        fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
