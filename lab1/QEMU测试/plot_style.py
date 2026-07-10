#!/usr/bin/env python3
"""Shared matplotlib style helpers for QEMU paper plots."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

BASELINE_NAVY = "#18324A"
BASELINE_BLUE = "#5B8CC0"
OUR_RED = "#D35D5D"
ACCENT_GOLD = "#C89A3D"
NEUTRAL_GRAY = "#D5DDE7"
TEXT_DARK = "#243342"
GRID_COLOR = "#D9E1EA"
SPINE_COLOR = "#AEBBC9"

PathLike = Union[str, Path]


def setup_matplotlib():
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.9,
            "axes.labelcolor": TEXT_DARK,
            "axes.titlecolor": TEXT_DARK,
            "axes.titleweight": "semibold",
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "text.color": TEXT_DARK,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def style_axes(ax, grid_axis: Optional[str] = "y") -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(axis="both", colors=TEXT_DARK)

    ax.grid(False)
    if grid_axis:
        ax.grid(
            axis=grid_axis,
            color=GRID_COLOR,
            linestyle=(0, (3, 3)),
            linewidth=0.8,
            alpha=0.9,
        )


def save_figure(fig, output_path: PathLike) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
