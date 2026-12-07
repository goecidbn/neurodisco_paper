"""Colors, labels, and Matplotlib settings shared by all figures."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import FixedLocator, FuncFormatter

from .config import CONDITION_ORDER

_Y_OR_BR = sns.color_palette("YlOrBr", 7)
_PURPLES = sns.color_palette("Purples", 10)

#: Color of every condition key. Spontaneous activity is grey; sparse
#: (0.08) stimulation uses purples and dense (0.25) stimulation oranges,
#: darker for higher voltage.
PALETTE: dict[str, Any] = {
    "spont_nan": "#808080",
    "0.08_5.2": _PURPLES[5],
    "0.08_5.5": _PURPLES[7],
    "0.08_6.0": _PURPLES[9],
    "0.25_5.2": _Y_OR_BR[2],
    "0.25_5.5": _Y_OR_BR[4],
    "0.25_6.0": _Y_OR_BR[6],
}

#: Short display label of every condition key (s = sparse, d = dense).
CONDITION_LABELS: dict[str, str] = dict(
    zip(CONDITION_ORDER, ["spont.", "s1", "s2", "s3", "d1", "d2", "d3"], strict=True)
)

#: Axis labels of the interval-level burst statistics.
METRIC_LABELS: dict[str, str] = {
    "pop_mfr": "MFR per unit (Hz)",
    "n_bursts_per_min": "# Bursts/min",
    "avg_units_participating": "Avg. Units Participating",
    "avg_burst_duration_s": "Avg. Burst Duration (s)",
    "avg_spikes_per_burst": "Avg. Spikes per Burst",
    "frac_spikes_in_bursts": "Fraction of Spikes in Bursts",
    "avg_burst_spike_rate": "Avg. Burst Spike Rate (Hz)",
}

#: Matplotlib settings of the method-paper figures. Arial is used when
#: installed; Liberation Sans is metrically identical (Linux).
PAPER_RC: dict[str, Any] = {
    "figure.figsize": (3.54, 3.54),
    "figure.dpi": 600,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.linewidth": 1.5,
    "axes.titlesize": 13,
    "boxplot.boxprops.color": "black",
    "boxplot.medianprops.color": "black",
    "boxplot.whiskerprops.color": "black",
    "boxplot.capprops.color": "black",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}


@contextmanager
def fixed_jitter(seed: int = 0) -> Iterator[None]:
    """Make the random jitter of seaborn strip plots reproducible.

    Seaborn draws strip-plot jitter from NumPy's global random state. The
    state is seeded inside the context and restored afterwards.

    Args:
        seed: Seed of the jitter.
    """
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def apply_paper_style() -> None:
    """Apply :data:`PAPER_RC` to the global Matplotlib configuration."""
    plt.rcParams.update(PAPER_RC)


def save_figure(
    figure: plt.Figure,
    output_stem: str | Path,
    *,
    formats: Sequence[str] = ("svg", "png"),
    dpi: int = 600,
    close: bool = False,
) -> list[Path]:
    """Save one figure in several formats.

    Args:
        figure: Figure to save.
        output_stem: Destination path without extension.
        formats: File extensions, for example ``("svg", "png")``.
        dpi: Resolution for raster formats.
        close: Close the figure after saving.

    Returns:
        Paths of the written files.

    Raises:
        ValueError: If a format is empty.
    """
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    try:
        for extension in formats:
            suffix = str(extension).strip().lower().lstrip(".")
            if not suffix:
                raise ValueError("Figure formats must not be empty.")
            path = stem.parent / f"{stem.name}.{suffix}"
            figure.savefig(path, dpi=dpi, bbox_inches="tight")
            paths.append(path)
    finally:
        if close:
            plt.close(figure)
    return paths


def set_relative_ticks(
    ax: plt.Axes,
    xmin: float,
    width: float,
    *,
    x_unit: str = "s",
    timescale: str = "s",
    n: int = 6,
    decimals: int | None = None,
) -> None:
    """Show a window ``[xmin, xmin + width]`` with ticks relative to ``xmin``.

    Args:
        ax: Target axes.
        xmin: Window start in the unit of the x data.
        width: Window width in the unit of the x data.
        x_unit: Unit of the x data: ``"h"``, ``"min"``, ``"s"``, or ``"ms"``.
        timescale: Unit of the tick labels (same choices).
        n: Number of equally spaced ticks, including both ends.
        decimals: Decimals of the tick labels; default depends on
            ``timescale``.

    Raises:
        ValueError: If a unit is not supported.
    """
    seconds_per_unit = {"h": 3600.0, "min": 60.0, "s": 1.0, "ms": 1e-3}
    if x_unit not in seconds_per_unit or timescale not in seconds_per_unit:
        raise ValueError("x_unit and timescale must be one of: 'h', 'min', 's', 'ms'")

    factor = seconds_per_unit[x_unit] / seconds_per_unit[timescale]
    if decimals is None:
        decimals = {"h": 2, "min": 2, "s": 2, "ms": 0}[timescale]

    ticks = xmin + np.linspace(0.0, width, n)
    ax.set_xlim(xmin, xmin + width)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, pos, xmin=xmin, factor=factor, dec=decimals:
                      f"{((v - xmin) * factor):.{dec}f}")
    )


def panel_letter(ax: Any, letter: str, dx_points: float = -34, dy_points: float = 4) -> None:
    """Bold panel letter above the top left corner of ``ax``, as in the paper."""
    text = ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                       xytext=(dx_points, dy_points), textcoords="offset points",
                       ha="left", va="bottom", fontsize=12, fontweight="bold",
                       annotation_clip=False)
    text.set_in_layout(True)

