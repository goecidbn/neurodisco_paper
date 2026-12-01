"""Plot of burst statistics per detection interval over recording time."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .style import CONDITION_LABELS, METRIC_LABELS, PALETTE

#: Metrics of the burst-statistics figures, in panel order.
BURST_METRICS: tuple[str, ...] = (
    "pop_mfr",
    "n_bursts_per_min",
    "avg_units_participating",
    "avg_burst_duration_s",
    "avg_spikes_per_burst",
    "frac_spikes_in_bursts",
    "avg_burst_spike_rate",
)


def plot_burst_statistics_over_time(
    burst_statistics_table: pd.DataFrame,
    *,
    condition_order: Sequence[str],
    palette: Mapping[str, Any] = PALETTE,
    tick_labels: Mapping[str, str] = CONDITION_LABELS,
    x_ticks: Sequence[float] | None = (0, 6, 12, 18),
    figsize: tuple[float, float] = (10.62, 5.31),
) -> tuple[plt.Figure, np.ndarray]:
    """Plot interval-level burst statistics over recording time.

    Seven panels (one per metric in :data:`BURST_METRICS`) and a legend
    panel on a 2 x 4 grid. Each line connects the detection intervals of one
    condition, plotted at the interval midpoint.

    Args:
        burst_statistics_table: Output of
            :func:`burstcorr.burst_stats.summarize_interval_burst_statistics`.
        condition_order: Order in which conditions are plotted.
        palette: Mapping from condition keys to plotting colors.
        tick_labels: Mapping from condition keys to legend labels.
        x_ticks: Optional recording-time ticks in hours.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure and two-dimensional axes array.
    """
    figure, axes = plt.subplots(2, 4, figsize=figsize, dpi=600, squeeze=False)
    flat_axes = axes.ravel()

    for index, column in enumerate(BURST_METRICS):
        ax = flat_axes[index]
        sns.lineplot(
            data=burst_statistics_table,
            x="time_h",
            y=column,
            hue="condition",
            hue_order=list(condition_order),
            palette=palette,
            estimator=None,
            errorbar=None,
            sort=True,
            legend=index == len(BURST_METRICS) - 1,
            ax=ax,
        )
        ax.set(xlabel="Time (h)", ylabel=METRIC_LABELS[column])
        if x_ticks is not None:
            ax.set_xticks(x_ticks)

    legend_source = flat_axes[len(BURST_METRICS) - 1]
    legend_ax = flat_axes[-1]
    legend_ax.axis("off")
    handles, labels = legend_source.get_legend_handles_labels()
    if legend_source.get_legend() is not None:
        legend_source.get_legend().remove()
    legend_ax.legend(
        handles,
        [tick_labels.get(label, label) for label in labels],
        loc="center",
        frameon=False,
        title="Condition",
    )

    figure.tight_layout()
    return figure, axes
