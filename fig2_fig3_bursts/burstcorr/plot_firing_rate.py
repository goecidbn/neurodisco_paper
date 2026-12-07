"""Firing-rate overview figure of a long recording (method-paper layout)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm

from .config import CONDITION_ORDER
from .stimuli import ExampleEvent
from matplotlib.patches import ConnectionPatch

from .style import PALETTE, panel_letter, set_relative_ticks

#: Panels in the top-right block of the overview figure: (column, y label).
OVERVIEW_METRICS: tuple[tuple[str, str], ...] = (
    ("pop_mfr", "MFR per unit (Hz)"),
    ("n_bursts_per_min", "# bursts per min"),
    ("avg_units_participating", "Mean # units in burst"),
    ("frac_spikes_in_bursts", "Frac. of spikes in bursts"),
)


def plot_firing_rate_heatmap(
    relative_rates: pd.DataFrame,
    *,
    ax: plt.Axes | None = None,
    cbar_kws: dict | None = None,
    **kwargs: Any,
) -> plt.Axes:
    """Plot relative firing rates of all units over recording time.

    The diverging colormap is centered at 1 (white = the unit's baseline
    rate), blue below and red above baseline, clipped to [0, 2]. X ticks are
    placed every third hour and at the final full hour.

    Args:
        relative_rates: Unit-by-sub-window matrix whose column labels are
            sub-window starts in seconds.
        ax: Target axes; the current axes when omitted.
        cbar_kws: Keyword arguments of the colorbar.
        **kwargs: Passed to :func:`seaborn.heatmap`.

    Returns:
        The axes.
    """
    if ax is None:
        ax = plt.gca()

    sns.heatmap(
        relative_rates,
        cmap=plt.get_cmap("coolwarm").copy(),
        norm=TwoSlopeNorm(vmin=0, vcenter=1.0, vmax=2.0),
        cbar_kws=cbar_kws,
        xticklabels=False,
        yticklabels=True,
        ax=ax,
        **kwargs,
    )

    start_time = relative_rates.columns[0]
    end_time = relative_rates.columns[-1]
    hours = np.array(relative_rates.columns) / 3600

    tick_hours = np.arange(np.ceil(start_time / 3600), np.floor(end_time / 3600) + 1, 3)
    final_hour = float(np.round(hours[-1]))
    if final_hour not in tick_hours:
        tick_hours = np.append(tick_hours, final_hour)
    tick_hours = np.unique(tick_hours)
    tick_positions = [np.argmin(np.abs(hours - h)) for h in tick_hours]
    ax.set_xticks(tick_positions, [str(int(h)) for h in tick_hours])
    return ax


def _set_end_ticks(ax: plt.Axes, duration_h: float) -> None:
    """Show only the recording start and end on a recording-time axis.

    Args:
        ax: Axes whose x data are recording time in hours.
        duration_h: Recording duration in hours.
    """
    ax.set_xlim(0.0, duration_h)
    ax.set_xticks([0.0, duration_h])
    ax.set_xticklabels(["0", f"{round(duration_h, 1):g}h"])
    ax.set_xlabel("")


def _draw_raster(
    ax: plt.Axes,
    spike_trains: Sequence[np.ndarray],
    t0: float,
    t1: float,
    *,
    markersize: float,
    alpha: float,
) -> None:
    """Draw spikes of all units in ``[t0, t1]`` as vertical ticks.

    Only spikes inside the visible window are passed to Matplotlib, which
    gives the same image as plotting the full recording but keeps vector
    files small.

    Args:
        ax: Target axes.
        spike_trains: Sorted spike times per unit; row ``j`` is drawn at y=j.
        t0: Window start in seconds.
        t1: Window end in seconds.
        markersize: Tick marker size.
        alpha: Tick opacity.
    """
    for row, times in enumerate(spike_trains):
        left, right = np.searchsorted(times, [t0, t1], side="left")
        visible = times[left:right]
        ax.plot(
            visible,
            np.full(visible.shape, row),
            "|",
            markersize=markersize,
            alpha=alpha,
            color="black",
        )


def _mark_example(
    ax: plt.Axes,
    example: ExampleEvent,
    palette: Mapping[str, Any],
    *,
    scale: float,
    mark_spontaneous: bool,
) -> None:
    """Draw the stimulation bar (or spontaneous marker) at the top of a panel.

    Args:
        ax: Target axes.
        example: Example event.
        palette: Mapping from condition keys to colors.
        scale: Factor converting seconds to the axes' x unit.
        mark_spontaneous: Draw a short tick at the onset of spontaneous
            examples (used in the population-rate row).
    """
    color = palette.get(example.condition, "black")
    if example.stim_interval_s is not None:
        start, end = example.stim_interval_s
        ax.axvspan(
            start * scale,
            end * scale,
            ymin=0.92,
            ymax=0.98,
            zorder=5,
            color=color,
            alpha=0.9,
            label="Stimulation period",
        )
    elif mark_spontaneous:
        ax.axvline(
            example.onset_s * scale,
            ymin=0.92,
            ymax=0.98,
            color=color,
            alpha=0.9,
        )


def plot_firing_rate_overview(
    *,
    relative_rates: pd.DataFrame,
    burst_statistics: pd.DataFrame,
    pop_rate_time_h: np.ndarray,
    pop_rate_hz: np.ndarray,
    spikes_by_unit: Mapping[Any, np.ndarray],
    examples: Sequence[ExampleEvent],
    recording_duration_h: float,
    condition_order: Sequence[str] = CONDITION_ORDER,
    palette: Mapping[str, Any] = PALETTE,
    overview_metrics: Sequence[tuple[str, str]] = OVERVIEW_METRICS,
    rate_window_s: float = 600.0,
    rate_pre_s: float = 180.0,
    rate_yticks: Sequence[float] | None = None,
    rate_ylim: tuple[float, float] | None = None,
    raster_window_s: float = 10.0,
    raster_pre_s: float = 2.0,
    zoom_window_s: float = 0.1,
    zoom_pre_s: float = 0.01,
    figsize: tuple[float, float] = (10.0, 10.0),
    design_image: np.ndarray | None = None,
    patch_image: np.ndarray | None = None,
) -> tuple[plt.Figure, dict[str, Any]]:
    """Plot the multi-grid firing-rate overview of one long recording.

    Layout (5 x 12 grid):

    * Row 0: empty panel for the experimental design (left) and two burst
      statistics over recording time (right).
    * Row 1: relative firing-rate heatmap (left) and two burst statistics.
    * Row 2: population rate around three examples (minutes scale).
    * Row 3: rasters around the same examples (seconds scale).
    * Row 4: patch-clamp traces (left) and rasters around the same examples
      (milliseconds scale).

    The panels carry the letters of Fig. 2; dashed lines show which part of a
    row the row below enlarges. The experimental design (a) and the
    patch-clamp traces (f) are drawings, not data: they are shown when given
    as images.

    Args:
        relative_rates: Unit-by-sub-window matrix from
            :func:`burstcorr.rates.relative_firing_rate_matrix`.
        burst_statistics: Interval-level table from
            :func:`burstcorr.pipeline.compute_burst_statistics`.
        pop_rate_time_h: Population-rate time axis in hours.
        pop_rate_hz: Population rate per unit in Hz.
        spikes_by_unit: Spike times per unit (s); dictionary order sets the
            raster row order.
        examples: Exactly three example events (columns of rows 2-4).
        recording_duration_h: Recording duration in hours (end tick of the
            burst-statistic panels).
        condition_order: Condition keys in plot order.
        palette: Mapping from condition keys to colors.
        overview_metrics: Four ``(column, y label)`` pairs for the top-right
            panels, in reading order.
        rate_window_s: Width of the population-rate windows in seconds.
        rate_pre_s: Time shown before each example onset (rate row).
        rate_yticks: Optional fixed y ticks of the population-rate row.
        rate_ylim: Optional y limits of the population-rate row. ``None``
            uses one common range for all three panels, derived from the
            complete trace with Matplotlib's default 5 % margins.
        raster_window_s: Width of the seconds-scale raster windows.
        raster_pre_s: Time shown before each onset (seconds-scale rasters).
        zoom_window_s: Width of the milliseconds-scale raster windows.
        zoom_pre_s: Time shown before each onset (milliseconds-scale rasters).
        figsize: Figure size in inches.
        design_image: Image of panel a (experimental design), or None.
        patch_image: Image of panel f (patch-clamp traces), or None.

    Returns:
        The figure and a dictionary of axes: ``design``, ``heatmap``,
        ``metrics`` (list of four), ``rate``, ``raster_s``, and ``raster_ms``
        (lists of three each).

    Raises:
        ValueError: If not exactly three examples or four metrics are given.
    """
    if len(examples) != 3:
        raise ValueError("Exactly three example events are required.")
    if len(overview_metrics) != 4:
        raise ValueError("Exactly four overview metrics are required.")

    spike_trains = [
        np.sort(np.asarray(times, dtype=float).reshape(-1))
        for times in spikes_by_unit.values()
    ]
    n_units = len(spike_trains)
    # Leave room above the top unit for the stimulation bar (axes 0.92-0.98).
    raster_ylim = (-1, math.ceil(n_units / 0.85))
    raster_yticks = [0, n_units]

    figure = plt.figure(figsize=figsize)
    grid = figure.add_gridspec(
        nrows=5, ncols=12, height_ratios=[1.1, 1.1, 0.8, 0.8, 0.8]
    )
    left, right = slice(0, 7), slice(7, 12)
    thirds = (slice(0, 4), slice(4, 8), slice(8, 12))

    # ---- Rows 0-1: design placeholder, heatmap, burst statistics ----------
    design_ax = figure.add_subplot(grid[0, left])
    design_ax.axis("off")
    if design_image is not None:
        design_ax.imshow(design_image, interpolation="lanczos")

    top_right = grid[0, right].subgridspec(1, 2, wspace=0.4)
    middle_right = grid[1, right].subgridspec(1, 2, wspace=0.4)
    metric_axes = [
        figure.add_subplot(top_right[0, 0]),
        figure.add_subplot(top_right[0, 1]),
        figure.add_subplot(middle_right[0, 0]),
        figure.add_subplot(middle_right[0, 1]),
    ]

    heatmap_ax = figure.add_subplot(grid[1, left])
    plot_firing_rate_heatmap(
        relative_rates,
        ax=heatmap_ax,
        cbar_kws={"label": "FR (re individual baseline)"},
        rasterized=True,  # keeps vector exports small; no visual change
    )
    heatmap_ax.set_xlabel("Time (h)")
    heatmap_ax.set_ylabel("Units")
    heatmap_ax.set_yticks([])
    heatmap_ax.collections[0].colorbar.set_ticks([0, 1, 2])

    plotted = burst_statistics.loc[
        burst_statistics["condition"].isin(condition_order)
    ]
    for ax, (column, ylabel) in zip(metric_axes, overview_metrics, strict=True):
        sns.lineplot(
            data=plotted,
            x="time_h",
            y=column,
            hue="condition",
            hue_order=list(condition_order),
            palette=palette,
            estimator=None,
            errorbar=None,
            sort=True,
            legend=False,
            ax=ax,
        )
        ax.set_ylabel(ylabel)

    # ---- Row 2: population rate (minutes) ---------------------------------
    rate_axes = [figure.add_subplot(grid[2, cols]) for cols in thirds]
    time_h = np.asarray(pop_rate_time_h, dtype=float)
    rate_hz = np.asarray(pop_rate_hz, dtype=float)
    rate_width_h = rate_window_s / 3600.0
    if rate_ylim is None:
        finite = rate_hz[np.isfinite(rate_hz)]
        margin = 0.05 * (finite.max() - finite.min())
        rate_ylim = (finite.min() - margin, finite.max() + margin)
    for ax, example in zip(rate_axes, examples, strict=True):
        start_h = (example.onset_s - rate_pre_s) / 3600.0
        # One sample of padding keeps the line continuous up to the axes edge.
        lo = max(np.searchsorted(time_h, start_h) - 1, 0)
        hi = np.searchsorted(time_h, start_h + rate_width_h) + 1
        ax.plot(time_h[lo:hi], rate_hz[lo:hi], color="black", alpha=0.8)
        ax.set_ylim(*rate_ylim)
        _mark_example(ax, example, palette, scale=1 / 3600.0, mark_spontaneous=False)
        set_relative_ticks(
            ax, start_h, width=rate_width_h, x_unit="h", timescale="min",
            decimals=0, n=3,
        )
        if rate_yticks is not None:
            ax.set_yticks(list(rate_yticks))
            ax.set_yticklabels([f"{tick:g}" for tick in rate_yticks])
    rate_axes[1].set_xlabel("Time (min)", fontsize=12)
    rate_axes[0].set_ylabel("Pop. FR (Hz)", fontsize=12)

    # ---- Rows 3-4: rasters (seconds and milliseconds) ---------------------
    raster_rows = {
        "raster_s": (3, raster_window_s, raster_pre_s, 2.5, 0.5, "s", "Time (s)"),
        "raster_ms": (4, zoom_window_s, zoom_pre_s, 3.5, 0.8, "ms", "Time (ms)"),
    }
    raster_axes: dict[str, list[plt.Axes]] = {}
    # the left millisecond raster gives half its width to the patch-clamp traces
    patch_ax = figure.add_subplot(grid[4, 0:2])
    patch_ax.axis("off")
    if patch_image is not None:
        patch_ax.imshow(patch_image, interpolation="lanczos")
    columns = {"raster_s": thirds, "raster_ms": (slice(2, 4), thirds[1], thirds[2])}
    for name, (row, width, pre, size, alpha, unit, xlabel) in raster_rows.items():
        axes_row = [figure.add_subplot(grid[row, cols]) for cols in columns[name]]
        for ax, example in zip(axes_row, examples, strict=True):
            start = example.onset_s - pre
            _draw_raster(
                ax, spike_trains, start, start + width,
                markersize=size, alpha=alpha,
            )
            ax.set_ylim(*raster_ylim)
            _mark_example(ax, example, palette, scale=1.0, mark_spontaneous=False)
            set_relative_ticks(
                ax, start, width=width, x_unit="s", timescale=unit,
                decimals=0, n=3,
            )
            ax.set_yticks(raster_yticks)
            ax.set_yticklabels([str(tick) for tick in raster_yticks])
        axes_row[1].set_xlabel(xlabel, fontsize=12)
        axes_row[0].set_ylabel("Units", fontsize=12)
        raster_axes[name] = axes_row

    # ---- Common formatting ----------------------------------------------
    for ax in figure.get_axes():
        ax.tick_params(axis="both", labelsize=10)
    for ax in metric_axes:
        _set_end_ticks(ax, recording_duration_h)

    figure.tight_layout(h_pad=0.35)

    # The drawings keep the size they have in the paper: a spans 53 % of the
    # width at the top left, f 17.7 % at the bottom left.
    aspect = figsize[0] / figsize[1]
    if design_image is not None:
        height = 0.53 * design_image.shape[0] / design_image.shape[1] * aspect
        design_ax.set_position([0.0, 1.0 - height, 0.53, height])
    if patch_image is not None:
        height = 0.177 * patch_image.shape[0] / patch_image.shape[1] * aspect
        bottom = raster_axes["raster_ms"][0].get_position().y0 - 0.02
        patch_ax.set_position([0.0, bottom, 0.177, height])

    # dashed lines from the enlarged window of a row to the panel below it
    zoom = {"linestyle": (0, (3, 2)), "color": "black", "linewidth": 1.0}
    for upper, lower, (pre, width, scale) in (
        (rate_axes, raster_axes["raster_s"], (raster_pre_s, raster_window_s, 1 / 3600.0)),
        (raster_axes["raster_s"], raster_axes["raster_ms"], (zoom_pre_s, zoom_window_s, 1.0)),
    ):
        for top, bottom, example in zip(upper, lower, examples, strict=True):
            start = (example.onset_s - pre) * scale
            y_top = top.get_ylim()[0]
            left_x, right_x = bottom.get_xlim()
            y_bottom = bottom.get_ylim()[1]
            for x_top, x_bottom in ((start, left_x), (start + width * scale, right_x)):
                figure.add_artist(ConnectionPatch(
                    xyA=(x_top, y_top), coordsA=top.transData,
                    xyB=(x_bottom, y_bottom), coordsB=bottom.transData, **zoom))

    for ax, letter in ((design_ax, "a"), (heatmap_ax, "b"), (metric_axes[0], "c"),
                       (rate_axes[0], "d"), (raster_axes["raster_s"][0], "e"),
                       (patch_ax, "f"), (raster_axes["raster_ms"][0], "g")):
        if (ax is design_ax and design_image is not None) or (
                ax is patch_ax and patch_image is not None):
            continue  # the drawings bring their own letter
        panel_letter(ax, letter, dx_points=-40)

    return figure, {
        "design": design_ax,
        "heatmap": heatmap_ax,
        "metrics": metric_axes,
        "rate": rate_axes,
        "raster_s": raster_axes["raster_s"],
        "raster_ms": raster_axes["raster_ms"],
        "patch": patch_ax,
    }
