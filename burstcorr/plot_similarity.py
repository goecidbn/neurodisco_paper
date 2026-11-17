"""Plots of burst latency-rank similarity.

The figures read the precomputed tables of
:func:`burstcorr.pipeline.analyze_recording`; only the example panels of
:func:`plot_burst_order_overview` compute latencies of two display windows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm

from .config import CONDITION_ORDER
from .ranks import first_spike_latencies, latency_order, midranks
from .similarity import rank_similarity
from .style import CONDITION_LABELS, PALETTE, fixed_jitter, set_relative_ticks


def plot_precomputed_burst_rank_similarity_matrix(
    correlations: np.ndarray,
    windows: np.ndarray,
    *,
    tick_every: int = 1,
    label_mode: str = "hms",
    xlabel: str = "",
    ylabel: str = "",
    ax: plt.Axes = None,
    fig: plt.Figure = None,
    add_colorbar: bool = True,
    cbar_label: str | None = None,
):
    """Render an already computed burst-similarity matrix.

    This function performs no rank calculation, correlation calculation,
    clustering, or orientation. The supplied matrix and windows must already
    be in the desired display order.

    Args:
        correlations: Square burst-by-burst similarity matrix.
        windows: Burst windows with shape ``(n_bursts, 2)`` in the same order.
        tick_every: Label every nth burst.
        label_mode: Start-time format: ``"hms"``, ``"min"``, ``"hour"``, or
            any other value for integer indices.
        xlabel: Horizontal axis label.
        ylabel: Vertical axis label.
        ax: Optional target axes.
        fig: Optional owning figure; inferred from ``ax`` when omitted.
        add_colorbar: Add a colorbar when True.
        cbar_label: Optional colorbar label.

    Returns:
        Matplotlib image mappable, or ``None`` for an empty matrix.

    Raises:
        ValueError: If the correlation matrix and windows are incompatible.
    """
    C = np.asarray(correlations, dtype=float)
    windows = np.asarray(windows, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("correlations must be a square matrix.")
    if windows.ndim != 2 or windows.shape != (C.shape[0], 2):
        raise ValueError("windows must have shape (n_bursts, 2).")
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.54, 3.54), dpi=600)
    elif fig is None:
        fig = ax.figure

    def _fmt_hms(t):
        h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    B = C.shape[0]
    if B == 0:
        print("No windows to plot.")
        return None

    starts = windows[:, 0]
    if label_mode == "hms":
        labels = [_fmt_hms(t) for t in starts]
    elif label_mode == "min":
        labels = [f"{t/60:.2f}" for t in starts]
    elif label_mode == "hour":
        labels = [f"{t/3600:.1f}" for t in starts]
    else:
        labels = [str(i) for i in range(B)]

    C_plot = np.ma.masked_invalid(C)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")

    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    im = ax.imshow(C_plot, cmap=cmap, origin="lower", norm=norm, interpolation="nearest")
    if add_colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label, rotation=270, labelpad=15)

    ticks = np.arange(0, B, max(1, tick_every))
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels([labels[i] for i in ticks], rotation=90)
    ax.set_yticklabels([labels[i] for i in ticks])

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal")
    return im


def _metric_symbol(metric: str) -> str:
    """Return the TeX symbol of a rank-similarity metric (without ``$``)."""
    return r"\rho_s" if metric == "spearman" else r"\tau_k"


def _metric_label(metric: str) -> str:
    """Return a publication-style label for a correlation metric.

    Args:
        metric: Correlation metric name.

    Returns:
        Formatted metric label.
    """
    return f"${_metric_symbol(metric)}$"


def plot_similarity_to_reference_violin(
    burst_table: pd.DataFrame,
    *,
    condition_order: Sequence[str],
    palette: Mapping[str, Any] = PALETTE,
    tick_labels: Mapping[str, str] = CONDITION_LABELS,
    metric: str = "kendall",
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot burst-to-reference correlations across conditions.

    Args:
        burst_table: Main burst table containing condition, reference status,
            and ``similarity_to_reference``.
        condition_order: Ordered condition keys.
        palette: Mapping from condition keys to colors.
        tick_labels: Mapping from condition keys to display labels.
        metric: Correlation metric name.
        ax: Optional target axes.

    Returns:
        Figure and axes containing the violin plot.
    """
    if ax is None:
        figure, ax = plt.subplots(figsize=(3.54, 3.54), dpi=600)
    else:
        figure = ax.figure
    data = burst_table.loc[~burst_table["is_reference"]].copy()
    sns.violinplot(
        data=data,
        x="condition",
        y="similarity_to_reference",
        hue="condition",
        order=list(condition_order),
        hue_order=list(condition_order),
        palette=palette,
        legend=False,
        cut=0,
        inner="box",
        density_norm="area",
        linewidth=0.8,
        ax=ax,
    )
    ax.axhline(0, color="0.4", linewidth=0.8, linestyle="--")
    ax.set(
        xlabel="Stimulation condition",
        ylabel=f"{_metric_label(metric)} to spont. ref.",
        ylim=(-1, 1),
    )
    ax.set_xticks(range(len(condition_order)))
    ax.set_xticklabels([tick_labels[key] for key in condition_order])
    return figure, ax


def plot_first_burst_boxplot(
    first_burst_table: pd.DataFrame,
    *,
    condition_order: Sequence[str],
    palette: Mapping[str, Any] = PALETTE,
    tick_labels: Mapping[str, str] = CONDITION_LABELS,
    metric: str = "kendall",
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot first-burst correlations across stimulation conditions.

    Args:
        first_burst_table: First-burst table containing
            ``similarity_to_reference``.
        condition_order: Ordered stimulation-condition keys.
        palette: Mapping from condition keys to colors.
        tick_labels: Mapping from condition keys to display labels.
        metric: Correlation metric name.
        ax: Optional target axes.

    Returns:
        Figure and axes containing the box plot.
    """
    if ax is None:
        figure, ax = plt.subplots(figsize=(3.54, 3.54), dpi=600)
    else:
        figure = ax.figure
    sns.boxplot(
        data=first_burst_table,
        x="condition",
        y="similarity_to_reference",
        hue="condition",
        order=list(condition_order),
        hue_order=list(condition_order),
        palette=palette,
        showfliers=False,
        legend=False,
        linewidth=0.8,
        ax=ax,
    )
    with fixed_jitter():
        sns.stripplot(
            data=first_burst_table,
            x="condition",
            y="similarity_to_reference",
            hue="condition",
            order=list(condition_order),
            hue_order=list(condition_order),
            palette="dark:black",
            size=2.5,
            alpha=1,
            linewidth=0,
            ax=ax,
        )
    ax.axhline(0, color="0.4", linewidth=0.8, linestyle="--")
    ax.set(
        xlabel="Stimulation condition",
        ylabel=f"First-burst {_metric_label(metric)} to spont. ref.",
        ylim=(-1, 1),
    )
    ax.set_xticks(range(len(condition_order)))
    ax.set_xticklabels([tick_labels[key] for key in condition_order])
    return figure, ax


def plot_condition_matrix_grid(
    condition_matrices: Mapping[str, Mapping[str, Any]],
    *,
    condition_order: Sequence[str],
    tick_labels: Mapping[str, str] = CONDITION_LABELS,
    metric: str = "kendall",
) -> tuple[plt.Figure, list[plt.Axes]]:
    """Plot all precomputed condition matrices without recalculation.

    Args:
        condition_matrices: Mapping of precomputed condition matrix results.
        condition_order: Ordered condition keys.
        tick_labels: Mapping from condition keys to display labels.
        metric: Correlation metric name.

    Returns:
        Figure and list of matrix axes.
    """
    available = [key for key in condition_order if key in condition_matrices]
    spontaneous = [key for key in available if key.endswith("_nan")]
    stimulated = [key for key in available if key not in spontaneous]
    figure = plt.figure(figsize=(2 * 3.54, 3), dpi=600)
    grid = figure.add_gridspec(
        nrows=2,
        ncols=6,
        width_ratios=[0.12, 1.0, 1.0, 1.0, 1.0, 1.0],
        wspace=0.15,
        hspace=0.15,
    )
    colorbar_ax = figure.add_subplot(grid[:, 0])
    mappable = None
    used_axes: list[plt.Axes] = []

    if spontaneous:
        key = spontaneous[0]
        ax = figure.add_subplot(grid[:, 1:3])
        matrix_result = condition_matrices[key]

        mappable = plot_precomputed_burst_rank_similarity_matrix(
            matrix_result["display_correlations"],
            matrix_result["display_windows"],
            ax=ax,
            fig=figure,
            add_colorbar=False,
            xlabel="",
            ylabel="",
        )

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(tick_labels[key])
        figure.suptitle("All-to-all burst correlations ordered by distance", fontsize=12, y=1.05)
        used_axes.append(ax)

    stimulus_grid = grid[:, 3:6].subgridspec(2, 3, wspace=0.15, hspace=0.15)
    for index in range(6):
        ax = figure.add_subplot(stimulus_grid[index // 3, index % 3])
        if index >= len(stimulated):
            ax.set_visible(False)
            continue
        key = stimulated[index]
        matrix_result = condition_matrices[key]

        mappable = plot_precomputed_burst_rank_similarity_matrix(
            matrix_result["display_correlations"],
            matrix_result["display_windows"],
            ax=ax,
            fig=figure,
            add_colorbar=False,
            xlabel="",
            ylabel="",
        )

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(tick_labels[key])
        used_axes.append(ax)

    if mappable is not None:
        colorbar = figure.colorbar(mappable, cax=colorbar_ax)
        colorbar.ax.yaxis.set_ticks_position("left")
        colorbar.ax.yaxis.set_label_position("left")
        colorbar.set_ticks([-1, -0.5, 0, 0.5, 1])
        colorbar.set_label(_metric_label(metric), rotation=90, labelpad=8)
    else:
        colorbar_ax.set_visible(False)
    return figure, used_axes


def plot_ordered_raster(
    spikes_list: Sequence[np.ndarray],
    t0: float,
    t1: float,
    order: Sequence[int],
    *,
    ax: plt.Axes,
    markersize: float = 2,
    alpha: float = 0.8,
) -> plt.Axes:
    """Raster of ``[t0, t1]`` with units drawn in a given order.

    Args:
        spikes_list: Spike times (s), one array per unit.
        t0: Window start (s).
        t1: Window end (s).
        order: Unit indices; ``order[0]`` is drawn in row 0 (bottom).
        ax: Target axes.
        markersize: Tick marker size.
        alpha: Tick opacity.

    Returns:
        The axes.
    """
    for row, unit in enumerate(order):
        times = np.asarray(spikes_list[unit], dtype=float)
        visible = times[(times >= t0) & (times <= t1)]
        if visible.size:
            ax.plot(
                visible,
                np.full(visible.size, row),
                "|",
                markersize=markersize,
                alpha=alpha,
                color="k",
            )
    return ax


def plot_rank_scatter(
    latencies_a: np.ndarray,
    latencies_b: np.ndarray,
    *,
    ax: plt.Axes,
    metric: str = "kendall",
    min_overlap: int = 10,
    point_size: float = 25,
    alpha: float = 0.8,
) -> tuple[float, int]:
    """Scatter the latency ranks of the units active in two bursts.

    Ranks (midranks, 0 = earliest) are computed among the units active in
    both bursts. The similarity is the pipeline's overlap-aware rank
    similarity (:func:`burstcorr.similarity.rank_similarity`).

    Args:
        latencies_a: First-spike latency per unit in burst A (``inf`` = silent).
        latencies_b: First-spike latency per unit in burst B.
        ax: Target axes.
        metric: ``"kendall"`` or ``"spearman"``.
        min_overlap: Minimum number of shared units for a defined similarity.
        point_size: Marker size.
        alpha: Marker opacity.

    Returns:
        The similarity and the number of shared units.
    """
    latencies_a = np.asarray(latencies_a, dtype=float)
    latencies_b = np.asarray(latencies_b, dtype=float)
    shared = np.isfinite(latencies_a) & np.isfinite(latencies_b)
    similarity = rank_similarity(
        latencies_a, latencies_b, min_overlap=min_overlap, metric=metric
    )
    if shared.sum() < 2:
        return similarity, int(shared.sum())

    ranks_a = midranks(latencies_a[shared])
    ranks_b = midranks(latencies_b[shared])
    ax.scatter(ranks_a, ranks_b, s=point_size, alpha=alpha, color="k", edgecolors="none")
    rank_max = float(max(ranks_a.max(), ranks_b.max()))
    ax.plot(
        [0, rank_max], [0, rank_max],
        linestyle="--", linewidth=0.8, color="k", zorder=-1, alpha=0.7,
    )
    ax.text(
        0.05, 0.6, rf"${_metric_symbol(metric)} = {similarity:.2f}$",
        transform=ax.transAxes, ha="left", va="top", fontsize=8,
    )
    ax.set(xlabel="Latency rank (burst A)", ylabel="Latency rank (burst B)")
    return similarity, int(shared.sum())


def plot_similarity_over_time(
    burst_table: pd.DataFrame,
    *,
    condition: str = "spont_nan",
    metric: str = "kendall",
    recording_duration_h: float = 18.0,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot every burst's similarity to the reference over recording time.

    Reference bursts are excluded. Points are colored by their similarity
    (blue negative, red positive).

    Args:
        burst_table: Main burst table of :func:`burstcorr.pipeline.analyze_recording`.
        condition: Condition key to show.
        metric: ``"kendall"`` or ``"spearman"``.
        recording_duration_h: Length of the time axis in hours.
        ax: Optional target axes.

    Returns:
        Figure and axes.
    """
    if ax is None:
        figure, ax = plt.subplots(figsize=(3.54, 1.77), dpi=600)
    else:
        figure = ax.figure
    data = burst_table.loc[
        ~burst_table["is_reference"] & burst_table["condition"].eq(condition)
    ].sort_values("burst_mid")
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    ax.scatter(
        data["burst_mid"] / 3600,
        data["similarity_to_reference"],
        c=data["similarity_to_reference"],
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0),
        s=15,
        alpha=0.9,
        marker=".",
        edgecolors="none",
        linewidths=0,
    )
    ax.axhline(0, linewidth=0.5, zorder=-1, color="k", linestyle="--")
    set_relative_ticks(
        ax, 0, width=recording_duration_h, x_unit="h", timescale="h", decimals=0, n=4
    )
    ax.set(
        xlabel="Time (h)",
        ylabel=f"{_metric_label(metric)} to spont. ref.",
        ylim=(-1, 1),
    )
    return figure, ax


def plot_burst_order_overview(
    spikes_by_unit: Mapping[Any, np.ndarray],
    burst_table: pd.DataFrame,
    first_burst_table: pd.DataFrame,
    *,
    window_a: tuple[float, float],
    window_b: tuple[float, float],
    recording_duration_h: float,
    metric: str = "kendall",
    min_overlap: int = 10,
    condition_order: Sequence[str] = CONDITION_ORDER,
    spont_key: str = "spont_nan",
    palette: Mapping[str, Any] = PALETTE,
    tick_labels: Mapping[str, str] = CONDITION_LABELS,
) -> tuple[plt.Figure, dict[str, plt.Axes], dict[str, float]]:
    """Plot the burst-order overview figure (2 x 3 panels).

    Row 1: raster of example burst A with units ordered by their first-spike
    latency in A; latency ranks of A versus B with their similarity;
    similarity of every spontaneous burst to the reference over time.
    Row 2: raster of example burst B in the order of A; similarity to the
    reference per condition (violin); similarity of the first burst after
    each stimulation onset (box plot).

    Args:
        spikes_by_unit: Spike times (s) per unit; dictionary order defines
            the unit indices.
        burst_table: Main burst table of :func:`burstcorr.pipeline.analyze_recording`.
        first_burst_table: First-burst table of the same result.
        window_a: ``(start, end)`` of the example window A (s).
        window_b: ``(start, end)`` of the example window B (s).
        recording_duration_h: Length of the time axis in hours.
        metric: ``"kendall"`` or ``"spearman"``.
        min_overlap: Minimum number of shared units for a defined similarity.
        condition_order: Condition order of the violin and box plots.
        spont_key: Condition key of spontaneous activity.
        palette: Mapping from condition keys to colors.
        tick_labels: Mapping from condition keys to tick labels.

    Returns:
        Figure, axes by panel name (``raster_a``, ``rank_scatter``,
        ``similarity_over_time``, ``raster_b``, ``violin``, ``first_burst``),
        and the example statistics (``similarity``, ``n_shared_units``).
    """
    spikes_list = [
        np.sort(np.asarray(times, dtype=float).reshape(-1))
        for times in spikes_by_unit.values()
    ]
    (t0_a, t1_a), (t0_b, t1_b) = window_a, window_b
    latencies_a = first_spike_latencies(spikes_list, t0_a, t1_a)
    latencies_b = first_spike_latencies(spikes_list, t0_b, t1_b)
    order = latency_order(latencies_a)

    present = set(burst_table.loc[~burst_table["is_reference"], "condition"])
    violin_order = [key for key in condition_order if key in present]
    first_present = set(first_burst_table["condition"])
    first_order = [
        key for key in condition_order if key != spont_key and key in first_present
    ]

    width = 3.54 * 2
    column_width = width / 3.0
    height_ratios = [0.8, 0.8]
    figure = plt.figure(
        figsize=(width, sum(height_ratios) * column_width),
        dpi=600,
        constrained_layout=True,
    )
    grid = figure.add_gridspec(
        nrows=2, ncols=3, height_ratios=height_ratios, wspace=0.05, hspace=0.08
    )
    axes = {
        "raster_a": figure.add_subplot(grid[0, 0]),
        "rank_scatter": figure.add_subplot(grid[0, 1]),
        "similarity_over_time": figure.add_subplot(grid[0, 2]),
        "raster_b": figure.add_subplot(grid[1, 0]),
        "violin": figure.add_subplot(grid[1, 1]),
        "first_burst": figure.add_subplot(grid[1, 2]),
    }

    for name, (t0, t1), ylabel in (
        ("raster_a", (t0_a, t1_a), "Units\n(ordered: latency)"),
        ("raster_b", (t0_b, t1_b), "Units\n(same order as A)"),
    ):
        ax = axes[name]
        plot_ordered_raster(spikes_list, t0, t1, order, ax=ax)
        set_relative_ticks(ax, t0, width=t1 - t0, x_unit="s", timescale="ms", decimals=0, n=3)
        ax.set(xlabel="Time (ms)", ylabel=ylabel)

    similarity, n_shared = plot_rank_scatter(
        latencies_a, latencies_b,
        ax=axes["rank_scatter"], metric=metric, min_overlap=min_overlap,
    )
    plot_similarity_over_time(
        burst_table,
        condition=spont_key,
        metric=metric,
        recording_duration_h=recording_duration_h,
        ax=axes["similarity_over_time"],
    )
    plot_similarity_to_reference_violin(
        burst_table,
        condition_order=violin_order,
        palette=palette,
        tick_labels=tick_labels,
        metric=metric,
        ax=axes["violin"],
    )
    plot_first_burst_boxplot(
        first_burst_table,
        condition_order=first_order,
        palette=palette,
        tick_labels=tick_labels,
        metric=metric,
        ax=axes["first_burst"],
    )
    return figure, axes, {"similarity": similarity, "n_shared_units": n_shared}
