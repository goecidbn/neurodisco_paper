"""Firing rates: per window, relative to a unit's baseline, and population rate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import elephant
import neo
import numpy as np
import pandas as pd
import quantities as pq

from .stimuli import first_stimulation_onset, select_windows, split_windows


def unit_rates_per_window(
    spikes_by_unit: Mapping[Any, np.ndarray],
    windows: pd.DataFrame,
) -> pd.DataFrame:
    """Count every unit's spikes in every window and convert them to rates.

    Args:
        spikes_by_unit: Mapping from unit identifiers to spike times (s).
        windows: Table with ``start`` and ``end`` columns in seconds.
            Windows are half-open, ``start <= t < end``.

    Returns:
        Long table with one row per window and unit (window-major order;
        units sorted) and columns ``window``, ``unit``, ``start``, ``end``,
        ``duration_s``, ``n_spikes``, and ``rate_hz``.

    Raises:
        ValueError: If a window has non-positive duration.
    """
    starts = windows["start"].to_numpy(dtype=float)
    ends = windows["end"].to_numpy(dtype=float)
    durations = ends - starts
    if np.any(durations <= 0):
        raise ValueError("Every window needs end > start.")

    units = sorted(spikes_by_unit)
    counts = np.empty((len(units), len(starts)), dtype=np.int64)
    for row, unit in enumerate(units):
        times = np.sort(np.asarray(spikes_by_unit[unit], dtype=float).reshape(-1))
        counts[row] = (
            np.searchsorted(times, ends, side="left")
            - np.searchsorted(times, starts, side="left")
        )

    n_units, n_windows = counts.shape
    return pd.DataFrame({
        "window": np.repeat(np.arange(n_windows), n_units),
        "unit": np.tile(np.asarray(units, dtype=object), n_windows),
        "start": np.repeat(starts, n_units),
        "end": np.repeat(ends, n_units),
        "duration_s": np.repeat(durations, n_units),
        "n_spikes": counts.T.reshape(-1),
        "rate_hz": (counts / durations).T.reshape(-1),
    })


def relative_firing_rate_matrix(
    spikes_by_unit: Mapping[Any, np.ndarray],
    stim_times: pd.DataFrame,
    *,
    n_splits: int = 5,
    baseline_end_s: float | None = None,
    exclude_units: Sequence[Any] = (),
    row_order_seed: int | None = 124,
    spont_label: str = "spont",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate each unit's firing rate relative to its own baseline.

    Every stimulus-table interval (spontaneous and stimulated) is split into
    ``n_splits`` equal sub-windows. A unit's rate in a sub-window is its
    spike count divided by the sub-window duration. The unit's baseline is
    the unweighted mean of its rates over all sub-windows ending at or
    before ``baseline_end_s``. Relative rate = rate / baseline.

    Args:
        spikes_by_unit: Mapping from unit identifiers to spike times (s).
        stim_times: Raw or prepared stimulus table covering the recording.
        n_splits: Number of equal sub-windows per stimulus-table interval.
        baseline_end_s: End of the baseline period in seconds. ``None`` uses
            the onset of the first stimulation, i.e. all pre-stimulation
            spontaneous activity.
        exclude_units: Units removed from the matrix by explicit choice (for
            example units that become silent). Unknown names raise an error
            so that typos are not silently ignored.
        row_order_seed: Seed for a random but reproducible row order. ``None``
            keeps units in sorted order.
        spont_label: Pattern label identifying spontaneous intervals.

    Returns:
        A pair ``(relative_rates, unit_info)``. ``relative_rates`` has one row
        per retained unit and one column per sub-window (column labels are
        sub-window starts in seconds, sorted). ``unit_info`` has one row per
        unit with ``baseline_mfr_hz``, ``n_baseline_windows``, ``included``,
        and ``exclusion_reason``.

    Raises:
        ValueError: If ``n_splits`` is invalid, the baseline is empty, or
            ``exclude_units`` contains unknown units.
    """
    if int(n_splits) < 1:
        raise ValueError("n_splits must be at least one.")
    unknown = set(exclude_units).difference(spikes_by_unit)
    if unknown:
        raise ValueError(f"exclude_units contains unknown units: {sorted(map(str, unknown))}")

    if baseline_end_s is None:
        baseline_end_s = first_stimulation_onset(stim_times, spont_label=spont_label)

    sub_windows = split_windows(select_windows(stim_times), int(n_splits))
    rates = unit_rates_per_window(spikes_by_unit, sub_windows)

    baseline_rows = rates.loc[rates["end"] <= float(baseline_end_s)]
    if baseline_rows.empty:
        raise ValueError(
            f"No sub-window ends at or before baseline_end_s={baseline_end_s}."
        )
    baseline = baseline_rows.groupby("unit")["rate_hz"].agg(["mean", "size"])

    unit_info = pd.DataFrame(index=pd.Index(sorted(spikes_by_unit), name="unit"))
    unit_info["baseline_mfr_hz"] = baseline["mean"].reindex(unit_info.index)
    unit_info["n_baseline_windows"] = (
        baseline["size"].reindex(unit_info.index).fillna(0).astype(int)
    )
    unit_info["exclusion_reason"] = ""
    silent = ~(unit_info["baseline_mfr_hz"] > 0)
    unit_info.loc[silent, "exclusion_reason"] = "no baseline spikes"
    explicit = unit_info.index.isin(list(exclude_units))
    unit_info.loc[explicit, "exclusion_reason"] = "excluded by user"
    unit_info["included"] = unit_info["exclusion_reason"].eq("")

    rates = rates.assign(
        rate_rel=rates["rate_hz"] / rates["unit"].map(unit_info["baseline_mfr_hz"]),
        window_start_s=rates["start"],
    )
    matrix = rates.pivot_table(
        index="unit", columns="window_start_s", values="rate_rel", aggfunc="mean"
    )
    matrix = matrix.reindex(sorted(matrix.columns), axis=1)
    matrix = matrix.loc[[unit for unit in matrix.index if unit_info.at[unit, "included"]]]

    if row_order_seed is not None:
        matrix = matrix.sample(frac=1, random_state=row_order_seed)

    return matrix, unit_info.reset_index()


def population_rate(
    spikes_by_unit: Mapping[Any, np.ndarray],
    *,
    kernel_sigma_s: float = 1.0,
    edge_cut_s: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Population firing rate per unit, smoothed with a Gaussian kernel.

    All spikes are pooled and passed to
    :func:`elephant.statistics.instantaneous_rate` with a Gaussian kernel of
    width ``kernel_sigma_s``, sampled every ``kernel_sigma_s``. The rate is
    divided by the number of units.

    Args:
        spikes_by_unit: Mapping from unit identifiers to spike times (s).
        kernel_sigma_s: Kernel standard deviation and sampling period (s).
        edge_cut_s: Time removed at the beginning and end of the trace (s).

    Returns:
        Time axis in hours and the population rate per unit in Hz.
    """
    sampling = kernel_sigma_s * pq.s
    population = np.sort(np.concatenate([spikes_by_unit[unit] for unit in spikes_by_unit]))
    train = neo.core.SpikeTrain(times=population * pq.s, t_stop=max(population))
    kernel = elephant.statistics.kernels.GaussianKernel(sigma=sampling)
    rate = elephant.statistics.instantaneous_rate(
        train, sampling_period=sampling, kernel=kernel
    )

    cut = int(np.ceil(edge_cut_s / sampling.magnitude))
    keep = slice(cut, rate.shape[0] - cut)
    time_h = rate.times.magnitude.flatten()[keep] / 3600
    rate_hz = rate.magnitude.flatten()[keep] / len(spikes_by_unit)
    return time_h, rate_hz
