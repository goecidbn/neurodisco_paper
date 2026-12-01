"""Population-burst detection.

1. A unit-specific ISI threshold is estimated in one part of each interval.
2. Runs of at least ``min_spikes`` spikes with shorter ISIs are that unit's
   burstlet spikes.
3. A time bin belongs to a population burst when at least two units have
   burstlet spikes in it.
4. Burst sections separated by a quiet gap shorter than ``min_quiet_bins``
   are merged (the only merging rule of the pipeline).
5. Burst onsets are converted into fixed-length analysis windows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .stimuli import slice_interval


def calculate_burstlet_thresholds(
    spikes_by_unit: dict[Any, np.ndarray],
    interval: tuple[float, float],
    *,
    threshold_isi_fraction: float = 0.25,
    max_threshold_s: float = 0.1,
    min_isis: int = 2,
) -> dict[Any, float]:
    """Calculate one burstlet ISI threshold per unit.

    Args:
        spikes_by_unit: Mapping from unit identifiers to sorted spike times.
        interval: ISI-estimation interval as ``(start, end)`` in seconds.
        threshold_isi_fraction: Fraction of the mean ISI used as threshold.
        max_threshold_s: Maximum permitted threshold in seconds.
        min_isis: Minimum number of ISIs needed for estimation.

    Returns:
        Mapping from unit identifiers to threshold values in seconds. Units
        with insufficient ISIs receive ``np.nan``.
    """
    start, end = interval
    thresholds: dict[Any, float] = {}

    for unit, spike_times in spikes_by_unit.items():
        values = np.asarray(spike_times, dtype=float)
        left = np.searchsorted(values, start, side="left")
        right = np.searchsorted(values, end, side="left")
        interval_spikes = values[left:right]
        isi = np.diff(interval_spikes)

        if isi.size < min_isis:
            thresholds[unit] = np.nan
            continue

        thresholds[unit] = min(
            threshold_isi_fraction * float(np.mean(isi)),
            max_threshold_s,
        )

    return thresholds


def _identify_burstlets_with_threshold(
    spike_times: np.ndarray,
    threshold_isi_s: float,
    *,
    min_spikes: int = 4,
) -> np.ndarray:
    """Identify burstlet spikes using a precomputed ISI threshold.

    Args:
        spike_times: Sorted spike times in the burst-detection subwindow.
        threshold_isi_s: Fixed ISI threshold obtained from the corresponding
            ISI-estimation subwindow.
        min_spikes: Minimum number of consecutive spikes in a burstlet.

    Returns:
        Spike times belonging to qualifying burstlets.
    """
    spike_times = np.asarray(spike_times, dtype=float)
    if spike_times.size < min_spikes or not np.isfinite(threshold_isi_s):
        return np.empty(0, dtype=float)

    short_isi = np.diff(spike_times) < threshold_isi_s
    padded = np.r_[False, short_isi, False].astype(np.int8)
    changes = np.diff(padded)
    run_starts = np.flatnonzero(changes == 1)
    run_ends = np.flatnonzero(changes == -1)
    selected_spikes = np.zeros(spike_times.size, dtype=bool)

    for start, end in zip(run_starts, run_ends):
        if end - start >= min_spikes - 1:
            selected_spikes[start : end + 1] = True

    return spike_times[selected_spikes]


def _bin_channel_spikes(burstlet_data: dict, delta_t: float) -> np.ndarray:
    """Count each channel's spikes in consecutive bins of one interval.

    Args:
        burstlet_data: Dictionary with an ``interval`` tuple and a
            ``spike_times`` mapping from channel identifiers to spike times.
        delta_t: Width of each time bin in seconds.

    Returns:
        Integer array of shape ``(n_channels, n_bins)``.
    """
    interval = burstlet_data["interval"]
    spike_times = burstlet_data["spike_times"]
    time_bins = np.arange(interval[0], interval[1] + delta_t, delta_t)

    channel_activity = np.zeros(
        (len(spike_times), len(time_bins) - 1),
        dtype=int,
    )
    for index, times in enumerate(spike_times.values()):
        channel_activity[index, :] = np.histogram(times, bins=time_bins)[0]
    return channel_activity


def burst_from_burstlets(
    burstlet_data: dict,
    delta_t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect population bursts from channel-level burstlet spike times.

    A time bin is classified as a population burst when at least two channels
    contain one or more burstlet spikes in that bin. Population burst activity
    is the total number of burstlet spikes across channels in the retained
    bins and zero outside those bins.

    Args:
        burstlet_data: Dictionary containing an ``interval`` tuple and a
            ``spike_times`` mapping with one burstlet spike-time array per
            channel.
        delta_t: Width of each time bin in seconds.

    Returns:
        A tuple containing the Boolean population burst mask and the summed
        burstlet-spike activity for every time bin.
    """
    channel_activity = _bin_channel_spikes(burstlet_data, delta_t)
    burstlet_state = (channel_activity > 0).astype(bool)
    burst_mask = np.sum(burstlet_state, axis=0) > 1

    channel_activity[:, ~burst_mask] = 0
    burst_activity = np.sum(channel_activity, axis=0)

    return burst_mask, burst_activity


def merge_bursts_by_quiet_gap(
    burst_mask: np.ndarray,
    min_quiet_bins: int = 1,
) -> np.ndarray:
    """Merge burst sections separated by a short internal quiet gap.

    A False run lying between two True runs is filled when its length is
    smaller than ``min_quiet_bins``. Leading and trailing False runs are not
    modified. Consequently, ``min_quiet_bins`` is the minimum quiet duration
    required to keep two burst sections separate.

    Args:
        burst_mask: One-dimensional boolean or binary burst mask.
        min_quiet_bins: Minimum number of consecutive quiet bins required to
            separate adjacent bursts. Values of zero or one leave the mask
            unchanged.

    Returns:
        A boolean copy of the mask with short internal gaps filled.

    Raises:
        ValueError: If the mask is not one-dimensional or
            ``min_quiet_bins`` is negative.
    """
    mask = np.asarray(burst_mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("burst_mask must be one-dimensional.")
    if min_quiet_bins < 0:
        raise ValueError("min_quiet_bins must be non-negative.")

    merged = mask.copy()
    if merged.size == 0 or min_quiet_bins <= 1:
        return merged

    quiet = ~merged
    changes = np.diff(np.r_[False, quiet, False].astype(np.int8))
    quiet_starts = np.flatnonzero(changes == 1)
    quiet_ends = np.flatnonzero(changes == -1)

    for start, end in zip(quiet_starts, quiet_ends):
        is_internal = start > 0 and end < merged.size
        if is_internal and end - start < min_quiet_bins:
            merged[start:end] = True

    return merged


def run_burst_detection_over_intervals(
    intervals_df: pd.DataFrame,
    spikes: dict[Any, np.ndarray],
    delta_t: float,
    *,
    min_quiet_bins: int,
    isi_slice_kwargs: dict | None = None,
    burst_slice_kwargs: dict | None = None,
    threshold_isi_fraction: float = 0.25,
    max_threshold_s: float = 0.1,
    min_isis_for_threshold: int = 2,
    min_spikes: int = 4,
) -> list[dict]:
    """Detect population bursts in every interval of a table.

    Each row is a parent interval. Unit-specific burstlet thresholds are
    estimated from its ISI subwindow and then applied to its burst-detection
    subwindow, even when the latter is broader. Burst sections separated by
    fewer than ``min_quiet_bins`` quiet bins are merged.

    Args:
        intervals_df: Parent intervals containing ``start`` and ``end``;
            optional ``wid``, ``pattern``, ``voltage``, and ``filename``
            columns are passed through.
        spikes: Mapping from unit identifiers to spike times in seconds.
        delta_t: Population burst-detection bin size in seconds.
        min_quiet_bins: Minimum number of quiet bins that keeps two burst
            sections separate (``AnalysisConfig.min_quiet_bins``). Values of
            zero or one disable merging.
        isi_slice_kwargs: Slicing arguments for ISI estimation.
        burst_slice_kwargs: Slicing arguments for burst detection.
        threshold_isi_fraction: Fraction of mean ISI used as threshold.
        max_threshold_s: Maximum burstlet threshold in seconds.
        min_isis_for_threshold: Minimum ISIs required for a threshold.
        min_spikes: Minimum spikes required in a burstlet.

    Returns:
        One dictionary per parent interval with ``id``, ``interval``,
        ``isi_interval``, ``detection_interval``, metadata, per-unit
        ``burstlet_thresholds``, ``burstlet_data`` (burstlet spike times
        relative to the detection start), the merged Boolean ``burst_mask``
        (one value per bin from the detection start), and ``burst_activity``
        (burstlet spikes per bin before merging).
    """
    required_cols = {"start", "end"}
    missing = required_cols - set(intervals_df.columns)
    if missing:
        raise ValueError(f"intervals_df missing required columns: {missing}")

    sorted_spikes = {}
    for unit in spikes:
        values = np.asarray(spikes[unit], dtype=float).reshape(-1)
        sorted_spikes[unit] = np.sort(values[np.isfinite(values)])

    results = []

    for row in intervals_df.itertuples(index=True):
        start = float(row.start)
        end = float(row.end)
        wid = getattr(row, "wid", None)
        row_id = wid if wid is not None else row.Index

        isi_interval = slice_interval(start, end, isi_slice_kwargs)
        detection_interval = slice_interval(start, end, burst_slice_kwargs)
        thresholds = calculate_burstlet_thresholds(
            sorted_spikes,
            isi_interval,
            threshold_isi_fraction=threshold_isi_fraction,
            max_threshold_s=max_threshold_s,
            min_isis=min_isis_for_threshold,
        )

        detection_start, detection_end = detection_interval
        burstlet_spikes: dict[Any, np.ndarray] = {}
        for unit, spike_times in sorted_spikes.items():
            left = np.searchsorted(spike_times, detection_start, side="left")
            right = np.searchsorted(spike_times, detection_end, side="left")
            burstlet_spikes[unit] = _identify_burstlets_with_threshold(
                spike_times[left:right] - detection_start,
                thresholds[unit],
                min_spikes=min_spikes,
            )

        burstlet_data = {
            "interval": (0.0, detection_end - detection_start),
            "spike_times": burstlet_spikes,
        }
        burst_mask, burst_activity = burst_from_burstlets(burstlet_data, delta_t)

        results.append({
            "id": row_id,
            "interval": (start, end),
            "isi_interval": isi_interval,
            "detection_interval": detection_interval,
            "pattern": getattr(row, "pattern", None),
            "voltage": getattr(row, "voltage", None),
            "filename": getattr(row, "filename", None),
            "burstlet_thresholds": thresholds,
            "burstlet_data": burstlet_data,
            "burst_mask": merge_bursts_by_quiet_gap(
                burst_mask, min_quiet_bins=min_quiet_bins
            ),
            "burst_activity": burst_activity,
        })

    return results


def rising_edges(mask: np.ndarray) -> np.ndarray:
    """Return burst onsets of a (merged) burst mask.

    Args:
        mask: One-dimensional boolean or binary burst mask.

    Returns:
        Integer indices at which the mask changes from False to True. A burst
        starting in the first bin has onset index zero.
    """
    merged = np.asarray(mask, dtype=bool)
    previous = np.r_[False, merged[:-1]]
    return np.flatnonzero(merged & ~previous)


def windows_from_burst_mask(
    burst_mask: np.ndarray,
    *,
    burst_detect_bin_s: float,
    burst_onset_preroll: float,
    window_size_s: float,
    clamp: bool = True,
    t0_offset_s: float = 0.0,
    valid_duration_s: float | None = None,
) -> np.ndarray:
    """Convert a binary burst mask into fixed-length burst windows.

    The mask is a 1D array of length B_mask, where each entry marks whether a
    population burst is active in that time bin. Onsets are the rising edges
    of the mask, which has already been merged during detection.

    For each detected onset at bin index b, a burst window is created with:
    - onset bin time: t_onset = b * burst_detect_bin_s
    - window start:   t_start = t_onset - burst_onset_preroll
    - window end:     t_end   = t_start + window_size_s

    All window times are then shifted by ``t0_offset_s`` to move from a
    mask-relative time axis to an absolute time axis.

    Args:
        burst_mask (np.ndarray):
            1D boolean or binary array of shape (B_mask,), where B_mask is the
            number of time bins used for burst detection. True indicates burst.
        burst_detect_bin_s (float, optional):
            Duration of one burst-detection bin in seconds (Δt_det).
        burst_onset_preroll (float, optional):
            Time in seconds to subtract from the onset bin time, so that each
            window starts slightly before the first detected burst bin.
        window_size_s (float, optional):
            Fixed duration of each burst window in seconds.
        clamp (bool, optional):
            If True, clamp window start times so they stay within the valid
            range [0, T_total - window_size_s], where
            T_total = B_mask * burst_detect_bin_s.
        t0_offset_s (float, optional):
            Time offset in seconds added to all window boundaries to convert
            from mask-relative time (starting at 0) to an absolute time axis.
        valid_duration_s: Optional true duration represented by the mask. This
            is useful when histogram construction rounds its final bin beyond
            the requested interval. If provided, windows are constrained to
            the smaller of this duration and the nominal mask duration.

    Returns:
        np.ndarray:
            Array of shape (B, 2), where B is the number of valid burst
            windows. Each row is [t_start, t_end] in seconds. If no valid
            windows are found, returns an array of shape (0, 2).
    """
    nominal_duration = burst_mask.size * burst_detect_bin_s
    if valid_duration_s is None:
        T_total = nominal_duration
    else:
        if valid_duration_s < 0:
            raise ValueError("valid_duration_s must be non-negative.")
        T_total = min(nominal_duration, float(valid_duration_s))
    starts_idx = rising_edges(burst_mask)

    t0s_rel = starts_idx * burst_detect_bin_s - burst_onset_preroll
    if clamp:
        t0s_rel = np.clip(t0s_rel, 0.0, max(0.0, T_total - window_size_s))
    t1s_rel = t0s_rel + window_size_s

    keep = (t0s_rel >= 0) & (t1s_rel <= T_total)
    if not np.any(keep):
        return np.empty((0, 2), dtype=float)

    # convert to absolute time
    t0s_abs = t0s_rel[keep] + t0_offset_s
    t1s_abs = t1s_rel[keep] + t0_offset_s
    return np.stack([t0s_abs, t1s_abs], axis=1)


def burst_windows_from_detection_results(
    detection_results: list[dict],
    *,
    burst_detect_bin_s: float,
    burst_onset_preroll: float,
    window_size_s: float,
) -> pd.DataFrame:
    """Convert interval-level burst masks to complete absolute burst windows.

    Args:
        detection_results: Output of
            ``run_burst_detection_over_intervals``. Each result must contain
            ``burst_mask`` and ``detection_interval``.
        burst_detect_bin_s: Duration of one burst-mask bin in seconds.
        burst_onset_preroll: Time placed before the detected onset.
        window_size_s: Fixed duration of every returned burst window.

    Returns:
        Long-format table with one complete absolute burst window per row plus
        parent interval and condition metadata.
    """
    rows: list[dict[str, Any]] = []

    for result in detection_results:
        detection_start, detection_end = result["detection_interval"]
        windows = windows_from_burst_mask(
            np.asarray(result["burst_mask"], dtype=bool),
            burst_detect_bin_s=burst_detect_bin_s,
            burst_onset_preroll=burst_onset_preroll,
            window_size_s=window_size_s,
            t0_offset_s=float(detection_start),
            valid_duration_s=float(detection_end - detection_start),
        )

        parent_start, parent_end = result["interval"]
        for burst_index, (start, end) in enumerate(windows):
            rows.append(
                {
                    "parent_id": result["id"],
                    "parent_start": float(parent_start),
                    "parent_end": float(parent_end),
                    "detection_start": float(detection_start),
                    "detection_end": float(detection_end),
                    "pattern": result.get("pattern"),
                    "voltage": result.get("voltage"),
                    "filename": result.get("filename"),
                    "burst_index": burst_index,
                    "burst_start": float(start),
                    "burst_onset": float(start + burst_onset_preroll),
                    "burst_end": float(end),
                }
            )

    columns = [
        "parent_id",
        "parent_start",
        "parent_end",
        "detection_start",
        "detection_end",
        "pattern",
        "voltage",
        "filename",
        "burst_index",
        "burst_start",
        "burst_onset",
        "burst_end",
    ]
    return pd.DataFrame(rows, columns=columns)


def first_burst_per_interval(burst_windows: pd.DataFrame) -> pd.DataFrame:
    """Select the earliest detected burst from each parent interval.

    Args:
        burst_windows: Table returned by
            :func:`burst_windows_from_detection_results`.

    Returns:
        A chronological table containing at most one complete burst window per
        parent interval.
    """
    if burst_windows.empty:
        return burst_windows.copy()

    ordered = burst_windows.sort_values(
        ["parent_start", "burst_onset"], kind="stable"
    )
    return (
        ordered.drop_duplicates("parent_id", keep="first")
        .sort_values("burst_onset", kind="stable")
        .reset_index(drop=True)
    )
