"""Burst statistics per detection interval and per condition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .config import condition_key


def _bursts_in_interval(
    burst_mask: np.ndarray,
    dt: float,
    window: tuple[float, float],
    spikes_by_unit: Mapping[Any, np.ndarray],
) -> list[dict]:
    """Quantify every burst (True run) of one interval's merged burst mask.

    Args:
        burst_mask: Merged Boolean burst mask; bin ``i`` covers
            ``[window[0] + i * dt, window[0] + (i + 1) * dt)``.
        dt: Bin width in seconds.
        window: Absolute ``(start, end)`` of the mask in seconds.
        spikes_by_unit: Absolute spike times per unit.

    Returns:
        One dictionary per burst with absolute ``start_time``/``end_time``,
        ``duration_s``, ``n_spikes`` (all units), and
        ``n_units_participating`` (units with at least one spike).
    """
    win_start = window[0]
    mask = np.asarray(burst_mask, dtype=bool).astype(np.uint8)
    diff = np.diff(mask, prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]  # exclusive

    bursts = []
    for s_idx, e_idx in zip(starts, ends):
        s_idx, e_idx = int(s_idx), int(e_idx)
        t0_abs = win_start + s_idx * dt
        t1_abs = win_start + e_idx * dt
        n_spikes = 0
        n_units = 0
        for st in spikes_by_unit.values():
            inside = (st >= t0_abs) & (st < t1_abs)
            n_spikes += np.count_nonzero(inside)
            if np.any(inside):
                n_units += 1
        bursts.append({
            "start_time": t0_abs,
            "end_time": t1_abs,
            "duration_s": (e_idx - s_idx) * dt,
            "n_spikes": n_spikes,
            "n_units_participating": n_units,
        })
    return bursts


def _window_statistics(
    bursts: list[dict],
    spikes_by_unit: Mapping[Any, np.ndarray],
    window: tuple[float, float],
) -> dict:
    """Summarize spikes inside/outside bursts and average burst properties.

    Args:
        bursts: Output of :func:`_bursts_in_interval`.
        spikes_by_unit: Absolute spike times per unit.
        window: Absolute ``(start, end)`` of the interval in seconds.

    Returns:
        Interval-level statistics (see :func:`summarize_interval_burst_statistics`).
    """
    win_start, win_end = window
    window_len = max(0.0, win_end - win_start)

    intervals = sorted(
        ((b["start_time"], b["end_time"]) for b in bursts), key=lambda x: x[0]
    )
    total_burst_time = sum(max(0.0, t1 - t0) for (t0, t1) in intervals)
    total_outside_time = max(0.0, window_len - total_burst_time)

    total_spikes_in_window = 0
    total_spikes_in_bursts = 0
    for st in spikes_by_unit.values():
        st = np.asarray(st, dtype=float)
        sw = st[(st >= win_start) & (st < win_end)]
        total_spikes_in_window += sw.size
        if intervals:
            in_burst = np.zeros(sw.size, dtype=bool)
            for (t0, t1) in intervals:
                in_burst |= (sw >= t0) & (sw < t1)
            total_spikes_in_bursts += int(in_burst.sum())

    total_spikes_outside = total_spikes_in_window - total_spikes_in_bursts

    def ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator > 0 else np.nan

    n_bursts = len(bursts)
    if n_bursts > 0:
        durations = np.array([b["duration_s"] for b in bursts], dtype=float)
        spikes_per_burst = np.array([b["n_spikes"] for b in bursts], dtype=float)
        units = np.array([b["n_units_participating"] for b in bursts], dtype=float)
        per_burst_rates = spikes_per_burst / durations
        per_burst_rates[~np.isfinite(per_burst_rates)] = np.nan
        averages = (
            np.nanmean(durations),
            np.nanmean(spikes_per_burst),
            np.nanmean(units),
            np.nanmean(per_burst_rates),
        )
    else:
        averages = (np.nan, np.nan, np.nan, np.nan)

    return {
        "n_bursts": n_bursts,
        "total_burst_time": total_burst_time,
        "total_outside_time": total_outside_time,
        "total_spikes_in_window": total_spikes_in_window,
        "pop_mfr": (
            total_spikes_in_window / window_len / len(spikes_by_unit)
            if window_len > 0 and len(spikes_by_unit) > 0 else np.nan
        ),
        "total_spikes_in_bursts": total_spikes_in_bursts,
        "total_spikes_outside": total_spikes_outside,
        "frac_spikes_in_bursts": ratio(total_spikes_in_bursts, total_spikes_in_window),
        "frac_spikes_outside": ratio(total_spikes_outside, total_spikes_in_window),
        "burst_spike_rate": ratio(total_spikes_in_bursts, total_burst_time),
        "outside_spike_rate": ratio(total_spikes_outside, total_outside_time),
        "avg_burst_duration_s": averages[0],
        "avg_spikes_per_burst": averages[1],
        "avg_units_participating": averages[2],
        "avg_burst_spike_rate": averages[3],
    }


def summarize_interval_burst_statistics(
    detection_results: Sequence[Mapping[str, Any]],
    spikes_by_unit: Mapping[Any, np.ndarray],
    burst_detect_bin_s: float,
) -> pd.DataFrame:
    """Summarize burst activity in every detection interval.

    The burst masks are the merged masks returned by
    :func:`burstcorr.detection.run_burst_detection_over_intervals`; no further
    merging happens here.

    Args:
        detection_results: Interval-level detection results.
        spikes_by_unit: Absolute spike times for every recorded unit.
        burst_detect_bin_s: Bin width of the burst masks in seconds.

    Returns:
        One row per detection interval, sorted by time, with columns

        * ``id``, ``pattern``, ``voltage``, ``condition``;
        * ``window_start``, ``window_end``, ``window_mid_s``, ``time_h``
          (detection interval and its midpoint);
        * ``n_units_total``, ``n_bursts``, ``n_bursts_per_min``;
        * ``total_burst_time``, ``total_outside_time`` (s);
        * ``total_spikes_in_window``, ``total_spikes_in_bursts``,
          ``total_spikes_outside``, ``frac_spikes_in_bursts``,
          ``frac_spikes_outside``;
        * ``pop_mfr``: spikes / window duration / number of units (Hz);
        * ``burst_spike_rate``, ``outside_spike_rate``: pooled population
          spike rates inside and outside bursts (spikes/s);
        * ``avg_burst_duration_s``, ``avg_spikes_per_burst``,
          ``avg_units_participating``, ``avg_burst_spike_rate``: means over
          the bursts of the interval.
    """
    if not detection_results:
        return pd.DataFrame()

    rows = []
    for result in detection_results:
        window = tuple(float(t) for t in result["detection_interval"])
        bursts = _bursts_in_interval(
            np.asarray(result["burst_mask"], dtype=bool),
            burst_detect_bin_s,
            window,
            spikes_by_unit,
        )
        stats = _window_statistics(bursts, spikes_by_unit, window)
        rows.append({
            "id": result["id"],
            "pattern": result["pattern"],
            "voltage": result["voltage"],
            "window_start": window[0],
            "window_end": window[1],
            "n_units_total": len(spikes_by_unit),
            "n_bursts": stats["n_bursts"],
            "total_burst_time": stats["total_burst_time"],
            "total_outside_time": stats["total_outside_time"],
            "total_spikes_in_window": stats["total_spikes_in_window"],
            "pop_mfr": stats["pop_mfr"],
            "total_spikes_in_bursts": stats["total_spikes_in_bursts"],
            "total_spikes_outside": stats["total_spikes_outside"],
            "frac_spikes_in_bursts": stats["frac_spikes_in_bursts"],
            "frac_spikes_outside": stats["frac_spikes_outside"],
            "burst_spike_rate": stats["burst_spike_rate"],
            "outside_spike_rate": stats["outside_spike_rate"],
            "avg_burst_duration_s": stats["avg_burst_duration_s"],
            "avg_spikes_per_burst": stats["avg_spikes_per_burst"],
            "avg_units_participating": stats["avg_units_participating"],
            "avg_burst_spike_rate": stats["avg_burst_spike_rate"],
        })
    summary = pd.DataFrame(rows)

    window_duration_min = (summary["window_end"] - summary["window_start"]) / 60.0
    summary["n_bursts_per_min"] = summary["n_bursts"] / window_duration_min
    summary["condition"] = [
        condition_key(pattern, voltage)
        for pattern, voltage in zip(summary["pattern"], summary["voltage"])
    ]
    summary["window_mid_s"] = 0.5 * (summary["window_start"] + summary["window_end"])
    summary["time_h"] = summary["window_mid_s"] / 3600.0

    return summary.sort_values("window_mid_s", kind="stable").reset_index(drop=True)


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Finite weighted mean, or NaN when no positive-weight value exists."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return np.nan
    return float(np.average(values[valid], weights=weights[valid]))


def summarize_burst_statistics_by_condition(
    interval_statistics: pd.DataFrame,
    *,
    condition_order: Sequence[str],
    recording_name: str,
) -> pd.DataFrame:
    """Pool interval-level burst statistics into one row per condition.

    Counts and durations are summed over the condition's detection intervals
    before rates and fractions are formed. Per-burst averages are
    reconstructed by weighting each interval's mean by its number of bursts.

    Args:
        interval_statistics: Output of
            :func:`summarize_interval_burst_statistics`.
        condition_order: Display order; conditions without intervals are
            omitted.
        recording_name: Recording label stored in the ``recording`` column.

    Returns:
        One row per condition with ``n_detection_windows``,
        ``analyzed_time_s``, ``n_bursts_total``, ``pop_mfr``,
        ``n_bursts_per_min``, ``avg_units_participating``,
        ``avg_burst_duration_s``, ``avg_spikes_per_burst``,
        ``frac_spikes_in_bursts``, ``avg_burst_spike_rate``,
        ``pooled_burst_spike_rate``, and ``pooled_outside_spike_rate``.
    """
    stats = interval_statistics.copy()
    stats["window_duration_s"] = stats["window_end"] - stats["window_start"]

    rows = []
    for condition, group in stats.groupby("condition", sort=False):
        n_bursts = int(group["n_bursts"].sum())
        analyzed_time_s = float(group["window_duration_s"].sum())
        total_spikes = float(group["total_spikes_in_window"].sum())
        burst_spikes = float(group["total_spikes_in_bursts"].sum())
        outside_spikes = float(group["total_spikes_outside"].sum())
        total_burst_time_s = float(group["total_burst_time"].sum())
        total_outside_time_s = float(group["total_outside_time"].sum())
        # Unit-seconds is the denominator of the population MFR per unit.
        total_unit_time_s = float(
            (group["window_duration_s"] * group["n_units_total"]).sum()
        )

        def ratio(numerator: float, denominator: float) -> float:
            return numerator / denominator if denominator > 0 else np.nan

        rows.append({
            "recording": recording_name,
            "condition": condition,
            "n_detection_windows": len(group),
            "analyzed_time_s": analyzed_time_s,
            "n_bursts_total": n_bursts,
            "pop_mfr": ratio(total_spikes, total_unit_time_s),
            "n_bursts_per_min": ratio(60.0 * n_bursts, analyzed_time_s),
            "avg_units_participating": _weighted_mean(
                group["avg_units_participating"], group["n_bursts"]
            ),
            "avg_burst_duration_s": ratio(total_burst_time_s, n_bursts),
            "avg_spikes_per_burst": ratio(burst_spikes, n_bursts),
            "frac_spikes_in_bursts": ratio(burst_spikes, total_spikes),
            "avg_burst_spike_rate": _weighted_mean(
                group["avg_burst_spike_rate"], group["n_bursts"]
            ),
            "pooled_burst_spike_rate": ratio(burst_spikes, total_burst_time_s),
            "pooled_outside_spike_rate": ratio(outside_spikes, total_outside_time_s),
        })

    summary = pd.DataFrame(rows)
    present = set(summary["condition"])
    order = [key for key in condition_order if key in present]
    summary["condition"] = pd.Categorical(
        summary["condition"], categories=order, ordered=True
    )
    return summary.sort_values("condition").reset_index(drop=True)


def summarize_pop_mfr_by_condition(
    burst_statistics: pd.DataFrame,
    *,
    condition_order: Sequence[str] | None = None,
    value_column: str = "pop_mfr",
) -> pd.DataFrame:
    """Summarize one interval-level metric across intervals per condition.

    Each detection interval contributes one value (unweighted), so ``mean``
    and ``std`` (sample SD, ``ddof=1``) describe the spread across
    presentations of a condition.

    Args:
        burst_statistics: Output of
            :func:`summarize_interval_burst_statistics`.
        condition_order: Optional display order of condition keys. Conditions
            not listed are appended in sorted order.
        value_column: Column to summarize; ``pop_mfr`` is the mean firing rate
            per unit (spikes / window duration / number of units).

    Returns:
        Table with ``condition``, ``mean``, ``std``, and ``count``.
    """
    summary = (
        burst_statistics.groupby("condition")[value_column]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    if condition_order is not None:
        ordered = [key for key in condition_order if key in set(summary["condition"])]
        remaining = sorted(set(summary["condition"]).difference(ordered))
        summary = (
            summary.set_index("condition")
            .loc[ordered + remaining]
            .reset_index()
        )
    return summary
