"""Recording-level analysis: burst detection, burst statistics, latency
ranks, similarity to the spontaneous reference, within-condition all-to-all
similarity, and first bursts after stimulation onset."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .burst_stats import summarize_interval_burst_statistics
from .config import CONDITIONS, AnalysisConfig, condition_key
from .detection import (
    burst_windows_from_detection_results,
    first_burst_per_interval,
    run_burst_detection_over_intervals,
)
from .ranks import (
    build_burst_rank_matrices,
    consensus_reference_ranks,
    flip_reference_ranks,
)
from .similarity import compute_ordered_burst_similarity, rank_similarity
from .stimuli import (
    prepare_stimulus_table,
    select_spontaneous_windows,
    select_windows,
)


def _sorted_spikes(
    spikes_by_unit: Mapping[Any, np.ndarray],
    units: Sequence[Any] | None = None,
) -> tuple[list[Any], dict[Any, np.ndarray]]:
    """Return finite, sorted spike arrays in a stable unit order.

    Args:
        spikes_by_unit: Mapping from unit identifiers to spike-time arrays.
        units: Optional explicit unit order.

    Returns:
        The unit order and a dictionary containing sorted finite spike times.
    """
    unit_order = list(units) if units is not None else sorted(spikes_by_unit)
    sorted_values: dict[Any, np.ndarray] = {}
    for unit in unit_order:
        values = np.asarray(spikes_by_unit.get(unit, []), dtype=float).reshape(-1)
        sorted_values[unit] = np.sort(values[np.isfinite(values)])
    return unit_order, sorted_values


def _run_detection(
    intervals: pd.DataFrame,
    sorted_spikes_by_unit: Mapping[Any, np.ndarray],
    config: AnalysisConfig,
    *,
    isi_slice_kwargs: Mapping[str, Any] | None,
    burst_slice_kwargs: Mapping[str, Any] | None,
) -> list[dict]:
    """Run interval-specific burst detection with shared configuration.

    Args:
        intervals: Parent interval table.
        sorted_spikes_by_unit: Finite sorted spikes per unit.
        config: Analysis configuration.
        isi_slice_kwargs: Slice used for mean-ISI estimation.
        burst_slice_kwargs: Slice used for burst detection.

    Returns:
        Interval-level burst-detection results.
    """
    if intervals.empty:
        return []
    return run_burst_detection_over_intervals(
        intervals,
        dict(sorted_spikes_by_unit),
        config.burst_detect_bin_s,
        min_quiet_bins=config.min_quiet_bins,
        isi_slice_kwargs=(
            None if isi_slice_kwargs is None
            else dict(isi_slice_kwargs)
        ),
        burst_slice_kwargs=(
            None if burst_slice_kwargs is None
            else dict(burst_slice_kwargs)
        ),
        threshold_isi_fraction=config.threshold_isi_fraction,
        max_threshold_s=config.max_threshold_s,
        min_isis_for_threshold=config.min_isis_for_threshold,
        min_spikes=config.min_spikes_per_burstlet,
    )


def _windows_from_results(
    detection_results: list[dict],
    config: AnalysisConfig,
) -> pd.DataFrame:
    """Convert detection results into fixed absolute burst windows.

    Args:
        detection_results: Interval-level burst-detection results.
        config: Analysis configuration.

    Returns:
        Burst-window table with one row per detected population burst.
    """
    return burst_windows_from_detection_results(
        detection_results,
        burst_detect_bin_s=config.burst_detect_bin_s,
        burst_onset_preroll=config.burst_onset_preroll_s,
        window_size_s=config.burst_window_s,
    )


def select_reference_intervals(
    spontaneous_selection: pd.DataFrame,
    n_intervals: int,
) -> pd.DataFrame:
    """Select the spontaneous intervals whose bursts form the reference.

    Args:
        spontaneous_selection: Output of
            :func:`burstcorr.stimuli.select_spontaneous_windows`.
        n_intervals: Number of initial spontaneous intervals to use.

    Returns:
        The first ``n_intervals`` spontaneous intervals in chronological
        order.

    Raises:
        ValueError: If there are fewer spontaneous intervals, or a selected
            interval does not lie before the first stimulation.
    """
    ordered = spontaneous_selection.sort_values("original_start", kind="stable")
    if len(ordered) < n_intervals:
        raise ValueError(
            f"Only {len(ordered)} spontaneous intervals; {n_intervals} requested "
            "for the reference."
        )
    selected = ordered.iloc[:n_intervals].reset_index(drop=True)
    if not selected["spontaneous_phase"].eq("pre_stimulation").all():
        raise ValueError(
            "Reference intervals must lie before the first stimulation."
        )
    return selected


def _detect_main_windows(
    stim_times: pd.DataFrame,
    sorted_spikes_by_unit: Mapping[Any, np.ndarray],
    conditions: Sequence[tuple[Any, Any]],
    config: AnalysisConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Detect all main-analysis bursts exactly once.

    Args:
        stim_times: Prepared stimulus table.
        sorted_spikes_by_unit: Finite sorted spikes per unit.
        conditions: Ordered pattern-voltage condition pairs; defaults to
            :data:`burstcorr.config.CONDITIONS`.
        config: Analysis configuration.

    Returns:
        The spontaneous interval selection, one combined burst-window table, and detection results.
    """
    spontaneous = select_spontaneous_windows(
        stim_times,
        middle_slice_kwargs=dict(config.main_burst_slice_kwargs),
        spont_label=config.spont_label,
    )
    window_tables: list[pd.DataFrame] = []
    all_detection_results: list[dict] = []

    for pattern, voltage in conditions:
        key = condition_key(pattern, voltage)
        if str(pattern).strip().casefold() == config.spont_label.casefold():
            parent_rows = spontaneous.copy()
            parent_rows["start"] = parent_rows["original_start"]
            parent_rows["end"] = parent_rows["original_end"]

            outside = parent_rows.loc[
                parent_rows["selection_type"] != "middle_slice"
            ]
            middle = parent_rows.loc[
                parent_rows["selection_type"] == "middle_slice"
            ]
            detection_results = _run_detection(
                outside,
                sorted_spikes_by_unit,
                config,
                isi_slice_kwargs=None,
                burst_slice_kwargs=None,
            )
            detection_results.extend(
                _run_detection(
                    middle,
                    sorted_spikes_by_unit,
                    config,
                    isi_slice_kwargs=config.main_isi_slice_kwargs,
                    burst_slice_kwargs=config.main_burst_slice_kwargs,
                )
            )
            phase_lookup = parent_rows.set_index("wid")[
                "spontaneous_phase"
            ].to_dict()
            windows = _windows_from_results(detection_results, config)
            windows["spontaneous_phase"] = windows["parent_id"].map(phase_lookup)
        else:
            parent_rows = select_windows(
                stim_times,
                pattern=pattern,
                voltage=voltage,
                include_effective_cols=False,
            )
            detection_results = _run_detection(
                parent_rows,
                sorted_spikes_by_unit,
                config,
                isi_slice_kwargs=config.main_isi_slice_kwargs,
                burst_slice_kwargs=config.main_burst_slice_kwargs,
            )
            windows = _windows_from_results(detection_results, config)
            windows["spontaneous_phase"] = "stimulation"

        all_detection_results.extend(detection_results)
        
        if windows.empty:
            continue
        windows["condition"] = key
        window_tables.append(windows)

    if not window_tables:
        raise RuntimeError("No main-analysis bursts were detected.")

    combined = pd.concat(window_tables, ignore_index=True)
    combined = combined.sort_values("burst_start", kind="stable").reset_index(
        drop=True
    )
    combined["burst_id"] = np.arange(len(combined), dtype=int)
    combined["burst_column"] = np.arange(len(combined), dtype=int)
    return spontaneous, combined, all_detection_results


def compute_burst_statistics(
    stim_times: pd.DataFrame,
    spikes_by_unit: Mapping[Any, np.ndarray],
    conditions: Sequence[tuple[Any, Any]] = CONDITIONS,
    *,
    config: AnalysisConfig | None = None,
) -> pd.DataFrame:
    """Detect main-analysis bursts and summarize them per detection interval.

    This runs only the burst-detection stage of :func:`analyze_recording`
    (interval selection, burstlet thresholds, population mask, and quiet-gap
    merging) and skips latency ranking and all similarity calculations. The
    returned table is therefore identical to
    ``analyze_recording(...)["burst_statistics_table"]`` for the same inputs
    and configuration.

    Args:
        stim_times: Raw stimulus CSV table.
        spikes_by_unit: Mapping from units to spike times in seconds.
        conditions: Ordered pattern-voltage condition pairs; defaults to
            :data:`burstcorr.config.CONDITIONS`.
        config: Optional analysis configuration. Only the burst-detection
            parameters and the main slice settings are used.

    Returns:
        One row per main detection interval, as returned by
        :func:`burstcorr.burst_stats.summarize_interval_burst_statistics`.
    """
    active_config = config or AnalysisConfig()
    prepared_stimuli = prepare_stimulus_table(
        stim_times,
        spont_label=active_config.spont_label,
    )
    _, sorted_values = _sorted_spikes(spikes_by_unit)
    _, _, detection_results = _detect_main_windows(
        prepared_stimuli,
        sorted_values,
        conditions,
        active_config,
    )
    return summarize_interval_burst_statistics(
        detection_results,
        sorted_values,
        active_config.burst_detect_bin_s,
    )


def _similarity_to_reference(
    ranks: np.ndarray,
    reference_ranks: np.ndarray,
    *,
    min_overlap: int,
    metric: str,
) -> np.ndarray:
    """Calculate similarity to a reference for every rank-matrix column.

    Args:
        ranks: Rank matrix with shape ``(n_units, n_bursts)``.
        reference_ranks: Reference rank vector aligned with the unit axis.
        min_overlap: Minimum number of shared finite unit ranks.
        metric: Similarity metric, either ``"spearman"`` or ``"kendall"``.

    Returns:
        One similarity value per burst.
    """
    return np.asarray(
        [
            rank_similarity(
                ranks[:, column],
                reference_ranks,
                min_overlap=min_overlap,
                metric=metric,
            )
            for column in range(ranks.shape[1])
        ],
        dtype=float,
    )


def compute_condition_matrices(
    burst_table: pd.DataFrame,
    ranks: np.ndarray,
    reference_ranks: np.ndarray,
    condition_order: Sequence[str],
    config: AnalysisConfig,
) -> dict[str, dict]:
    """Calculate and cluster one final all-to-all matrix per condition.

    Correlations are calculated only after reference bursts have been excluded.
    Chronological arrays and display-ordered arrays are both retained.

    Args:
        burst_table: Main burst table containing ``condition`` and
            ``is_reference`` columns.
        ranks: Rank matrix aligned with ``burst_table`` rows.
        reference_ranks: Unflipped consensus reference ranks.
        condition_order: Requested order of condition keys.
        config: Analysis configuration.

    Returns:
        Mapping from condition keys to precomputed matrices, overlaps,
        chronological times, and cluster display order.
    """
    flipped_reference = flip_reference_ranks(reference_ranks)
    matrices: dict[str, dict] = {}

    for key in condition_order:
        select = (
            (burst_table["condition"].to_numpy() == key)
            & ~burst_table["is_reference"].to_numpy(dtype=bool)
        )
        columns = burst_table.loc[select, "burst_column"].to_numpy(dtype=int)
        if columns.size == 0:
            continue

        condition_ranks = ranks[:, columns]
        condition_rows = burst_table.loc[select].reset_index(drop=True)
        chronological_windows = condition_rows[
            ["burst_start", "burst_end"]
        ].to_numpy(float)
        ordered = compute_ordered_burst_similarity(
            condition_ranks,
            chronological_windows,
            min_overlap=config.min_overlap,
            metric=config.metric,
            cluster=True,
            cluster_method=config.cluster_method,
            optimal_ordering=config.cluster_optimal_ordering,
            nan_mode=config.cluster_nan_mode,
            nan_distance=config.cluster_nan_distance,
            orientation_reference_ranks=flipped_reference,
            orientation_min_overlap=config.min_overlap,
        )
        matrices[key] = {
            "condition": key,
            "burst_columns": columns,
            "burst_ids": condition_rows["burst_id"].to_numpy(dtype=int),
            "windows": ordered["windows"],
            "correlations": ordered["correlations"],
            "overlap": ordered["overlap"],
            "cluster_order": ordered["order"],
            "display_windows": ordered["display_windows"],
            "display_correlations": ordered["display_correlations"],
            "display_overlap": ordered["display_overlap"],
        }

    return matrices


def build_pairwise_correlation_table(
    condition_matrices: Mapping[str, Mapping[str, Any]],
    *,
    recording_name: str,
    min_overlap: int,
) -> pd.DataFrame:
    """Convert precomputed condition matrices into unique burst-pair rows.

    Args:
        condition_matrices: Output of :func:`compute_condition_matrices`.
        recording_name: Recording identifier stored as metadata.
        min_overlap: Minimum shared-unit count retained in the table.

    Returns:
        Table containing each finite upper-triangle burst pair exactly once,
        including correlation, overlap, and temporal separation.
    """
    tables: list[pd.DataFrame] = []
    for key, result in condition_matrices.items():
        correlations = np.asarray(result["correlations"], dtype=float)
        overlap = np.asarray(result["overlap"], dtype=int)
        windows = np.asarray(result["windows"], dtype=float)
        burst_ids = np.asarray(result["burst_ids"], dtype=int)
        if correlations.shape[0] < 2:
            continue

        first, second = np.triu_indices(correlations.shape[0], k=1)
        mid_times = windows.mean(axis=1)
        valid = (
            np.isfinite(correlations[first, second])
            & (overlap[first, second] >= min_overlap)
        )
        if not np.any(valid):
            continue

        first = first[valid]
        second = second[valid]
        tables.append(
            pd.DataFrame(
                {
                    "recording": recording_name,
                    "condition": key,
                    "burst_i": burst_ids[first],
                    "burst_j": burst_ids[second],
                    "similarity": correlations[first, second],
                    "overlap": overlap[first, second],
                    "time_i_s": mid_times[first],
                    "time_j_s": mid_times[second],
                    "delta_t_s": np.abs(mid_times[second] - mid_times[first]),
                    "pair_mid_time_s": 0.5
                    * (mid_times[first] + mid_times[second]),
                }
            )
        )

    columns = [
        "recording",
        "condition",
        "burst_i",
        "burst_j",
        "similarity",
        "overlap",
        "time_i_s",
        "time_j_s",
        "delta_t_s",
        "pair_mid_time_s",
    ]
    if not tables:
        return pd.DataFrame(columns=columns)
    return pd.concat(tables, ignore_index=True)[columns]


def _detect_first_bursts(
    stim_times: pd.DataFrame,
    sorted_spikes_by_unit: Mapping[Any, np.ndarray],
    conditions: Sequence[tuple[Any, Any]],
    reference_ranks: np.ndarray,
    units: Sequence[Any],
    config: AnalysisConfig,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Detect and rank only the first burst of each stimulation interval.

    Args:
        stim_times: Prepared stimulus table.
        sorted_spikes_by_unit: Finite sorted spikes per unit.
        conditions: Ordered pattern-voltage condition pairs; defaults to
            :data:`burstcorr.config.CONDITIONS`.
        reference_ranks: Consensus reference aligned with ``units``.
        units: Stable unit order.
        config: Analysis configuration.

    Returns:
        First-burst table plus its latency and rank matrices. No all-to-all
        matrix is calculated.
    """
    tables: list[pd.DataFrame] = []
    for pattern, voltage in conditions:
        if str(pattern).strip().casefold() == config.spont_label.casefold():
            continue
        parents = select_windows(
            stim_times,
            pattern=pattern,
            voltage=voltage,
            include_effective_cols=False,
        )
        detection_results = _run_detection(
            parents,
            sorted_spikes_by_unit,
            config,
            isi_slice_kwargs=config.onset_isi_slice_kwargs,
            burst_slice_kwargs=config.onset_burst_slice_kwargs,
        )
        windows = first_burst_per_interval(
            _windows_from_results(detection_results, config)
        )
        if windows.empty:
            continue
        windows["condition"] = condition_key(pattern, voltage)
        tables.append(windows)

    if not tables:
        empty_table = pd.DataFrame(
            columns=[
                "condition",
                "burst_start",
                "burst_end",
                "similarity_to_reference",
            ]
        )
        return empty_table, np.empty((len(units), 0)), np.empty((len(units), 0))

    first_table = pd.concat(tables, ignore_index=True).sort_values(
        "burst_start", kind="stable"
    ).reset_index(drop=True)
    first_table["first_burst_id"] = np.arange(len(first_table), dtype=int)
    windows = first_table[["burst_start", "burst_end"]].to_numpy(float)
    _, latencies, ranks = build_burst_rank_matrices(
        sorted_spikes_by_unit,
        windows,
        master_unit_order=list(units),
        sort_spike_times=False,
    )
    first_table["similarity_to_reference"] = _similarity_to_reference(
        ranks,
        reference_ranks,
        min_overlap=config.min_overlap,
        metric=config.metric,
    )
    first_table["n_units"] = np.sum(np.isfinite(ranks), axis=0)
    return first_table, latencies, ranks


def analyze_recording(
    stim_times: pd.DataFrame,
    spikes_by_unit: Mapping[Any, np.ndarray],
    conditions: Sequence[tuple[Any, Any]] = CONDITIONS,
    *,
    recording_name: str = "recording",
    config: AnalysisConfig | None = None,
) -> dict:
    """Run the complete computation stage for one recording.

    Main bursts are detected and ranked once. The bursts of the first
    ``config.n_reference_intervals`` spontaneous intervals form the consensus
    reference order; they are excluded before one final pairwise matrix is
    calculated per condition. First-burst analysis does not calculate unused
    pairwise matrices.

    Args:
        stim_times: Raw stimulus CSV table.
        spikes_by_unit: Mapping from units to spike times in seconds.
        conditions: Ordered pattern-voltage condition pairs; defaults to
            :data:`burstcorr.config.CONDITIONS`.
        recording_name: Recording metadata label without affecting variables.
        config: Optional analysis configuration.

    Returns:
        Versioned dictionary containing burst tables, rank matrices, the
        reference intervals and ranks, one condition matrix per condition,
        pairwise rows, and the first-burst analysis.
    """
    active_config = config or AnalysisConfig()
    prepared_stimuli = prepare_stimulus_table(
        stim_times,
        spont_label=active_config.spont_label,
    )
    units, sorted_values = _sorted_spikes(spikes_by_unit)

    (
        spontaneous,
        burst_table,
        main_detection_results,
    ) = _detect_main_windows(
        prepared_stimuli,
        sorted_values,
        conditions,
        active_config,
    )

    burst_statistics_table = summarize_interval_burst_statistics(
        main_detection_results,
        sorted_values,
        active_config.burst_detect_bin_s,
    )

    windows = burst_table[["burst_start", "burst_end"]].to_numpy(float)
    _, latencies, ranks = build_burst_rank_matrices(
        sorted_values,
        windows,
        master_unit_order=list(units),
        sort_spike_times=False,
    )
    reference_intervals = select_reference_intervals(
        spontaneous, active_config.n_reference_intervals
    )
    spontaneous_key = condition_key(active_config.spont_label, None)
    burst_table["is_reference"] = (
        burst_table["condition"].eq(spontaneous_key)
        & burst_table["parent_id"].isin(reference_intervals["wid"])
    )
    reference_columns = burst_table.loc[
        burst_table["is_reference"], "burst_column"
    ].to_numpy(dtype=int)
    if reference_columns.size == 0:
        raise RuntimeError("No bursts were detected in the reference intervals.")

    reference_ranks = consensus_reference_ranks(ranks[:, reference_columns])
    burst_table["similarity_to_reference"] = _similarity_to_reference(
        ranks,
        reference_ranks,
        min_overlap=active_config.min_overlap,
        metric=active_config.metric,
    )
    burst_table["n_units"] = np.sum(np.isfinite(ranks), axis=0)
    burst_table["recording"] = recording_name
    burst_table["burst_mid"] = 0.5 * (
        burst_table["burst_start"] + burst_table["burst_end"]
    )

    requested_order = [condition_key(*condition) for condition in conditions]
    condition_matrices = compute_condition_matrices(
        burst_table,
        ranks,
        reference_ranks,
        requested_order,
        active_config,
    )
    available_order = [
        key for key in requested_order if key in condition_matrices
    ]
    pairwise_table = build_pairwise_correlation_table(
        condition_matrices,
        recording_name=recording_name,
        min_overlap=active_config.min_overlap,
    )
    first_table, first_latencies, first_ranks = _detect_first_bursts(
        prepared_stimuli,
        sorted_values,
        conditions,
        reference_ranks,
        units,
        active_config,
    )

    return {
        "pipeline_version": __version__,
        "recording_name": recording_name,
        "config": asdict(active_config),
        "condition_order": available_order,
        "stim_times": prepared_stimuli,
        "spontaneous_selection": spontaneous,
        "reference_intervals": reference_intervals,
        "burst_statistics_table": burst_statistics_table,
        "requested_condition_order": requested_order,
        "units": units,
        "burst_table": burst_table,
        "latencies": latencies,
        "ranks": ranks,
        "reference_ranks": reference_ranks,
        "flipped_reference_ranks": flip_reference_ranks(reference_ranks),
        "condition_matrices": condition_matrices,
        "pairwise_table": pairwise_table,
        "first_burst_table": first_table,
        "first_burst_latencies": first_latencies,
        "first_burst_ranks": first_ranks,
    }
