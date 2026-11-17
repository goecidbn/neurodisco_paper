"""Analysis parameters and experimental conditions (single source of truth).

Both notebooks read their defaults from this module.
Change a value here to change it everywhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


def condition_key(pattern: Any, voltage: Any) -> str:
    """Create a stable pattern-voltage condition key.

    Args:
        pattern: Stimulus pattern identifier.
        voltage: Stimulus voltage or a missing value.

    Returns:
        A key such as ``"0.08_5.2"`` or ``"spont_nan"``.
    """
    if voltage is None or pd.isna(voltage):
        return f"{str(pattern).strip()}_nan"
    return f"{str(pattern).strip()}_{float(voltage):.1f}"


#: Analyzed conditions as ``(pattern, voltage)`` pairs, in display order.
CONDITIONS: tuple[tuple[str, float | None], ...] = (
    ("spont", None),
    ("0.08", 5.2),
    ("0.08", 5.5),
    ("0.08", 6.0),
    ("0.25", 5.2),
    ("0.25", 5.5),
    ("0.25", 6.0),
)

#: Condition keys in display order, e.g. ``"spont_nan"``, ``"0.08_5.2"``.
CONDITION_ORDER: tuple[str, ...] = tuple(
    condition_key(pattern, voltage) for pattern, voltage in CONDITIONS
)


def _last_seconds(length_s: float) -> dict[str, Any]:
    return {"slice_len": length_s, "slice_unit": "seconds", "slice_from": "end"}


def _first_seconds(length_s: float) -> dict[str, Any]:
    return {"slice_len": length_s, "slice_unit": "seconds", "slice_from": "start"}


@dataclass(frozen=True)
class AnalysisConfig:
    """Parameters of one recording-level analysis.

    Attributes:
        spont_label: Pattern label of spontaneous intervals.
        n_reference_intervals: Number of initial spontaneous intervals whose
            bursts form the consensus reference order (1 = the first
            spontaneous interval, 0-277 s in the example). These intervals
            must lie before the first stimulation; their bursts are excluded
            from all comparisons with the reference.
        metric: Rank similarity, ``"kendall"`` (tau-b) or ``"spearman"``.
        min_overlap: Minimum number of units active in both compared bursts.
        burst_detect_bin_s: Bin width of the population burst mask (s).
        min_quiet_gap_s: Burst sections separated by a quiet gap shorter than
            this are merged into one burst (s). Must be a multiple of
            ``burst_detect_bin_s``. This is the only burst-merging rule.
        burst_onset_preroll_s: Time included before a burst onset (s).
        burst_window_s: Fixed window used for latency ranking (s).
        threshold_isi_fraction: Burstlet ISI threshold as a fraction of a
            unit's mean ISI.
        max_threshold_s: Upper bound of the burstlet ISI threshold (s).
        min_isis_for_threshold: Minimum number of ISIs for a threshold.
        min_spikes_per_burstlet: Minimum consecutive spikes in a burstlet.
        main_isi_slice_kwargs: Part of each interval used to estimate ISI
            thresholds (main analysis).
        main_burst_slice_kwargs: Part of each interval searched for bursts
            (main analysis and burst statistics).
        onset_isi_slice_kwargs: ISI-estimation part for the first-burst
            analysis.
        onset_burst_slice_kwargs: Search part for the first burst after
            stimulation onset.
        cluster_method: Linkage method for ordering similarity matrices.
        cluster_optimal_ordering: Use optimal leaf ordering.
        cluster_nan_mode: Treatment of undefined similarities in clustering.
        cluster_nan_distance: Distance assigned to undefined similarities.
    """

    spont_label: str = "spont"
    n_reference_intervals: int = 1
    metric: str = "kendall"
    min_overlap: int = 5
    burst_detect_bin_s: float = 0.01
    min_quiet_gap_s: float = 1.0
    burst_onset_preroll_s: float = 0.005
    burst_window_s: float = 0.1
    threshold_isi_fraction: float = 0.25
    max_threshold_s: float = 0.1
    min_isis_for_threshold: int = 2
    min_spikes_per_burstlet: int = 4
    main_isi_slice_kwargs: Mapping[str, Any] = field(
        default_factory=lambda: _last_seconds(160)
    )
    main_burst_slice_kwargs: Mapping[str, Any] = field(
        default_factory=lambda: _last_seconds(160)
    )
    onset_isi_slice_kwargs: Mapping[str, Any] = field(
        default_factory=lambda: _first_seconds(160)
    )
    onset_burst_slice_kwargs: Mapping[str, Any] = field(
        default_factory=lambda: _first_seconds(1)
    )
    cluster_method: str = "average"
    cluster_optimal_ordering: bool = True
    cluster_nan_mode: str = "max"
    cluster_nan_distance: float = 2.0

    def __post_init__(self) -> None:
        """Validate parameters whose values affect statistical meaning.

        Raises:
            ValueError: If a parameter is outside its valid range.
        """
        if self.metric not in {"spearman", "kendall"}:
            raise ValueError("metric must be 'spearman' or 'kendall'.")
        if self.min_overlap < 2:
            raise ValueError("min_overlap must be at least two.")
        if self.burst_detect_bin_s <= 0:
            raise ValueError("burst_detect_bin_s must be positive.")
        if self.min_quiet_gap_s < 0:
            raise ValueError("min_quiet_gap_s must be non-negative.")
        bins = self.min_quiet_gap_s / self.burst_detect_bin_s
        if abs(bins - round(bins)) > 1e-6:
            raise ValueError(
                "min_quiet_gap_s must be a multiple of burst_detect_bin_s."
            )
        if self.n_reference_intervals < 1:
            raise ValueError("n_reference_intervals must be at least one.")

    @property
    def min_quiet_bins(self) -> int:
        """Merge gap ``min_quiet_gap_s`` expressed in detection bins."""
        return round(self.min_quiet_gap_s / self.burst_detect_bin_s)
