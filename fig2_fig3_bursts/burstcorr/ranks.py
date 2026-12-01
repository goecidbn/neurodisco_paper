"""First-spike latencies, latency ranks, and the consensus reference order."""

from __future__ import annotations

from typing import Any

import numpy as np


def first_spike_latencies_for_unit(s: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """Return first-spike latencies for one unit across multiple windows.

    Args:
        s (np.ndarray): Sorted 1D spike times (seconds) for one unit.
        windows (np.ndarray): (B, 2) array of [t0, t1] windows (seconds).

    Returns:
        np.ndarray: (B,) array of latencies (seconds), np.inf if no spike in window.
    """
    if windows.size == 0:
        return np.empty((0,), dtype=float)
    if s.size == 0:
        return np.full((windows.shape[0],), np.inf, dtype=float)

    t0s = windows[:, 0]
    t1s = windows[:, 1]

    idxs = np.searchsorted(s, t0s, side="left")
    ok = idxs < s.size

    cand = np.full(t0s.shape[0], np.inf, dtype=float)
    cand[ok] = s[idxs[ok]]

    in_win = ok & (cand < t1s)
    out = np.full(t0s.shape[0], np.inf, dtype=float)
    out[in_win] = cand[in_win] - t0s[in_win]
    return out


def latency_matrix_fast(spikes_list: list[np.ndarray], windows: np.ndarray) -> np.ndarray:
    """Compute first-spike latencies per unit and window.

    For each unit u and each window b = [t0_b, t1_b], this function finds the
    first spike time s >= t0_b and, if s < t1_b, stores the latency s − t0_b
    in the latency matrix.

    Letter meanings:
      * U: number of units (len(spikes_list)).
      * B: number of windows (windows.shape[0]).
      * L[u, b]: first-spike latency (seconds) of unit u in window b, or
        np.inf if there is no spike in that window.

    Args:
        spikes_list (List[np.ndarray]):
            List of length U, where each element is a sorted 1D array of spike
            times in seconds for one unit.
        windows (np.ndarray):
            Array of shape (B, 2), where each row is [t0, t1] in seconds
            defining a window.

    Returns:
        np.ndarray:
            Latency matrix L of shape (U, B) with latencies in seconds. Entries
            are np.inf if the corresponding unit has no spike in the window.
    """
    U = len(spikes_list)
    if windows.size == 0:
        return np.full((U, 0), np.inf, dtype=float)

    B = windows.shape[0]
    L = np.full((U, B), np.inf, dtype=float)
    for u, s in enumerate(spikes_list):
        L[u, :] = first_spike_latencies_for_unit(np.asarray(s, float), windows)
    return L


def midranks(vals: np.ndarray, atol: float = 1e-12, rtol: float = 1e-12) -> np.ndarray:
    """Compute 0-based midranks with robust tie handling.

    Given a 1D array of values, this function assigns 0-based midranks such
    that:
      * The smallest value gets rank 0.
      * Larger values get larger ranks.
      * Tied values receive the same rank equal to the average of their
        index positions in the sorted order (midrank).
      * Ties are determined using np.isclose with the given tolerances.

    Args:
        vals (np.ndarray):
            1D array of values to be ranked.
        atol (float, optional):
            Absolute tolerance passed to np.isclose for tie detection.
        rtol (float, optional):
            Relative tolerance passed to np.isclose for tie detection.

    Returns:
        np.ndarray:
            1D array of midranks with the same shape as ``vals``, using
            0-based ranks.
    """
    order = np.argsort(vals, kind="mergesort")
    v = vals[order]
    n = v.size
    ranks = np.empty(n, dtype=float)

    diffs = np.diff(v)
    newgrp = np.r_[True, ~np.isclose(diffs, 0.0, atol=atol, rtol=rtol)]
    idx = np.flatnonzero(newgrp)
    idx = np.r_[idx, n]  # sentinel end

    for k in range(len(idx) - 1):
        i, j = idx[k], idx[k + 1]   # group i..j-1 have same value
        mid = (i + j - 1) / 2.0     # average position -> midrank
        ranks[i:j] = mid

    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def latencies_to_ranks_midrank(L: np.ndarray) -> np.ndarray:
    """Convert latency matrix to per-window midranks.

    For each window b (column of L), finite latencies are converted into
    0-based midranks, with lower latencies receiving lower ranks. Ties are
    handled via midrank averaging. Infinite latencies remain NaN in the
    output rank matrix.

    Letter meanings:
      * U: number of units.
      * B: number of windows.
      * L[u, b]: latency of unit u in window b (seconds or np.inf).
      * R[u, b]: midrank of L[u, b] among all finite latencies in window b.

    Args:
        L (np.ndarray):
            Latency matrix of shape (U, B) with finite latencies in seconds
            and np.inf for missing responses.

    Returns:
        np.ndarray:
            Rank matrix R of shape (U, B) with 0-based midranks. Entries
            corresponding to np.inf in L are set to NaN.
    """
    U, B = L.shape
    R = np.full((U, B), np.nan, dtype=float)
    for b in range(B):
        finite = np.isfinite(L[:, b])
        if np.any(finite):
            R[finite, b] = midranks(L[finite, b])
    return R


def consensus_reference_ranks(
    rank_matrix: np.ndarray,
    *,
    min_bursts_per_unit: int = 1,
) -> np.ndarray:
    """Build a consensus unit ranking from multiple burst rank vectors.

    Ranks are first normalized within each burst to the interval [0, 1], so
    bursts with different participation counts contribute on the same scale.
    The median normalized position is then calculated per unit and converted
    back into a unit rank vector.

    Args:
        rank_matrix: Rank matrix with shape ``(n_units, n_bursts)`` and NaNs
            for units absent from a burst.
        min_bursts_per_unit: Minimum number of finite burst ranks required for
            a unit to enter the reference.

    Returns:
        One reference rank per unit, with NaN for insufficiently observed
        units.
    """
    ranks = np.asarray(rank_matrix, dtype=float)
    if ranks.ndim != 2:
        raise ValueError("rank_matrix must have shape (n_units, n_bursts).")

    normalized = np.full_like(ranks, np.nan, dtype=float)
    for burst_index in range(ranks.shape[1]):
        finite = np.isfinite(ranks[:, burst_index])
        n_finite = int(finite.sum())
        if n_finite == 1:
            normalized[finite, burst_index] = 0.5
        elif n_finite > 1:
            normalized[finite, burst_index] = (
                ranks[finite, burst_index] / (n_finite - 1)
            )

    counts = np.sum(np.isfinite(normalized), axis=1)
    consensus_scores = np.full(ranks.shape[0], np.nan, dtype=float)
    observed = counts > 0
    if np.any(observed):
        consensus_scores[observed] = np.nanmedian(normalized[observed], axis=1)
    consensus_scores[counts < min_bursts_per_unit] = np.nan

    reference = np.full(ranks.shape[0], np.nan, dtype=float)
    finite_reference = np.isfinite(consensus_scores)
    if np.any(finite_reference):
        reference[finite_reference] = midranks(consensus_scores[finite_reference])
    return reference


def flip_reference_ranks(reference_ranks: np.ndarray) -> np.ndarray:
    """Return a rank-scale-preserving reversal of a reference vector.

    Args:
        reference_ranks: One-dimensional reference ranks with optional NaNs.

    Returns:
        A vector perfectly anticorrelated with the finite input ranks while
        preserving their minimum, maximum, ties, and NaN positions.
    """
    reference = np.asarray(reference_ranks, dtype=float).reshape(-1)
    finite = np.isfinite(reference)
    if finite.sum() < 2:
        raise ValueError("At least two finite reference ranks are required.")

    minimum = float(np.min(reference[finite]))
    maximum = float(np.max(reference[finite]))
    if minimum == maximum:
        raise ValueError("A constant reference rank vector cannot be flipped.")

    flipped = reference.copy()
    flipped[finite] = minimum + maximum - reference[finite]
    return flipped


def build_burst_rank_matrices(
    spikes_by_unit: dict[Any, np.ndarray],
    subset_windows: np.ndarray,
    *,
    master_unit_order: list[Any] | None = None,
    fill_missing_master_units: bool = True,
    sort_spike_times: bool = True,
) -> tuple[list[Any], np.ndarray | None, np.ndarray | None]:
    """Compute burst latency and rank matrices with a stable unit axis.

    This is the canonical computation for the unit-by-burst latency matrix
    ``L`` and rank matrix ``R``. It deliberately does not calculate a
    burst-by-burst correlation matrix. Call
    :func:`pairwise_rank_similarity_and_overlap` only when that matrix is
    required.

    Args:
        spikes_by_unit: Mapping from unit identifiers to 1D arrays of spike times in seconds.
            Arrays are assumed sorted ascending; if not, set ``sort_spike_times=True``.
        subset_windows: Array of shape (B, 2) with [t_start, t_end] in seconds for each burst window.
        master_unit_order: If provided, defines the complete desired unit axis and its order.
            This is typically your MEA channel map order (e.g., 60 channels).
        fill_missing_master_units: If True and ``master_unit_order`` is provided, any unit in
            ``master_unit_order`` not present in ``spikes_by_unit`` is treated as having an empty
            spike train (no spikes). If False, a ValueError is raised when master units are missing.
        sort_spike_times: If True, sort each unit's spike times before computing latencies. This adds
            overhead but prevents incorrect results if spike arrays are unsorted.

    Returns:
        A tuple ``(units, L, R)``. ``L`` and ``R`` are ``None`` when no
        burst windows are supplied.

    Raises:
        ValueError: If the window shape is invalid, the master unit order
            contains duplicates, or requested master units are missing while
            ``fill_missing_master_units`` is False.
    """
    # Validate windows
    subset_windows = np.asarray(subset_windows, dtype=float)
    if subset_windows.ndim != 2 or subset_windows.shape[1] != 2:
        raise ValueError(f"subset_windows must have shape (B, 2); got {subset_windows.shape}")

    # Choose unit order
    if master_unit_order is not None:
        units = list(master_unit_order)
        # Basic sanity: duplicates in master order cause ambiguous indexing
        if len(units) != len(set(units)):
            raise ValueError("master_unit_order contains duplicate unit identifiers.")
        # Handle missing units
        missing = [u for u in units if u not in spikes_by_unit]
        if missing:
            if fill_missing_master_units:
                # Create empty spike trains for missing units (do not mutate caller dict)
                spikes_by_unit = dict(spikes_by_unit)
                for u in missing:
                    spikes_by_unit[u] = np.array([], dtype=float)
            else:
                raise ValueError(
                    f"spikes_by_unit is missing {len(missing)} units from master_unit_order, "
                    f"including: {missing[:10]}{'...' if len(missing) > 10 else ''}"
                )
    else:
        units = sorted(spikes_by_unit.keys())

    if subset_windows.size == 0 or subset_windows.shape[0] == 0:
        return units, None, None

    # Build spikes_list aligned to units; enforce 1D float arrays and optional sorting
    spikes_list: list[np.ndarray] = []
    for u in units:
        arr = np.asarray(spikes_by_unit[u], dtype=float).reshape(-1)

        # Treat NaN-only or non-finite values as invalid; keep finite spikes only
        if arr.size:
            arr = arr[np.isfinite(arr)]
            if sort_spike_times and arr.size:
                arr = np.sort(arr)

        spikes_list.append(arr)

    L = latency_matrix_fast(spikes_list, subset_windows)
    R = latencies_to_ranks_midrank(L)
    return units, L, R


def first_spike_latencies(
    spikes_list: list[np.ndarray],
    t0: float,
    t1: float,
) -> np.ndarray:
    """First-spike latency of every unit in one window.

    Args:
        spikes_list: Sorted spike times (s), one array per unit.
        t0: Window start (s).
        t1: Window end (s); spikes at ``t >= t1`` are ignored.

    Returns:
        Latency ``s - t0`` of each unit's first spike in ``[t0, t1)``, or
        ``inf`` for units without a spike in the window.
    """
    windows = np.array([[float(t0), float(t1)]], dtype=float)
    return latency_matrix_fast(spikes_list, windows)[:, 0]


def latency_order(latencies: np.ndarray) -> np.ndarray:
    """Order units by latency, earliest first, silent units last.

    Args:
        latencies: One latency per unit; ``inf`` marks silent units.

    Returns:
        Unit indices. Ties keep their original order.
    """
    latencies = np.asarray(latencies, dtype=float)
    finite = np.isfinite(latencies)
    order_finite = np.argsort(latencies[finite], kind="mergesort")
    return np.concatenate([np.flatnonzero(finite)[order_finite], np.flatnonzero(~finite)])
