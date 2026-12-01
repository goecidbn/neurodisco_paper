"""Overlap-aware rank similarity between bursts and clustering of the
burst-by-burst similarity matrix."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import kendalltau

from .ranks import midranks


def _corr_pearson_overlap(x: np.ndarray, y: np.ndarray, min_overlap: int) -> float:
    """Pearson correlation on finite-overlap entries; returns NaN if overlap too small."""
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < min_overlap:
        return np.nan
    xv = x[m].astype(float)
    yv = y[m].astype(float)
    xv -= xv.mean()
    yv -= yv.mean()
    denom = np.sqrt(np.sum(xv * xv) * np.sum(yv * yv))
    if denom <= 0:
        return np.nan
    return float(np.sum(xv * yv) / denom)


def _kendall_tau_b_overlap(x: np.ndarray, y: np.ndarray, min_overlap: int) -> float:
    """Kendall's tau-b on finite-overlap entries; returns NaN if overlap too small."""
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < min_overlap:
        return np.nan

    xv = x[m].astype(float, copy=False)
    yv = y[m].astype(float, copy=False)

    # tau-b (tie-aware). Works on ranks or raw values.
    tau = kendalltau(xv, yv, variant="b").statistic
    return float(tau) if np.isfinite(tau) else np.nan


def _spearman_overlap(x: np.ndarray, y: np.ndarray, min_overlap: int) -> float:
    """Calculate Spearman correlation after selecting finite overlap.

    Args:
        x: First score or rank vector.
        y: Second score or rank vector.
        min_overlap: Minimum number of shared finite entries.

    Returns:
        Spearman correlation on the shared entries, or NaN when the overlap is
        insufficient or either overlapping vector is constant.
    """
    finite = np.isfinite(x) & np.isfinite(y)
    if int(finite.sum()) < min_overlap:
        return np.nan

    x_ranks = midranks(np.asarray(x[finite], dtype=float))
    y_ranks = midranks(np.asarray(y[finite], dtype=float))
    return _corr_pearson_overlap(x_ranks, y_ranks, min_overlap=min_overlap)


def rank_similarity(
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_overlap: int,
    metric: Literal["spearman", "kendall"],
    ) -> float:
    """Compute similarity on finite overlap using the requested metric."""
    if metric == "spearman":
        return _spearman_overlap(x, y, min_overlap=min_overlap)
    if metric == "kendall":
        return _kendall_tau_b_overlap(x, y, min_overlap=min_overlap)
    raise ValueError("metric must be 'spearman' or 'kendall'")


def pairwise_rank_similarity_and_overlap(R: np.ndarray,
                                         min_overlap: int = 10, 
                                         metric: Literal["spearman", "kendall"] = "kendall") -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise Spearman correlations or Kendall tau-b correlations and overlap from rank matrix.

    For each pair of windows (i, j), this function:

      1. Extracts the rank vectors R[:, i] and R[:, j].
      2. Uses only units with non-NaN ranks in both windows (overlap).
      3. If the overlap count N[i, j] ≥ min_overlap and both rank vectors have
         nonzero variance, computes the Pearson correlation between the rank
         vectors, which is equal to Spearman correlation because inputs are
         ranks.

    Letter meanings:
      * U: number of units (rows of R).
      * B: number of windows (columns of R).
      * R[u, b]: rank of unit u in window b (NaN if missing).
      * C[i, j]: Spearman correlation / Kendall's Tau correlation between windows i and j.
      * N[i, j]: number of units used to compute C[i, j].

    Args:
        R (np.ndarray):
            Rank matrix of shape (U, B) containing 0-based ranks and NaNs for
            missing values.
        min_overlap (int, optional):
            Minimum number of units required in common to compute a
            correlation between two windows.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            A tuple (C, N) where:

            * C is a (B, B) np.ndarray of Spearman correlations / Kendalls Tau Correlations, with NaN for
              pairs with insufficient overlap or zero variance.
            * N is a (B, B) np.ndarray of integer overlap counts (number of
              units used per pair).
    """
    B = R.shape[1]
    C = np.full((B, B), np.nan, dtype=float)
    N = np.zeros((B, B), dtype=int)

    for i in range(B):
        xi = R[:, i]
        m_i = np.isfinite(xi)
        C[i, i] = 1.0
        N[i, i] = int(np.sum(m_i))

        for j in range(i + 1, B):
            x, y = R[:, i], R[:, j]
            m = np.isfinite(x) & np.isfinite(y)
            n = int(np.sum(m))
            N[i, j] = N[j, i] = n

            sim = rank_similarity(x, y, min_overlap=min_overlap, metric=metric)
            if np.isfinite(sim):
                C[i, j] = C[j, i] = float(sim)
                
    return C, N


def cluster_burst_similarity_matrix(
    correlations: np.ndarray,
    *,
    method: str = "average",
    optimal_ordering: bool = True,
    nan_mode: Literal["max", "shrink"] = "max",
    nan_distance: float = 2.0,
    overlap: np.ndarray | None = None,
    shrink_lambda: float = 10.0,
    min_overlap_for_weight: int = 0,
) -> np.ndarray:
    """Return a hierarchical-clustering leaf order for burst correlations.

    The clustering distance is ``1 - correlation``. Missing correlations can
    either receive a fixed distance or be treated as zero correlation after
    overlap-dependent shrinkage.

    Args:
        correlations: Square burst-by-burst similarity matrix.
        method: SciPy linkage method.
        optimal_ordering: Request optimal leaf ordering from SciPy.
        nan_mode: Missing-value treatment, ``"max"`` or ``"shrink"``.
        nan_distance: Distance assigned to missing values in ``"max"`` mode.
        overlap: Pairwise overlap matrix required in ``"shrink"`` mode.
        shrink_lambda: Strength of overlap-dependent shrinkage.
        min_overlap_for_weight: Set shrinkage weights to zero below this
            overlap count.

    Returns:
        A permutation of burst indices. Empty and one-burst inputs return the
        corresponding trivial permutation.

    Raises:
        ValueError: If matrices or parameters have incompatible shapes or
            values.
    """
    matrix = np.asarray(correlations, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("correlations must be a square matrix.")
    n_bursts = matrix.shape[0]
    if n_bursts < 2:
        return np.arange(n_bursts, dtype=int)

    if nan_mode == "max":
        distance = np.where(np.isfinite(matrix), 1.0 - matrix, nan_distance)
    elif nan_mode == "shrink":
        if overlap is None:
            raise ValueError("overlap is required when nan_mode='shrink'.")
        counts = np.asarray(overlap, dtype=float)
        if counts.shape != matrix.shape:
            raise ValueError("overlap must have the same shape as correlations.")
        if shrink_lambda < 0:
            raise ValueError("shrink_lambda must be non-negative.")
        denominator = counts + float(shrink_lambda)
        weights = np.divide(
            counts,
            denominator,
            out=np.zeros_like(counts),
            where=denominator > 0,
        )
        if min_overlap_for_weight > 0:
            weights = np.where(counts >= min_overlap_for_weight, weights, 0.0)
        effective = weights * np.nan_to_num(matrix, nan=0.0)
        distance = 1.0 - effective
    else:
        raise ValueError("nan_mode must be 'max' or 'shrink'.")

    distance = np.clip(distance, 0.0, 2.0)
    distance = 0.5 * (distance + distance.T)
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=False)
    tree = linkage(
        condensed,
        method=method,
        optimal_ordering=optimal_ordering,
    )
    return np.asarray(leaves_list(tree), dtype=int)


def orient_burst_order_by_reference(
    order: np.ndarray,
    ranks: np.ndarray,
    orientation_reference_ranks: np.ndarray,
    *,
    min_overlap: int = 5,
    metric: Literal["spearman", "kendall"] = "kendall",
) -> np.ndarray:
    """Orient a leaf order toward the burst closest to a reference pattern.

    Hierarchical clustering determines adjacency but leaves the direction of
    the leaf sequence arbitrary. This function reverses that sequence when
    the burst most similar to ``orientation_reference_ranks`` lies in its
    second half. Passing a perfectly anticorrelated version of the biological
    reference therefore places the anticorrelated end near the lower-left of
    a matrix plotted with ``origin="lower"``.

    Args:
        order: Permutation returned by hierarchical clustering.
        ranks: Unit-by-burst rank matrix.
        orientation_reference_ranks: Unit rank vector used only to select the
            direction of the leaf sequence.
        min_overlap: Minimum finite unit overlap for a candidate burst.
        metric: Similarity metric used to identify the closest burst.

    Returns:
        The input permutation or its reversal. If no burst meets the overlap
        criterion, the input order is returned unchanged.

    Raises:
        ValueError: If shapes or the order permutation are invalid.
    """
    leaf_order = np.asarray(order, dtype=int).reshape(-1)
    rank_matrix = np.asarray(ranks, dtype=float)
    reference = np.asarray(orientation_reference_ranks, dtype=float).reshape(-1)
    if rank_matrix.ndim != 2:
        raise ValueError("ranks must have shape (n_units, n_bursts).")
    if reference.shape[0] != rank_matrix.shape[0]:
        raise ValueError("orientation reference must match the unit axis.")
    if leaf_order.size != rank_matrix.shape[1] or not np.array_equal(
        np.sort(leaf_order), np.arange(rank_matrix.shape[1])
    ):
        raise ValueError("order must be a permutation of all burst indices.")
    if leaf_order.size < 2:
        return leaf_order.copy()

    similarities = np.full(rank_matrix.shape[1], np.nan, dtype=float)
    for burst_index in range(rank_matrix.shape[1]):
        similarities[burst_index] = rank_similarity(
            reference,
            rank_matrix[:, burst_index],
            min_overlap=min_overlap,
            metric=metric,
        )
    if not np.any(np.isfinite(similarities)):
        return leaf_order.copy()

    closest_burst = int(np.nanargmax(similarities))
    position = int(np.flatnonzero(leaf_order == closest_burst)[0])
    if position > (leaf_order.size - 1) / 2:
        return leaf_order[::-1].copy()
    return leaf_order.copy()


def compute_ordered_burst_similarity(
    ranks: np.ndarray,
    windows: np.ndarray,
    *,
    min_overlap: int = 10,
    metric: Literal["spearman", "kendall"] = "kendall",
    cluster: bool = True,
    cluster_method: str = "average",
    optimal_ordering: bool = True,
    nan_mode: Literal["max", "shrink"] = "max",
    nan_distance: float = 2.0,
    shrink_lambda: float = 10.0,
    min_overlap_for_weight: int = 0,
    orientation_reference_ranks: np.ndarray | None = None,
    orientation_min_overlap: int | None = None,
) -> dict[str, Any]:
    """Compute one burst similarity matrix and its display ordering.

    This function is the canonical boundary between calculation and plotting:
    it computes pairwise values once and retains both chronological and
    display-ordered arrays. Plotters should consume ``display_correlations``
    and ``display_windows`` without recalculation.

    Args:
        ranks: Unit-by-burst rank matrix.
        windows: Chronological burst windows with shape ``(n_bursts, 2)``.
        min_overlap: Minimum shared finite unit ranks per burst pair.
        metric: Similarity metric, ``"spearman"`` or ``"kendall"``.
        cluster: Apply hierarchical clustering when at least two bursts exist.
        cluster_method: SciPy linkage method.
        optimal_ordering: Request optimal leaf ordering.
        nan_mode: Missing-correlation treatment for clustering.
        nan_distance: Missing-value distance in ``"max"`` mode.
        shrink_lambda: Shrinkage strength in ``"shrink"`` mode.
        min_overlap_for_weight: Overlap threshold for nonzero shrinkage weight.
        orientation_reference_ranks: Optional unit rank vector used only to
            choose between the leaf order and its reversal.
        orientation_min_overlap: Optional overlap threshold for orientation.
            Defaults to ``min_overlap``.

    Returns:
        Dictionary containing chronological ``correlations``, ``overlap``,
        ``windows``, ``order``, and their ``display_*`` counterparts.

    Raises:
        ValueError: If rank and window dimensions do not agree.
    """
    rank_matrix = np.asarray(ranks, dtype=float)
    window_array = np.asarray(windows, dtype=float)
    if rank_matrix.ndim != 2:
        raise ValueError("ranks must have shape (n_units, n_bursts).")
    if window_array.ndim != 2 or window_array.shape != (rank_matrix.shape[1], 2):
        raise ValueError("windows must have shape (n_bursts, 2).")

    correlations, overlap = pairwise_rank_similarity_and_overlap(
        rank_matrix,
        min_overlap=min_overlap,
        metric=metric,
    )
    if cluster and rank_matrix.shape[1] >= 2:
        order = cluster_burst_similarity_matrix(
            correlations,
            method=cluster_method,
            optimal_ordering=optimal_ordering,
            nan_mode=nan_mode,
            nan_distance=nan_distance,
            overlap=overlap,
            shrink_lambda=shrink_lambda,
            min_overlap_for_weight=min_overlap_for_weight,
        )
        if orientation_reference_ranks is not None:
            order = orient_burst_order_by_reference(
                order,
                rank_matrix,
                orientation_reference_ranks,
                min_overlap=(
                    min_overlap
                    if orientation_min_overlap is None
                    else orientation_min_overlap
                ),
                metric=metric,
            )
    else:
        order = np.arange(rank_matrix.shape[1], dtype=int)

    return {
        "ranks": rank_matrix,
        "windows": window_array,
        "correlations": correlations,
        "overlap": overlap,
        "order": order,
        "display_ranks": rank_matrix[:, order],
        "display_windows": window_array[order],
        "display_correlations": correlations[np.ix_(order, order)],
        "display_overlap": overlap[np.ix_(order, order)],
    }
