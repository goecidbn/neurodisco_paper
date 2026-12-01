"""Stimulus tables and selection of analysis intervals.

All times are seconds on the recording clock. Intervals are half-open,
``start <= t < end``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from .config import condition_key


def effective_subwindow(
    t0: float,
    t1: float,
    slice_len: float | None,
    slice_unit: Literal["seconds", "fraction"],
    slice_from: Literal["start", "end"],
    ) -> tuple[float, float]:
    """Calculate an effective subwindow inside a parent interval.

    Args:
        t0: Parent interval start in seconds.
        t1: Parent interval end in seconds.
        slice_len: Requested length in seconds or as a fraction. If ``None``,
            the complete parent interval is returned.
        slice_unit: Interpretation of ``slice_len``.
        slice_from: Retain the beginning or end of the parent interval.

    Returns:
        Effective ``(start, end)`` boundaries in seconds.
    """
    if slice_len is None:
        return float(t0), float(t1)
    dur = float(t1) - float(t0)
    if dur <= 0:
        raise ValueError(f"Non-positive window duration: [{t0}, {t1}]")
    if slice_unit == 'seconds':
        seg = float(slice_len)
    elif slice_unit == 'fraction':
        if not (0 < slice_len <= 1):
            raise ValueError("slice_len as fraction must be in (0, 1].")
        seg = float(slice_len) * dur
    else:
        raise ValueError("slice_unit must be 'seconds' or 'fraction'.")
    seg = max(0.0, min(seg, dur))
    if seg == 0.0:
        return (float(t0), float(t0)) if slice_from == 'start' else (float(t1), float(t1))
    if slice_from == 'start':
        te0, te1 = float(t0), float(t0) + seg
    elif slice_from == 'end':
        te0, te1 = float(t1) - seg, float(t1)
    else:
        raise ValueError("slice_from must be 'start' or 'end'.")
    te0 = max(float(t0), min(te0, float(t1)))
    te1 = max(float(t0), min(te1, float(t1)))
    if not te1 > te0:
        eps = np.finfo(float).eps
        te1 = te0 + min(eps, dur)
    return te0, te1


def slice_interval(
    parent_start: float,
    parent_end: float,
    slice_kwargs: dict | None,
) -> tuple[float, float]:
    """Derive one effective subwindow from a parent interval.

    Args:
        parent_start: Start of the parent interval in seconds.
        parent_end: End of the parent interval in seconds.
        slice_kwargs: Slicing arguments containing ``slice_len``,
            ``slice_unit``, and ``slice_from``. If ``None``, the complete
            parent interval is returned.

    Returns:
        Effective ``(start, end)`` boundaries in seconds.
    """
    options = {
        "slice_len": None,
        "slice_unit": "seconds",
        "slice_from": "start",
    }
    if slice_kwargs is not None:
        options.update(slice_kwargs)

    return effective_subwindow(
        parent_start,
        parent_end,
        options["slice_len"],
        options["slice_unit"],
        options["slice_from"],
    )


def prepare_stimulus_table(
    df: pd.DataFrame,
    *,
    spont_label: str = "spont",
) -> pd.DataFrame:
    """Standardize a stimulus-interval table for downstream selection.

    Args:
        df: Raw stimulus table containing ``start``, ``end``, ``pattern``,
            and ``voltage`` columns.
        spont_label: Pattern label identifying spontaneous intervals.

    Returns:
        A chronological copy with numeric time and voltage columns plus the
        derived columns ``is_spont`` and ``pattern_val``.

    Raises:
        ValueError: If required columns are missing or an interval has
            non-positive duration.
    """
    required = {"start", "end", "pattern", "voltage"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Stimulus table is missing columns: {sorted(missing)}")

    result = df.copy()
    result["start"] = pd.to_numeric(result["start"], errors="raise")
    result["end"] = pd.to_numeric(result["end"], errors="raise")
    result["voltage"] = pd.to_numeric(result["voltage"], errors="coerce")
    result["pattern"] = result["pattern"].astype(str).str.strip()
    result["is_spont"] = (
        result["pattern"].str.casefold() == str(spont_label).strip().casefold()
    )
    result["pattern_val"] = pd.to_numeric(
        result["pattern"].where(~result["is_spont"]),
        errors="coerce",
    )

    if (result["end"] <= result["start"]).any():
        raise ValueError("Stimulus table contains intervals with end <= start.")
    if "wid" not in result.columns:
        result["wid"] = np.arange(len(result), dtype=int)
    if "filename" not in result.columns:
        result["filename"] = None

    return result.sort_values(["start", "end"], kind="stable").reset_index(drop=True)


def select_windows(df: pd.DataFrame,
                   pattern: object | None = None,
                   voltage: object | None = None,
                   filename: str | None = None,
                   *,
                   slice_len: float | None = None,
                   slice_unit: str = 'seconds',   # 'seconds' | 'fraction'
                   slice_from: str = 'start',     # 'start' | 'end'
                   include_effective_cols: bool = True
                   ) -> pd.DataFrame:
    """Filter stimulus intervals and optionally select an effective subwindow.

    Args:
        df: Stimulus table prepared by :func:`prepare_stimulus_table`. Raw
            tables are prepared automatically when derived columns are absent.
        pattern: Pattern to select. Use ``"spont"`` for spontaneous rows.
        voltage: Optional voltage to select.
        filename: Optional filename to select.
        slice_len: Optional subwindow length.
        slice_unit: Interpret ``slice_len`` as seconds or a fraction.
        slice_from: Retain the start or end of each parent interval.
        include_effective_cols: If True, replace ``start`` and ``end`` with
            the effective subwindow while retaining original boundaries.

    Returns:
        Selected intervals in chronological order.
    """
    if "is_spont" not in df.columns or "pattern_val" not in df.columns:
        df = prepare_stimulus_table(df)

    # boolean mask
    m = pd.Series(True, index=df.index)
    if pattern is not None:
        normalized_pattern = str(pattern).strip().casefold()
        matches_spontaneous_label = (
            df.loc[df["is_spont"], "pattern"].str.casefold()
            == normalized_pattern
        ).any()
        if normalized_pattern == "spont" or matches_spontaneous_label:
            m &= df["is_spont"]
        else:
            try:
                pattern_value = float(pattern)
            except (TypeError, ValueError):
                m &= df["pattern"].str.casefold() == normalized_pattern
            else:
                m &= ~df["is_spont"] & np.isclose(
                    df["pattern_val"], pattern_value
                )
    if voltage is not None:
        m &= np.isclose(df['voltage'], float(voltage))
    if filename is not None:
        m &= df['filename'] == filename

    sel = df.loc[m, ['wid', 'filename', 'start', 'end', 'pattern', 'voltage']].copy()
    sel['original_start'] = sel['start'].astype(float)
    sel['original_end']   = sel['end'].astype(float)

    if include_effective_cols:
        eff = [
            effective_subwindow(r.start, r.end, slice_len, slice_unit, slice_from)
            for r in sel.itertuples(index=False)
        ]
        sel['start'] = np.fromiter((e[0] for e in eff), dtype=float, count=len(eff))
        sel['end']   = np.fromiter((e[1] for e in eff), dtype=float, count=len(eff))

    return sel.sort_values(['filename', 'start']).reset_index(drop=True)


def select_spontaneous_windows(
    df: pd.DataFrame,
    *,
    middle_slice_kwargs: dict | None = None,
    spont_label: str = "spont",
) -> pd.DataFrame:
    """Select spontaneous intervals around an inferred stimulation block.

    Spontaneous intervals before the first non-spontaneous interval and after
    the final non-spontaneous interval are retained in full. Intervening
    spontaneous intervals are sliced according to ``middle_slice_kwargs``.

    Args:
        df: Raw or prepared stimulus table.
        middle_slice_kwargs: Arguments ``slice_len``, ``slice_unit``, and
            ``slice_from`` for spontaneous intervals inside the stimulation
            block. If ``None``, those intervals are retained in full.
        spont_label: Pattern label identifying spontaneous intervals.

    Returns:
        Selected spontaneous intervals with original boundaries and a
        ``selection_type`` and ``spontaneous_phase`` columns.
    """
    prepared = prepare_stimulus_table(df, spont_label=spont_label)
    spontaneous = select_windows(
        prepared,
        pattern=spont_label,
        include_effective_cols=False,
    )
    if spontaneous.empty:
        raise ValueError(f"No {spont_label!r} intervals were found.")

    stimulation = prepared.loc[~prepared["is_spont"]].sort_values(
        "start", kind="stable"
    )
    if stimulation.empty:
        spontaneous["selection_type"] = "full_no_stimulation_block"
        spontaneous["spontaneous_phase"] = "no_stimulation"
        return spontaneous.reset_index(drop=True)

    first_stimulation_start = float(stimulation.iloc[0]["start"])
    last_stimulation_end = float(stimulation.iloc[-1]["end"])
    outside = (
        (spontaneous["original_end"] <= first_stimulation_start)
        | (spontaneous["original_start"] >= last_stimulation_end)
    )
    spontaneous["selection_type"] = "full_outside_stimulation_block"
    spontaneous["spontaneous_phase"] = "inter_stimulation"
    spontaneous.loc[
        spontaneous["original_end"] <= first_stimulation_start,
        "spontaneous_phase",
    ] = "pre_stimulation"
    spontaneous.loc[
        spontaneous["original_start"] >= last_stimulation_end,
        "spontaneous_phase",
    ] = "post_stimulation"

    if middle_slice_kwargs is not None:
        middle_indices = spontaneous.index[~outside]
        for index in middle_indices:
            start, end = slice_interval(
                spontaneous.at[index, "original_start"],
                spontaneous.at[index, "original_end"],
                middle_slice_kwargs,
            )
            spontaneous.at[index, "start"] = start
            spontaneous.at[index, "end"] = end
        spontaneous.loc[~outside, "selection_type"] = "middle_slice"

    return spontaneous.sort_values("start", kind="stable").reset_index(drop=True)


def split_windows(
    df: pd.DataFrame,
    n: int,
    id_col: str = "wid",
    start_col: str = "start",
    end_col: str = "end",
    new_id_col: str = "wid_split",
    copy_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Split each [start, end] window into n equal parts.

    Parameters
    ----------
    df : DataFrame with at least `start_col` and `end_col` (and optionally `id_col`)
    n : number of equal parts per window (>=1)
    id_col : column name of the original window id (optional)
    start_col, end_col : column names for window bounds
    new_id_col : name of the new unique id per split window
    copy_cols : columns to carry over; if None, carry all except start/end

    Returns
    -------
    DataFrame with the same columns as `copy_cols` plus:
        - start_col, end_col for each sub-interval
        - 'split_idx' (0..n-1)
        - new_id_col (e.g., "12_0", "12_1", ...)
        - 'duration' for the sub-interval
    """
    if n < 1:
        raise ValueError("n must be >= 1")

    if copy_cols is None:
        copy_cols = [c for c in df.columns if c not in (start_col, end_col)]

    out_rows = []
    for _, row in df.iterrows():
        start = float(row[start_col])
        end = float(row[end_col])
        edges = np.linspace(start, end, n + 1)  # avoids accumulation error
        for i in range(n):
            new_row = {
                start_col: float(edges[i]),
                end_col: float(edges[i + 1]),
                "split_idx": i,
                "duration": float(edges[i + 1] - edges[i]),
            }
            # carry over metadata
            for c in copy_cols:
                new_row[c] = row[c]
            # create a stable split id
            if id_col in df.columns:
                new_row[new_id_col] = f"{row[id_col]}_{i}"
            else:
                new_row[new_id_col] = f"{_}_{i}"
            out_rows.append(new_row)

    # order columns nicely
    cols_front = [new_id_col, id_col] if id_col in df.columns else [new_id_col]
    cols_front += ["split_idx", start_col, end_col, "duration"]
    # ensure all columns present
    all_cols = cols_front + [c for c in copy_cols if c not in cols_front]
    out = pd.DataFrame(out_rows)
    return out.reindex(columns=[c for c in all_cols if c in out.columns])


def first_stimulation_onset(
    stim_times: pd.DataFrame,
    *,
    spont_label: str = "spont",
) -> float:
    """Return the start of the first non-spontaneous interval in seconds.

    Args:
        stim_times: Raw or prepared stimulus table.
        spont_label: Pattern label identifying spontaneous intervals.

    Returns:
        Onset of the first stimulation.

    Raises:
        ValueError: If the table contains no stimulation interval.
    """
    prepared = prepare_stimulus_table(stim_times, spont_label=spont_label)
    stimulation = prepared.loc[~prepared["is_spont"], "start"]
    if stimulation.empty:
        raise ValueError("The stimulus table contains no stimulation interval.")
    return float(stimulation.min())


@dataclass(frozen=True)
class ExampleEvent:
    """One example time point shown in the population-rate and raster rows.

    Attributes:
        condition: Condition key (for example ``"0.08_6.0"``) used for color.
        onset_s: Alignment time on the recording clock, in seconds. For a
            stimulation example this is the stimulation onset; for a
            spontaneous example it is a burst onset chosen by the user.
        stim_interval_s: ``(start, end)`` of the stimulation in seconds, or
            ``None`` for spontaneous activity.
    """

    condition: str
    onset_s: float
    stim_interval_s: tuple[float, float] | None = None


def spontaneous_example(onset_s: float, *, condition: str = "spont_nan") -> ExampleEvent:
    """Create a spontaneous example aligned to a chosen burst onset.

    Args:
        onset_s: Burst onset on the recording clock, in seconds.
        condition: Condition key used for the marker color.

    Returns:
        Example without a stimulation interval.
    """
    return ExampleEvent(condition=condition, onset_s=float(onset_s))


def stimulation_example(
    stim_times: pd.DataFrame,
    pattern: Any,
    voltage: Any,
    presentation: int,
) -> ExampleEvent:
    """Create an example aligned to one presentation of a stimulation condition.

    Args:
        stim_times: Raw or prepared stimulus table.
        pattern: Stimulation pattern, for example ``"0.08"``.
        voltage: Stimulation voltage, for example ``6.0``.
        presentation: Zero-based index of the presentation in chronological
            order (``1`` is the second presentation of that condition).

    Returns:
        Example aligned to the stimulation onset, carrying its interval.

    Raises:
        IndexError: If the condition has fewer presentations.
    """
    rows = select_windows(
        stim_times,
        pattern=pattern,
        voltage=voltage,
        include_effective_cols=False,
    ).sort_values("start", kind="stable").reset_index(drop=True)
    if not 0 <= presentation < len(rows):
        raise IndexError(
            f"Condition ({pattern!r}, {voltage!r}) has {len(rows)} "
            f"presentations; index {presentation} is out of range."
        )
    start = float(rows.loc[presentation, "start"])
    end = float(rows.loc[presentation, "end"])
    return ExampleEvent(
        condition=condition_key(pattern, voltage),
        onset_s=start,
        stim_interval_s=(start, end),
    )
