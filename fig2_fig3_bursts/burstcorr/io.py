"""Loading of spike-time files and of stimulus-interval tables."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ndpaper import nwb

NWB_SUFFIX = ".nwb"

#: Longest spontaneous interval (s). Longer stretches without stimulation are
#: divided into equal parts no longer than this, as in the interval table of
#: the example recording.
SPONT_MAX_S = 300.0


def load_spike_times(path: str | Path) -> dict[str, np.ndarray]:
    """Load spike times of all units of a recording.

    Two file formats are read:

    - An HDF5 file with one dataset per unit (``*_spikesonly.h5``). Dataset
      names are used as unit identifiers.
    - The NWB file of the recording (``*.nwb``), whose units table holds the
      same spike trains under the same names; it is read by
      :func:`ndpaper.nwb.read_units`.

    Args:
        path: HDF5 file whose root contains one one-dimensional dataset per
            unit, or NWB file with a units table. In both, values are spike
            times on the recording's absolute time axis, in seconds.

    Returns:
        Mapping from unit identifier to a one-dimensional float array of
        spike times, in the order stored in the file.

    Raises:
        ValueError: If a unit contains negative spike times, which indicates
            uncorrected timestamp wrap-around in the export.
    """
    if str(path).lower().endswith(NWB_SUFFIX):
        stored = nwb.read_units(path)
    else:
        with h5py.File(path, "r") as handle:
            stored = {unit: handle[unit][()] for unit in handle}

    spikes: dict[str, np.ndarray] = {}
    for unit, values in stored.items():
        times = np.asarray(values, dtype=float).reshape(-1)
        if np.any(times < 0):
            raise ValueError(
                f"Unit {unit!r} in {path} contains negative spike times."
            )
        spikes[unit] = times
    return spikes


def _read_nwb_stimulus_blocks(path: str | Path) -> pd.DataFrame:
    """Read the table of stimulation blocks of an NWB file.

    The file holds one row per stimulation block
    (:func:`ndpaper.nwb.read_blocks`): ``start_time`` and ``stop_time`` in
    seconds on the clock of the spike times, the ``voltage`` of the LED
    driver, and the fraction of lit LEDs as measured (``coverage``) and as
    stated in the recording name (``coverage_nominal``).
    """
    blocks = nwb.read_blocks(path)
    return pd.DataFrame({
        "start": blocks["start_time"].astype(float),
        "end": blocks["stop_time"].astype(float),
        "voltage": blocks["voltage"].astype(float),
        "coverage": blocks["coverage"].astype(float),
        "coverage_nominal": blocks["coverage_nominal"].astype(float),
        "block": blocks["block"].astype(int),
        "sequence": blocks["sequence"].astype(int),
        "kind": blocks["kind"],
    })


def _spontaneous_parts(start: float, end: float, max_s: float | None) -> list[tuple[float, float]]:
    """Divide a stretch without stimulation into equal spontaneous intervals."""
    if end <= start:
        return []
    count = 1 if max_s is None else max(1, math.ceil((end - start) / max_s))
    edges = np.linspace(start, end, count + 1)
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def stimulus_table_from_blocks(
    blocks: pd.DataFrame,
    recording_end_s: float,
    *,
    spont_label: str = "spont",
    spont_max_s: float | None = SPONT_MAX_S,
    filename: str | None = None,
) -> pd.DataFrame:
    """Build the stimulus-interval table from stimulation blocks.

    Each block becomes one stimulation interval. Its ``pattern`` is the
    fraction of lit LEDs: the value stated in the recording name
    (``coverage_nominal``), or the measured coverage rounded to two decimals
    where the name states none. The time before, between and after the
    blocks is filled with spontaneous intervals, from zero to
    ``recording_end_s``.

    Args:
        blocks: One row per stimulation block with ``start``, ``end``,
            ``voltage``, ``coverage`` and ``coverage_nominal``. Further
            columns are retained on the stimulation rows.
        recording_end_s: End of the recording in seconds.
        spont_label: Pattern label of spontaneous intervals.
        spont_max_s: Longest spontaneous interval in seconds. A longer
            stretch without stimulation is divided into the smallest number
            of equal parts that are no longer than this. ``None`` keeps every
            stretch as one interval.
        filename: Value of the ``filename`` column.

    Returns:
        Chronological table with ``filename``, ``start``, ``end``,
        ``voltage``, ``pattern``, ``is_spont``, ``wid`` and the remaining
        block columns. Intervals are half-open, ``[start, end)``.

    Raises:
        ValueError: If blocks overlap, end after the recording, or carry no
            voltage.
    """
    if spont_max_s is not None and spont_max_s <= 0:
        raise ValueError("spont_max_s must be positive or None.")
    blocks = blocks.sort_values("start", kind="stable").reset_index(drop=True)
    unknown = int(blocks["voltage"].isna().sum())
    if unknown:
        raise ValueError(
            f"The voltage of {unknown} of {len(blocks)} stimulation blocks is "
            "not known. It is not part of the LED log; add it from the table "
            "of conditions of the recording: python -m meax.export <file.nwb> "
            "--conditions <table.csv>"
        )
    if (blocks["end"] <= blocks["start"]).any():
        raise ValueError("Stimulation blocks contain intervals with end <= start.")
    if (blocks["start"].to_numpy()[1:] < blocks["end"].to_numpy()[:-1]).any():
        raise ValueError("Stimulation blocks overlap.")
    if len(blocks) and blocks["end"].iloc[-1] > recording_end_s:
        raise ValueError(
            f"The last stimulation block ends at {blocks['end'].iloc[-1]:.3f} s, "
            f"after the end of the recording ({recording_end_s:.3f} s)."
        )

    nominal = blocks["coverage_nominal"].where(
        blocks["coverage_nominal"].notna(), blocks["coverage"].round(2)
    )
    extra = [column for column in blocks.columns
             if column not in ("start", "end", "voltage", "coverage_nominal")]
    rows, cursor = [], 0.0
    for index, block in blocks.iterrows():
        for start, end in _spontaneous_parts(cursor, float(block["start"]), spont_max_s):
            rows.append({"start": start, "end": end, "pattern": spont_label, "is_spont": True})
        rows.append({
            "start": float(block["start"]), "end": float(block["end"]),
            "voltage": float(block["voltage"]), "pattern": f"{nominal.iloc[index]:g}",
            "is_spont": False, **{column: block[column] for column in extra},
        })
        cursor = float(block["end"])
    for start, end in _spontaneous_parts(cursor, float(recording_end_s), spont_max_s):
        rows.append({"start": start, "end": end, "pattern": spont_label, "is_spont": True})

    table = pd.DataFrame(
        rows, columns=["start", "end", "voltage", "pattern", "is_spont", *extra]
    )
    table.insert(0, "filename", filename)
    table.insert(table.columns.get_loc("is_spont") + 1, "wid", np.arange(len(table)))
    return table


def load_stimulus_table(
    path: str | Path,
    *,
    spont_label: str = "spont",
    spont_max_s: float | None = SPONT_MAX_S,
    recording_end_s: float | None = None,
) -> pd.DataFrame:
    """Load the stimulus-interval table of a recording.

    Two sources are read:

    - A CSV file with one row per interval (``start``, ``end``, ``pattern``,
      ``voltage``). It is returned as stored; the remaining arguments are
      not used.
    - The NWB file of the recording (``*.nwb``). Its stimulation
      blocks become the stimulation intervals and the time around them the
      spontaneous intervals, see :func:`stimulus_table_from_blocks`.

    Args:
        path: CSV interval table, or NWB file with stimulation blocks.
        spont_label: Pattern label of spontaneous intervals (NWB only).
        spont_max_s: Longest spontaneous interval in seconds (NWB only).
        recording_end_s: End of the recording in seconds (NWB only). By
            default it is read from the observation interval of the units.

    Returns:
        Interval table accepted by the analysis functions.

    Raises:
        ValueError: If an NWB file holds no stimulation blocks, does not
            know their voltage, or does not state the end of the recording.
    """
    if not str(path).lower().endswith(NWB_SUFFIX):
        return pd.read_csv(path)

    blocks = _read_nwb_stimulus_blocks(path)
    if recording_end_s is None:
        recording_end_s = nwb.recording_end(path)
    if recording_end_s is None:
        raise ValueError(
            f"{path} does not state the end of the recording; pass recording_end_s."
        )
    return stimulus_table_from_blocks(
        blocks,
        recording_end_s,
        spont_label=spont_label,
        spont_max_s=spont_max_s,
        filename=Path(path).name,
    )
