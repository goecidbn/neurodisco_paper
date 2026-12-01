"""Loading of spike-time files and of stimulus-interval tables."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

NWB_SUFFIX = ".nwb"

#: Path of the table of stimulation blocks in an NWB file exported by MEA X.
NWB_STIMULUS_BLOCKS = "intervals/stimulus_blocks"

#: Longest spontaneous interval (s). Longer stretches without stimulation are
#: divided into equal parts no longer than this, as in the interval table of
#: the example recording.
SPONT_MAX_S = 300.0


def _text(value) -> str:
    """Return a string read from an HDF5 file, which arrives as bytes."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _read_nwb_units(handle: h5py.File, path: str | Path) -> dict[str, np.ndarray]:
    """Read the units table of an NWB file.

    An NWB file is an HDF5 file with a fixed layout, so it is read with h5py
    and needs no further package. The spike times of all units are stored in
    one array (``units/spike_times``); ``units/spike_times_index`` holds the
    position at which the spike train of each unit ends. Units are named by
    ``units/unit_name`` (written by the MEA X export as
    ``Channel_<electrode>_<cluster>``), by ``units/channel`` and
    ``units/cluster`` if there is no such column, and by ``units/id``
    otherwise.
    """
    if "units" not in handle or "spike_times" not in handle["units"]:
        raise ValueError(f"{path} contains no units table with spike times.")
    units = handle["units"]
    times = np.asarray(units["spike_times"][()], dtype=float).reshape(-1)
    ends = np.asarray(units["spike_times_index"][()], dtype=np.int64)
    starts = np.concatenate([[0], ends[:-1]])

    if "unit_name" in units:
        names = [_text(name) for name in units["unit_name"][()]]
    elif "channel" in units and "cluster" in units:
        names = [
            f"Channel_{int(channel)}_{int(cluster)}"
            for channel, cluster in zip(units["channel"][()], units["cluster"][()])
        ]
    else:
        names = [f"unit_{int(unit_id)}" for unit_id in units["id"][()]]
    if len(set(names)) != len(names):
        raise ValueError(f"Unit names in {path} are not unique.")

    return {
        name: times[start:end] for name, start, end in zip(names, starts, ends)
    }


def load_spike_times(path: str | Path) -> dict[str, np.ndarray]:
    """Load spike times of all units of a recording.

    Two file formats are read:

    - An HDF5 file with one dataset per unit (``*_spikesonly.h5``). Dataset
      names are used as unit identifiers.
    - The NWB file written by the MEA X export next to it (``*.nwb``), whose
      units table holds the same spike trains under the same names.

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
    with h5py.File(path, "r") as handle:
        if str(path).lower().endswith(NWB_SUFFIX):
            stored = _read_nwb_units(handle, path)
        else:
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


def _read_nwb_stimulus_blocks(handle: h5py.File, path: str | Path) -> pd.DataFrame:
    """Read the table of stimulation blocks of an NWB file.

    The MEA X export writes one row per stimulation block to
    ``intervals/stimulus_blocks``: ``start_time`` and ``stop_time`` in
    seconds on the clock of the spike times, the ``voltage`` of the LED
    driver, and the fraction of lit LEDs as measured (``coverage``) and as
    stated in the recording name (``coverage_nominal``).
    """
    if NWB_STIMULUS_BLOCKS not in handle:
        raise ValueError(
            f"{path} contains no stimulation blocks ({NWB_STIMULUS_BLOCKS}). "
            "They are written with the synced stimulus: python -m meax.export "
            "<file.nwb> --stimulus <RecID-n.npz>"
        )
    group = handle[NWB_STIMULUS_BLOCKS]
    count = group["start_time"].shape[0]

    def column(name, default):
        if name not in group:
            return np.full(count, default)
        values = group[name][()]
        if values.dtype == object:
            return np.array([_text(value) for value in values], dtype=object)
        return values

    return pd.DataFrame({
        "start": np.asarray(group["start_time"][()], dtype=float),
        "end": np.asarray(group["stop_time"][()], dtype=float),
        "voltage": np.asarray(column("voltage", np.nan), dtype=float),
        "coverage": np.asarray(column("coverage", np.nan), dtype=float),
        "coverage_nominal": np.asarray(column("coverage_nominal", np.nan), dtype=float),
        "block": np.asarray(column("block", -1), dtype=int),
        "sequence": np.asarray(column("sequence", -1), dtype=int),
        "kind": column("kind", ""),
    })


def _recording_end(handle: h5py.File) -> float | None:
    """Return the end of the recording stored with the units, if any."""
    if "units" in handle and "obs_intervals" in handle["units"]:
        observed = np.asarray(handle["units"]["obs_intervals"][()], dtype=float)
        if observed.size:
            return float(observed.max())
    return None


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
    - The NWB file written by the MEA X export (``*.nwb``). Its stimulation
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

    with h5py.File(path, "r") as handle:
        blocks = _read_nwb_stimulus_blocks(handle, path)
        if recording_end_s is None:
            recording_end_s = _recording_end(handle)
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
