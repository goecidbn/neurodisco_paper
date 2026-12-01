"""Reading the NWB file of a recording.

Every figure reads its recording from one NWB file. The file holds

    units                                       the sorted units and their spike times
    stimulus/presentation/StimulusPatterns      every frame the LED panel showed
    stimulus/presentation/StimulusFrameValid    False for frames the LED log lost
    intervals/stimulus_blocks                   one row per stimulation block

All times are in seconds from the start of the recording, on one clock.
data/README.md describes the layout in full and says how such a file is made.

An NWB file is an HDF5 file with a fixed layout, so h5py is all that is
needed to read it. This module is the only place that knows the layout: the
figure folders turn what it returns into the shapes their code works with.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

UNITS = "units"
FRAMES = "stimulus/presentation/StimulusPatterns"
VALID = "stimulus/presentation/StimulusFrameValid"
BLOCKS = "intervals/stimulus_blocks"

#: Columns of the block table a file may lack, and what stands in for them.
BLOCK_DEFAULTS = {
    "block": -1,
    "first_frame": -1,
    "n_frames": 0,
    "sequence": -1,
    "voltage": np.nan,
    "coverage": np.nan,
    "coverage_nominal": np.nan,
    "kind": "",
    "pattern_label": "",
}


def _text(value) -> str:
    """A string read from an HDF5 file arrives as bytes."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def read_units(path: str | Path) -> dict[str, np.ndarray]:
    """Spike times of all units, in seconds, in the order stored.

    The spike times of all units are stored in one array
    (``units/spike_times``); ``units/spike_times_index`` holds the position
    at which the spike train of each unit ends. Units are named by
    ``units/unit_name`` (``Channel_<electrode>_<cluster>``), by
    ``units/channel`` and ``units/cluster`` if there is no such column, and
    by ``units/id`` otherwise.

    Raises:
        ValueError: If the file has no units table, or two units share a name.
    """
    with h5py.File(path, "r") as handle:
        if UNITS not in handle or "spike_times" not in handle[UNITS]:
            raise ValueError(f"{path} contains no units table with spike times.")
        units = handle[UNITS]
        times = np.asarray(units["spike_times"][()], dtype=float).reshape(-1)
        ends = np.asarray(units["spike_times_index"][()], dtype=np.int64)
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

    starts = np.concatenate([[0], ends[:-1]])
    return {name: times[start:end] for name, start, end in zip(names, starts, ends)}


def recording_end(path: str | Path) -> float | None:
    """End of the recording in seconds, as stored with the units, if at all."""
    with h5py.File(path, "r") as handle:
        if UNITS in handle and "obs_intervals" in handle[UNITS]:
            observed = np.asarray(handle[UNITS]["obs_intervals"][()], dtype=float)
            if observed.size:
                return float(observed.max())
    return None


def read_blocks(path: str | Path) -> pd.DataFrame:
    """The table of stimulation blocks, one row per block.

    Columns, named as in the file:

        start_time, stop_time   the block in seconds
        block                   number of the block, from 1
        first_frame, n_frames   its frames in StimulusPatterns
        sequence                blocks that showed the same frames share a number
        voltage                 voltage of the LED driver (NaN where not known)
        coverage                share of lit LEDs as measured
        coverage_nominal        the same as stated in the name of the recording
        kind                    e.g. "poisson"
        pattern_label           name of the pattern in the table of conditions

    A column the file lacks is filled as ``BLOCK_DEFAULTS`` says; further
    columns of the file are returned as well.

    Raises:
        ValueError: If the file holds no stimulation blocks.
    """
    with h5py.File(path, "r") as handle:
        if BLOCKS not in handle:
            raise ValueError(
                f"{path} contains no stimulation blocks ({BLOCKS}). They are "
                "written with the synced stimulus: python -m meax.export "
                "<file.nwb> --stimulus <RecID-n.npz>"
            )
        group = handle[BLOCKS]
        stored = {
            name: group[name][()]
            for name in group
            if isinstance(group[name], h5py.Dataset) and name != "id"
        }

    count = len(stored["start_time"])
    table = {}
    for name in ("start_time", "stop_time", *BLOCK_DEFAULTS, *stored):
        if name in table:
            continue
        values = stored.get(name)
        if values is None:
            values = np.full(count, BLOCK_DEFAULTS[name])
        elif values.dtype == object or values.dtype.kind in "SU":
            values = np.array([_text(value) for value in values], dtype=object)
        if len(values) == count:        # leaves out the index of a ragged column
            table[name] = values
    return pd.DataFrame(table)


def read_frames(path: str | Path, patterns: bool = False) -> dict:
    """The frames the LED panel showed.

    Returns a dictionary with

        seconds     start of every frame in seconds
        valid       False for a frame the LED log lost (the recorder saw it,
                    so it keeps its place and repeats the frame before); all
                    True if the file does not mark such frames
        patterns    with ``patterns=True`` the 256 LEDs of every frame as 32
                    bytes (LED 0 is the lowest bit of byte 0), else None

    Raises:
        ValueError: If the file holds no stimulus.
    """
    with h5py.File(path, "r") as handle:
        if FRAMES not in handle:
            raise ValueError(
                f"{path} holds no synced stimulus ({FRAMES}). Add it with "
                "MEA X: python -m meax.export <file.nwb> --stimulus <RecID-n.npz>"
            )
        seconds = np.asarray(handle[FRAMES]["timestamps"][()], dtype=float)
        valid = np.ones(len(seconds), dtype=bool)
        if VALID in handle:
            valid = np.asarray(handle[VALID]["data"][()]).astype(bool)
        packed = None
        if patterns:
            frames = np.asarray(handle[FRAMES]["data"][()], dtype=np.uint8)
            packed = np.packbits(frames.reshape(len(frames), -1), axis=1, bitorder="little")
    return {"seconds": seconds, "valid": valid, "patterns": packed}


def session_id(path: str | Path) -> str:
    """Name of the recording the file was exported from ('' if not stored)."""
    with h5py.File(path, "r") as handle:
        if "general/session_id" in handle:
            return _text(handle["general/session_id"][()])
        if "session_id" in handle:
            return _text(handle["session_id"][()])
    return ""
