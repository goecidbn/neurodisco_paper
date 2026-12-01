"""Loading of spike-time files."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

NWB_SUFFIX = ".nwb"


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
