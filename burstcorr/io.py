"""Loading of spike-time files."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


def load_spike_times(path: str | Path) -> dict[str, np.ndarray]:
    """Load spike times from an HDF5 file with one dataset per unit.

    Args:
        path: HDF5 file whose root contains one one-dimensional dataset per
            unit. Dataset names are used as unit identifiers; values are spike
            times on the recording's absolute time axis, in seconds.

    Returns:
        Mapping from unit identifier to a one-dimensional float array of
        spike times, in the order stored in the file.

    Raises:
        ValueError: If a dataset contains negative spike times, which indicates
            uncorrected timestamp wrap-around in the export.
    """
    spikes: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as handle:
        for unit in handle:
            times = np.asarray(handle[unit][()], dtype=float).reshape(-1)
            if np.any(times < 0):
                raise ValueError(
                    f"Unit {unit!r} in {path} contains negative spike times."
                )
            spikes[unit] = times
    return spikes
