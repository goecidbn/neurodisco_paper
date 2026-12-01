"""Reading the spike times of a recording from the NWB file exported by MEA X.

MEA X writes two files with the same units for a sorted recording
(``python -m meax.export <store.zarr>``):

    <base>_spikesonly.h5    one dataset of spike times per unit
    <base>.nwb              NWB file; the units are a table

The panel scripts read the first one with ``load_h5_to_dict``.
``load_nwb_to_dict`` returns the same dictionary from the second one, so a
script can be pointed at either by its ``spike_format`` setting.

An NWB file is an HDF5 file with a fixed layout, so h5py is all that is needed.
"""

import h5py
import numpy as np


def _text(value):
    """A string read from an HDF5 file arrives as bytes."""
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def load_nwb_to_dict(filename):
    """
    Loads the units of an NWB file and converts them into a dictionary.

    The spike times of all units are stored in one array
    (``units/spike_times``); ``units/spike_times_index`` holds the position at
    which the spike train of each unit ends. The units are named by
    ``units/unit_name`` (``Channel_<electrode>_<cluster>``, as the datasets of
    the spikesonly h5).

    Spike times exported by MEA X are in seconds from the start of the
    recording and are already corrected for the overflow of the sample
    counter, so ``fix_spike_times_shift`` finds nothing to fix in them.

    Args:
        filename (str): Name of the NWB file to load.

    Returns:
        dict: {unit name: spike times in seconds}, like ``load_h5_to_dict``.
    """
    with h5py.File(filename, 'r') as f:
        if 'units' not in f or 'spike_times' not in f['units']:
            raise ValueError(f"{filename} has no units table with spike times.")
        units = f['units']
        if 'unit_name' not in units:
            raise ValueError(
                f"{filename} has no units/unit_name column, so its units "
                "cannot be matched to Channel_<electrode>_<cluster>. Export "
                "the recording with MEA X (python -m meax.export)."
            )
        times = np.asarray(units['spike_times'][()], dtype=float)
        ends = np.asarray(units['spike_times_index'][()], dtype=np.int64)
        names = [_text(name) for name in units['unit_name'][()]]

    starts = np.concatenate([[0], ends[:-1]])
    return {name: times[start:end] for name, start, end in zip(names, starts, ends)}
