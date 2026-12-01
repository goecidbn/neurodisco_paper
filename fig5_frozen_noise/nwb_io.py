"""The recording of a panel, read from its NWB file in the shapes the panel scripts use.

The panel scripts were written for the files of the tools before MEA X and
pyrave: one dataset of spike times per unit (``<base>_spikesonly.h5``), the
frames of the LED log (``..._only-de_corrected.npz``), the stimulation blocks
with their voltage (``..._grouped-handshake.csv``) and the frames the LED log
lost (``..._only-de_correction_log.csv``). The NWB file of a recording holds
all of it. ``load_nwb_to_dict`` and ``load_nwb_stimulus`` return it in the
shapes of those files, so the code after loading stayed as it was.

The NWB file itself is read by ``ndpaper.nwb``.
"""

import h5py
import numpy as np
import pandas as pd

from ndpaper.nwb import UNITS, read_blocks, read_frames, read_units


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
        dict: {unit name: spike times in seconds}.
    """
    with h5py.File(filename, 'r') as f:
        if UNITS in f and 'spike_times' in f[UNITS] and 'unit_name' not in f[UNITS]:
            raise ValueError(
                f"{filename} has no units/unit_name column, so its units "
                "cannot be matched to Channel_<electrode>_<cluster>. Export "
                "the recording with MEA X (python -m meax.export)."
            )
    return read_units(filename)


def load_nwb_stimulus(filename, load_patterns=False):
    """
    Loads the frames and the stimulation blocks of an NWB file.

    The NWB file holds the start of every frame in seconds on the clock of the
    spikes (``stimulus/presentation/StimulusPatterns/timestamps``), one row
    per stimulation block (``intervals/stimulus_blocks``) and a mark on the
    frames the LED log lost (``stimulus/presentation/StimulusFrameValid``).
    They are returned the way the panel scripts read them from the files of
    the tools before pyrave, so the code after loading stays the same:

    led_data: what ``np.load(<base>_only-de_corrected.npz)`` gives, for the
        frames the LED log holds.
        'timestamps': start of every such frame in microseconds.
        'patterns': the 32 bytes of every such frame if load_patterns is set,
            else None (the panel scripts do not use them).

    handshake_df: the columns read from ``<base>_grouped-handshake.csv``, one
        row per stimulation block.
        'first_pattern_index': index of the first frame of the block in
            'timestamps'.
        'voltage': voltage of the LED driver.
        'percentage': share of lit LEDs as text, e.g. '8%' (the coverage stated
            in the name of the recording, else the measured one).
        'pattern': number of the frozen pattern. It is the pattern name of the
            table of conditions the NWB file got its voltages from; with the
            grouped-handshake csv as that table these are the numbers the
            scripts know. If the file holds no such names, the patterns of
            each percentage are numbered from 0 in the order they first appear
            (blocks that showed the same frames share a number).
        'handshake_num': number of the block, from 0.
        'start_time', 'stop_time': the block in seconds.

    index_offset: the 'index_offset' column of
        ``<base>_only-de_correction_log.csv``, one entry per frame of
        'timestamps': minus the number of frames the LED log lost before this
        frame within its block. The scripts shift the spikes by it, so that
        repeats of a frozen pattern stay aligned frame by frame after a lost
        frame.

    The frames the LED log lost: pyrave keeps their place in the NWB file,
    since the recorder saw them, and repeats the frame before. The tools
    before pyrave left them out. They are left out here as well, which is
    what makes 'timestamps', 'first_pattern_index' and 'index_offset' mean
    what they mean in the three files. An NWB file that does not mark its
    lost frames gives all frames and an index_offset of zero.

    One difference remains: the frames hold no handshake lines, so a block
    starts at its 'first_pattern_index' and nothing has to be skipped.

    Args:
        filename (str): Name of the NWB file to load.
        load_patterns (bool): Also load the frames themselves.

    Returns:
        tuple: (led_data, handshake_df, index_offset)
    """
    frames = read_frames(filename, patterns=load_patterns)
    seconds, logged, patterns = frames['seconds'], frames['valid'], frames['patterns']
    table = {name: column.to_numpy() for name, column in read_blocks(filename).items()}

    voltage = np.asarray(table['voltage'], dtype=float)
    if np.isnan(voltage).any():
        raise ValueError(
            f"{filename} does not know the voltage of {int(np.isnan(voltage).sum())} "
            f"of {len(voltage)} stimulation blocks. The voltage is not part of "
            "the LED log; add it from the table of conditions of the recording "
            "(e.g. its grouped-handshake csv): python -m meax.export <file.nwb> "
            "--conditions <table.csv>"
        )

    # Leave out the frames the LED log lost. What stays is counted anew, and
    # every frame remembers how many were lost before it in its block.
    position = np.cumsum(logged) - 1               # index of a frame among those kept
    lost_before = np.zeros(len(seconds), dtype=np.int64)
    first_pattern_index = []
    for first, count in zip(table['first_frame'].astype(np.int64), table['n_frames'].astype(np.int64)):
        in_block = slice(first, first + count)
        lost_before[in_block] = np.cumsum(~logged[in_block])
        kept = np.flatnonzero(logged[in_block])
        if not len(kept):
            raise ValueError(f"{filename}: the LED log holds no frame of the block starting at frame {first}.")
        first_pattern_index.append(int(position[first + kept[0]]))
    index_offset = -lost_before[logged]

    coverage = np.where(np.isnan(table['coverage_nominal']), table['coverage'],
                        table['coverage_nominal'])
    percentage = [f"{int(round(value * 100))}%" for value in coverage]

    labels = [str(label).strip() for label in table['pattern_label']]
    if labels and all(label.isdigit() for label in labels):
        pattern = [int(label) for label in labels]
    else:
        # number the patterns of each percentage in the order they first appear
        seen = {}
        pattern = []
        for pct, sequence in zip(percentage, table['sequence']):
            known = seen.setdefault(pct, {})
            pattern.append(known.setdefault(int(sequence), len(known)))

    handshake_df = pd.DataFrame({
        'first_pattern_index': first_pattern_index,
        'voltage': voltage,
        'pattern': pattern,
        'percentage': percentage,
        'handshake_num': np.asarray(table['block'], dtype=np.int64) - 1,
        'start_time': np.asarray(table['start_time'], dtype=float),
        'stop_time': np.asarray(table['stop_time'], dtype=float),
    })
    # whole microseconds, as in the npz: dividing by 1e6 gives the stored seconds
    led_data = {
        'timestamps': np.round(seconds[logged] * 1e6).astype(np.int64),
        'patterns': None if patterns is None else patterns[logged],
    }
    return led_data, handshake_df, index_offset
