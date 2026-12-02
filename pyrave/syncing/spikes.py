"""Reading sorted spike times from an export.

Two files are understood: the spikesonly h5 with one dataset per unit, and
the NWB file MEA X exports next to it (python -m meax.export), whose units
table holds the same spike trains under the same names.
"""

import logging
import os
import re
from dataclasses import dataclass

import h5py
import numpy as np

from ..utils.filename_parsing import parse_recid

log = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE = 50_000.0

# The sample counter of the MCS software is a signed 32 bit value. It runs from
# -2**31 to 2**31, so the span before it repeats is 2**32 samples.
COUNTER_SPAN_SAMPLES = 2 ** 32

UNIT_PATTERN = re.compile(r"Channel_(\d+)(?:_(\d+))?$")


@dataclass
class Spikes:
    """Spike times of one recording, in seconds on the MCS clock.

    units and times are index-synchronized: times[i] belongs to units[i].
    """

    path: str
    recid: int
    units: tuple[str, ...]
    times: tuple[np.ndarray, ...]
    sample_rate: float
    n_overflows: int = 0

    def __post_init__(self):
        if len(self.units) != len(self.times):
            raise ValueError(
                f"{self.path}: {len(self.units)} units but {len(self.times)} spike trains"
            )

    def __getitem__(self, unit: str) -> np.ndarray:
        return self.times[self.units.index(unit)]

    @property
    def n_units(self) -> int:
        return len(self.units)

    @property
    def n_spikes(self) -> int:
        return int(sum(train.size for train in self.times))

    @property
    def duration_s(self) -> float:
        return max((float(train[-1]) for train in self.times if train.size), default=0.0)

    def channel_of(self, unit: str) -> int:
        """Electrode number of a unit name, e.g. Channel_46_2 -> 46."""
        match = UNIT_PATTERN.match(unit)
        if match is None:
            raise ValueError(f"Not a unit name: {unit!r}")
        return int(match.group(1))


def unwrap_counter(times, span_s: float) -> tuple[np.ndarray, int]:
    """Removes counter overflows from a rising sequence of spike times.

    Steps below -span_s/2 count as an overflow and shift everything after them
    by span_s. Smaller backward steps are left unchanged.

    Returns the corrected times and the number of overflows found.
    """
    times = np.asarray(times, dtype=np.float64)
    if times.size < 2:
        return times.copy(), 0
    overflows = np.diff(times, prepend=times[0]) < -span_s / 2
    return times + span_s * np.cumsum(overflows), int(overflows.sum())


NWB_SUFFIX = ".nwb"


def _text(value) -> str:
    """A string read from an h5, which comes back as bytes."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def read_nwb_units(path: str) -> tuple[dict, float | None, str]:
    """Reads the units table of an NWB file as MEA X exports it.

    An NWB file is an h5 with a fixed layout, so it is read with h5py and
    needs no further package. The spike times of all units sit in one array
    (units/spike_times); units/spike_times_index holds where the train of
    each unit ends. The name of a unit is in units/unit_name, or is put
    together from units/channel and units/cluster.

    Returns the spike trains by unit name in seconds, the sample rate the
    file states for them (None if it states none), and its session id.
    """
    with h5py.File(path, "r") as handle:
        if "units" not in handle or "spike_times" not in handle["units"]:
            raise ValueError(f"{path}: no units table with spike times, "
                             f"is this an NWB export of sorted spikes?")
        units = handle["units"]
        times = np.asarray(units["spike_times"][()], dtype=np.float64)
        ends = np.asarray(units["spike_times_index"][()], dtype=np.int64)

        if "unit_name" in units:
            names = [_text(name) for name in units["unit_name"][()]]
        elif "channel" in units and "cluster" in units:
            names = [f"Channel_{int(channel)}_{int(cluster)}"
                     for channel, cluster in zip(units["channel"][()],
                                                 units["cluster"][()])]
        else:
            raise ValueError(
                f"{path}: the units carry neither a unit_name nor a channel "
                f"and cluster, so they cannot be told apart by electrode. "
                f"Export the recording with MEA X (python -m meax.export).")

        resolution = units["spike_times"].attrs.get("resolution")
        session = handle.get("general/session_id")
        session_id = _text(session[()]) if session is not None else ""

    starts = np.concatenate([[0], ends[:-1]])
    trains = {name: times[start:end]
              for name, start, end in zip(names, starts, ends)}
    if len(trains) != len(names):
        raise ValueError(f"{path}: unit names are not unique")
    sample_rate = None
    if resolution:
        # The file stores the sample interval; its inverse misses a whole
        # rate like 50000 Hz by a rounding error.
        sample_rate = 1.0 / float(resolution)
        if abs(sample_rate - round(sample_rate)) < 1e-6 * sample_rate:
            sample_rate = float(round(sample_rate))
    return trains, sample_rate, session_id


def load_spikes(path: str, sample_rate: float = DEFAULT_SAMPLE_RATE,
                unwrap: bool = True) -> Spikes:
    """Reads the sorted spikes of a recording.

    path is a spikesonly h5 export or the NWB file of MEA X (.nwb).

    In an h5 every dataset named Channel_<electrode>[_<unit>] is read as one
    spike train in seconds; in an NWB file every row of the units table is
    (see read_nwb_units). With unwrap=True the counter overflow of the MCS
    software is corrected. An NWB export is corrected already, there the
    correction finds nothing.

    The RecID is taken from the file name. An NWB file that is named
    otherwise is asked for its session id, which MEA X sets to the name of
    the recording.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Spike file not found: {path}")

    is_nwb = path.lower().endswith(NWB_SUFFIX)
    found_trains = {}
    recid = parse_recid(os.path.basename(path))
    if is_nwb:
        found_trains, stated_rate, session_id = read_nwb_units(path)
        sample_rate = stated_rate or sample_rate
        if recid is None:
            recid = parse_recid(session_id)
    if recid is None:
        raise ValueError(f"No RecID in filename: {os.path.basename(path)}")

    span_s = COUNTER_SPAN_SAMPLES / sample_rate
    log.info(f"Reading spikes {os.path.basename(path)}")

    if not is_nwb:
        # Only what is named like a unit is read; an h5 may hold other things.
        with h5py.File(path, "r") as handle:
            found_trains = {name: (handle[name][()]
                                   if UNIT_PATTERN.match(name) else None)
                            for name in handle.keys()}

    units, trains, n_overflows, skipped = [], [], 0, []
    for name in sorted(found_trains):
        if UNIT_PATTERN.match(name) is None:
            skipped.append(name)
            continue
        train = np.asarray(found_trains[name], dtype=np.float64).ravel()
        if unwrap:
            train, found = unwrap_counter(train, span_s)
            n_overflows += found
        units.append(name)
        trains.append(train)

    if not units:
        raise ValueError(f"{path}: no Channel_* " +
                         ("units found" if is_nwb else "datasets found"))
    if skipped:
        log.warning(f"{os.path.basename(path)}: ignored {len(skipped)} dataset(s) "
                    f"that are not units: {skipped[:5]}")

    spikes = Spikes(path=path, recid=recid, units=tuple(units), times=tuple(trains),
                    sample_rate=sample_rate, n_overflows=n_overflows)
    log.info(f"RecID {spikes.recid}: {spikes.n_units} units, {spikes.n_spikes} spikes, "
             f"last at {spikes.duration_s / 3600:.2f} h, {n_overflows} counter overflow(s)")
    return spikes
