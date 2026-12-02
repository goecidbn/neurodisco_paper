"""The arrays an analysis works on, taken from an export and a selection.

This is the only place that knows about exports. Everything downstream takes
plain arrays, so that any step can be run on data from anywhere.

    from pyrave.stim import classify_blocks, select_kind
    from pyrave.rfanalysis import binned

    kinds = classify_blocks(export)
    data = binned(export, select_kind(kinds, "poisson"))

    data.stim        (T, 16, 16) uint8   what was on the panel
    data.counts      (U, T) int32        spikes of each unit in each bin
    data.times       (T,) int64          bin start, MCS microseconds

One bin per stimulus frame by default. bin_us splits every frame into shorter
bins that repeat its picture:

    data = binned(export, selection, bin_us=10_000)      # 10 ms bins

Frames do not all last the same time, so the bins of a frame are its own
duration divided evenly rather than a grid laid over the whole recording. Bin
edges therefore always fall on frame boundaries.

Repeated pictures are not independent observations. The STA takes that into
account through n_eff, a cycle shift null is unaffected because it rotates the
spike train rather than assuming independence, and a model fitted bin by bin
will report a far too small standard error unless it is told about it.
"""

import logging
from dataclasses import dataclass, field

import numpy as np

from ..stim.panel import decode
from ..stim.selection import Selection, select_all
from ..syncing.export import unit_spikes

log = logging.getLogger(__name__)

US_PER_S = 1e6


@dataclass(frozen=True)
class Binned:
    """One stimulus bin per column, one unit per row."""

    recid: int
    units: tuple[str, ...]
    stim: np.ndarray            # (T, 16, 16) uint8
    counts: np.ndarray          # (U, T) int32
    times: np.ndarray           # (T,) int64, MCS microseconds
    durations: np.ndarray       # (T,) int64, how long each bin lasted
    ranges: tuple[tuple[int, int], ...]   # which export frames went in
    valid: np.ndarray           # (T,) bool, False where a pattern was carried
    frame: np.ndarray = field(default=None, repr=False)   # (T,) which frame
    bin_us: int | None = None   # None for one bin per frame

    @property
    def n_frames(self) -> int:
        """The number of bins, which is the number of frames by default."""
        return self.stim.shape[0]

    @property
    def n_units(self) -> int:
        return len(self.units)

    @property
    def seconds(self) -> np.ndarray:
        return self.times / US_PER_S

    @property
    def stretches(self) -> tuple[tuple[int, int], ...]:
        """The stretches of the arrays that are continuous in time.

        One per selected range. Anything that looks across bins, a lag or a
        cyclic rotation, has to stay inside one of them.
        """
        lengths = [int(np.count_nonzero(self._range_of_bin() == number))
                   for number in range(len(self.ranges))]
        bounds, offset = [], 0
        for length in lengths:
            bounds.append((offset, offset + length))
            offset += length
        return tuple(bounds)

    def _range_of_bin(self) -> np.ndarray:
        """(T,) which of the selected ranges each bin came from."""
        if self.frame is None:
            lengths = [last - first for first, last in self.ranges]
            return np.repeat(np.arange(len(lengths)), lengths)
        edges = np.cumsum([last - first for first, last in self.ranges])
        return np.searchsorted(edges, self.frame, side="right")

    def unit(self, name) -> int:
        """The row of one unit, by name or by number."""
        return self.units.index(name) if isinstance(name, str) else int(name)

    def with_units(self, units) -> "Binned":
        """The same bins, but only the named units.

        The stimulus is shared, so only the rows of counts are picked.
        """
        rows = [self.unit(name) for name in units]
        return Binned(**{**self.__dict__,
                         "units": tuple(self.units[row] for row in rows),
                         "counts": self.counts[rows]})

    def loud(self, min_spikes: int = 1) -> "Binned":
        """The same bins, without the units that stayed below min_spikes.

        An average over no spike is undefined, so a unit that never fired in
        the selected bins cannot have an STA at all.
        """
        totals = self.counts.sum(axis=1)
        keep = [row for row in range(self.n_units) if totals[row] >= min_spikes]
        if len(keep) < self.n_units:
            log.info(f"{self.n_units - len(keep)} unit(s) below {min_spikes} "
                     f"spike(s) left out of {self.n_units}")
        return self.with_units(keep)

    def rate(self, unit=0) -> float:
        """Spikes per second of one unit over the selected bins."""
        seconds = float(self.durations.sum()) / US_PER_S
        return float(self.counts[self.unit(unit)].sum()) / seconds if seconds else 0.0

    @property
    def bins_per_frame(self) -> float:
        """How many bins one stimulus frame was split into."""
        if self.frame is None:
            return 1.0
        return float(len(self.frame)) / max(len(np.unique(self.frame)), 1)

    def __str__(self) -> str:
        # bin_us is what was asked for, not what the bins last: a frame is
        # divided into a whole number of bins, so 10 ms of 62.5 ms gives six
        # bins of 10.42 ms. Saying the asked for number alone has misled a
        # reader into writing it down as the real one.
        if self.bin_us is None:
            grid = "one bin per frame"
        else:
            grid = (f"{float(np.median(self.durations)) / 1000:.2f} ms bins, "
                    f"{self.bins_per_frame:g} per frame, "
                    f"asked for {self.bin_us / 1000:g} ms")
        return (f"RecID {self.recid}: {self.n_frames} bins, {grid}, "
                f"{self.n_units} unit(s), "
                f"{float(self.durations.sum()) / US_PER_S / 3600:.3f} h")


def _frame_durations(export, ranges) -> np.ndarray:
    """How long each selected frame lasted, in microseconds.

    The last frame of a block ends where the stop handshake begins, and that
    time is not a frame itself.
    """
    times = export["time_mcs"]
    bounds = export["blocks"][:]
    ends = (export["block_end_us"][:] if "block_end_us" in export
            else np.array([times[min(int(stop), times.shape[0] - 1)]
                           for _, stop in bounds]))

    pieces = []
    for first, last in ranges:
        inside = np.asarray(times[first:last], dtype=np.int64)
        after = None
        for number, (start, stop) in enumerate(bounds):
            if start <= first < stop:
                after = int(ends[number]) if last >= stop else int(times[last])
                break
        if after is None:
            after = int(times[min(last, times.shape[0] - 1)])
        pieces.append(np.diff(np.append(inside, after)))
    return (np.concatenate(pieces) if pieces
            else np.empty(0, dtype=np.int64)).astype(np.int64)


def subdivide(times, durations, bin_us: int):
    """Splits every frame into bins of about bin_us, returning the new grid.

    Each frame is divided by its own duration, so a bin never reaches across a
    frame boundary and the bins of one frame add up to it exactly.

    Returns (starts, lengths, frame), the latter saying which frame each bin
    came from.
    """
    times = np.asarray(times, dtype=np.int64)
    durations = np.asarray(durations, dtype=np.int64)
    if bin_us <= 0:
        raise ValueError(f"bin_us has to be positive, got {bin_us}")

    per_frame = np.maximum(np.rint(durations / bin_us).astype(np.int64), 1)
    frame = np.repeat(np.arange(len(times), dtype=np.int64), per_frame)
    # How far into its own frame each bin sits.
    position = np.arange(per_frame.sum(), dtype=np.int64) - np.repeat(
        np.cumsum(per_frame) - per_frame, per_frame)

    # Rounding the cut points rather than the width keeps the bins of a frame
    # adding up to the frame, with the rounding error spread over them.
    offset = np.rint(position * durations[frame] / per_frame[frame]).astype(np.int64)
    starts = times[frame] + offset

    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    last = np.append(frame[1:] != frame[:-1], True)
    ends[last] = (times + durations)[frame[last]]
    return starts, ends - starts, frame


def count_into(train, starts, durations) -> np.ndarray:
    """(T,) how many spikes of one train fell into each interval.

    The intervals may have gaps between them. A spike that falls into a gap is
    counted nowhere.
    """
    train = np.asarray(train, dtype=np.float64)
    first = np.asarray(starts, dtype=np.int64)
    # The end has to be divided as a whole, not added as a second quotient, or
    # it lands a fraction of a microsecond past the start of the next interval
    # and a spike exactly on the border is counted in both.
    ends = (first + np.asarray(durations, dtype=np.int64)) / US_PER_S
    starts = first / US_PER_S

    left = np.searchsorted(train, starts, side="left")
    right = np.searchsorted(train, ends, side="left")
    return (right - left).astype(np.int32)


def spike_counts(export, selection: Selection, units=None,
                 bin_us: int | None = None) -> np.ndarray:
    """(U, T) how many spikes of each unit fell into each selected bin."""
    names = list(units if units is not None else export.attrs.get("units", []))
    times = selection.times(export).astype(np.int64)
    durations = _frame_durations(export, selection.ranges)
    if bin_us is not None:
        times, durations, _ = subdivide(times, durations, bin_us)

    counts = np.zeros((len(names), len(times)), dtype=np.int32)
    for row, name in enumerate(names):
        counts[row] = count_into(unit_spikes(export, name), times, durations)
    return counts


def binned(export, selection: Selection | None = None, units=None,
           bin_us: int | None = None) -> Binned:
    """Everything an analysis needs, for one recording and one selection.

    bin_us splits each frame into bins of about that many microseconds, which
    all show the picture of their frame. One bin per frame without it.
    """
    selection = selection if selection is not None else select_all(export)
    names = tuple(units if units is not None else export.attrs.get("units", []))
    if not names:
        raise ValueError(
            f"RecID {export.attrs.get('recid', '?')} has no spikes, so there "
            f"is nothing to bin them into. A recording can be synced without "
            f"a spike file, but an analysis needs one.")

    times = selection.times(export).astype(np.int64)
    durations = _frame_durations(export, selection.ranges)
    stim = decode(selection.patterns(export))
    valid = selection.valid(export)

    frame = None
    if bin_us is not None:
        times, durations, frame = subdivide(times, durations, bin_us)
        stim, valid = stim[frame], valid[frame]

    data = Binned(
        recid=int(export.attrs.get("recid", 0)),
        units=names,
        stim=stim,
        counts=spike_counts(export, selection, names, bin_us),
        times=times,
        durations=durations,
        ranges=selection.ranges,
        valid=valid,
        frame=frame,
        bin_us=bin_us,
    )
    log.info(str(data))
    return data


def analysis_frames(data: Binned, lags) -> np.ndarray:
    """The bins at which every lag stays inside its own stretch.

    A lag reaches into neighbouring bins, and the stretches of a selection are
    not continuous in time, so the bins near a border have to be left out.
    """
    lags = np.asarray(list(lags), dtype=np.int64)
    low, high = int(lags.min()), int(lags.max())

    keep = []
    for first, last in data.stretches:
        start = first + max(-low, 0)
        stop = last - max(high, 0)
        if stop > start:
            keep.append(np.arange(start, stop, dtype=np.int64))
    return np.concatenate(keep) if keep else np.empty(0, dtype=np.int64)
