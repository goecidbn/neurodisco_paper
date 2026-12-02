"""Choosing which frames of a recording an analysis should see.

A selection is a list of frame ranges, built from blocks, from phases or from
frame numbers, and handed to an analysis in place of the whole recording.
"""

import logging
from dataclasses import dataclass, field

import numpy as np

from .panel import decode, leds_on
from .phases import STIMULUS

log = logging.getLogger(__name__)

US_PER_S = 1e6


@dataclass(frozen=True)
class Selection:
    """Frame ranges of one recording, in order and without overlap."""

    # Ranges, not a mask: export["patterns"][first:last] reads only the chunks
    # it needs, a mask over a million frames reads all of them.

    ranges: tuple[tuple[int, int], ...] = ()
    reason: str = ""

    def __post_init__(self):
        ordered = tuple(sorted((int(a), int(b)) for a, b in self.ranges if b > a))
        for (_, earlier), (later, _) in zip(ordered, ordered[1:]):
            if later < earlier:
                raise ValueError(f"Selection ranges overlap: {ordered}")
        object.__setattr__(self, "ranges", ordered)

    @property
    def n_frames(self) -> int:
        return sum(last - first for first, last in self.ranges)

    @property
    def n_ranges(self) -> int:
        return len(self.ranges)

    def __bool__(self) -> bool:
        return bool(self.ranges)

    def __str__(self) -> str:
        return (f"{self.n_frames} frames in {self.n_ranges} range(s)"
                + (f": {self.reason}" if self.reason else ""))

    # ------------------------------------------------------------- combining
    def __or__(self, other: "Selection") -> "Selection":
        """Both selections, overlapping ranges joined."""
        merged = []
        for first, last in sorted(self.ranges + other.ranges):
            if merged and first <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], last))
            else:
                merged.append((first, last))
        reasons = [r for r in (self.reason, other.reason) if r]
        return Selection(tuple(map(tuple, merged)), " + ".join(reasons))

    def indices(self) -> np.ndarray:
        """Every selected frame index, as one array."""
        if not self.ranges:
            return np.empty(0, dtype=np.int64)
        return np.concatenate([np.arange(first, last, dtype=np.int64)
                               for first, last in self.ranges])

    def mask(self, n_frames: int) -> np.ndarray:
        """A (n_frames,) bool array, for when something needs one."""
        flags = np.zeros(int(n_frames), dtype=bool)
        for first, last in self.ranges:
            flags[first:last] = True
        return flags

    # ----------------------------------------------------------------- data
    def times(self, export) -> np.ndarray:
        """Frame starts of the selected frames, MCS microseconds."""
        return self._gather(export["time_mcs"])

    def patterns(self, export) -> np.ndarray:
        """(N, 32) the raw bytes of the selected frames."""
        return self._gather(export["patterns"])

    def frames(self, export) -> np.ndarray:
        """(N, 16, 16) the selected frames, decoded into panel geometry."""
        return decode(self.patterns(export))

    def valid(self, export) -> np.ndarray:
        """(N,) False where a pattern was carried forward."""
        return self._gather(export["valid"])

    def _gather(self, array) -> np.ndarray:
        if not self.ranges:
            return np.empty((0,) + array.shape[1:], dtype=array.dtype)
        return np.concatenate([array[first:last] for first, last in self.ranges])

    def spikes(self, export, unit) -> np.ndarray:
        """Spike times of one unit inside the selection, in seconds."""
        from ..syncing.export import unit_spikes

        train = unit_spikes(export, unit)
        times = export["time_mcs"]
        keep = np.zeros(len(train), dtype=bool)
        for first, last in self.ranges:
            start = times[first] / US_PER_S
            stop = (times[last] if last < times.shape[0]
                    else export["block_end_us"][-1]) / US_PER_S
            keep |= (train >= start) & (train < stop)
        return train[keep]


def select_all(export) -> Selection:
    """Every stimulation frame of the recording."""
    return Selection(tuple((int(a), int(b)) for a, b in export["blocks"][:]),
                     "all blocks")


def select_blocks(export, blocks) -> Selection:
    """One or more whole blocks, counted from 1."""
    wanted = [blocks] if isinstance(blocks, int) else list(blocks)
    bounds = export["blocks"][:]
    for number in wanted:
        if not 1 <= number <= len(bounds):
            raise ValueError(f"Block {number} does not exist, the recording has "
                             f"{len(bounds)}")
    return Selection(tuple((int(bounds[n - 1][0]), int(bounds[n - 1][1]))
                           for n in wanted),
                     f"block {', '.join(str(n) for n in wanted)}")


def select_phases(phases, kind: str = STIMULUS, block=None) -> Selection:
    """Every phase of one kind, optionally only those of one block."""
    chosen = [p for p in phases
              if (kind is None or p.kind == kind)
              and (block is None or p.block == block)]
    return Selection(tuple((p.first, p.last) for p in chosen),
                     f"{kind or 'all'} phases"
                     + ("" if block is None else f" of block {block}"))


def select_frames(first: int, last: int, reason: str = "") -> Selection:
    """A range picked by hand."""
    return Selection(((int(first), int(last)),), reason or "frames by hand")


def drop_dark(selection: Selection, export, chunk: int = 1 << 18) -> Selection:
    """Removes the frames in which no LED was on at all.

    A dark frame is a measurement of the panel showing nothing. An analysis
    that asks which LED a unit answers to has nothing to learn from it, and
    including it moves the pixel mean every z map is centred on.

    find_phases is the other way to the same frames, and it asks a different
    question: it keeps a dark stretch that lasted long enough to be a phase of
    the protocol. This one drops every dark frame, however short.
    """
    kept = []
    for first, last in selection.ranges:
        lit = np.empty(last - first, dtype=bool)
        for start in range(first, last, chunk):
            stop = min(start + chunk, last)
            lit[start - first:stop - first] = leds_on(
                export["patterns"][start:stop]) > 0
        borders = np.flatnonzero(np.diff(lit.astype(np.int8)) != 0) + 1
        for a, b in zip(np.concatenate([[0], borders]),
                        np.concatenate([borders, [len(lit)]])):
            if lit[a]:
                kept.append((first + int(a), first + int(b)))

    dropped = selection.n_frames - sum(last - first for first, last in kept)
    log.info(f"{dropped} dark frame(s) left out of {selection.n_frames}")
    return Selection(tuple(kept), (selection.reason + ", lit only").strip(", "))


def skip_start(selection: Selection, export, seconds: float,
               each_range: bool = True) -> Selection:
    """Drops the first seconds of every range, or only of the first one.

    seconds      how much to leave out
    each_range   at the start of every range of the selection, which is every
                 block when the selection was built from blocks. False drops
                 them once, at the start of the recording.

    A culture fires far above its later rate in the first seconds of a
    stimulation and settles afterwards. That stretch answers the stimulus
    starting rather than the stimulus itself, so it is left out of anything
    measured over a whole block.
    """
    if seconds <= 0 or not selection:
        return selection

    times = export["time_mcs"]
    kept = []
    for number, (first, last) in enumerate(selection.ranges):
        start = first
        if each_range or number == 0:
            span = np.asarray(times[first:last], dtype=np.int64)
            start = first + int(np.searchsorted(
                span, span[0] + round(seconds * US_PER_S)))
        if start < last:
            kept.append((start, last))

    dropped = selection.n_frames - sum(last - first for first, last in kept)
    log.info(f"{dropped} frame(s) left out as adaptation: {seconds:g} s at the "
             f"start of {'every range' if each_range else 'the recording'}")
    return Selection(tuple(kept),
                     f"{selection.reason}, without the first {seconds:g} s"
                     .strip(", "))


def drop_invalid(selection: Selection, export) -> Selection:
    """Removes the frames whose pattern had to be carried forward.

    Those frames show the pattern of the frame before them, so for an analysis
    that asks what was on the panel they are a repetition, not a measurement.
    """
    valid = export["valid"]
    kept = []
    for first, last in selection.ranges:
        flags = np.asarray(valid[first:last])
        borders = np.flatnonzero(np.diff(flags.astype(np.int8)) != 0) + 1
        for a, b in zip(np.concatenate([[0], borders]),
                        np.concatenate([borders, [len(flags)]])):
            if flags[a]:
                kept.append((first + int(a), first + int(b)))
    return Selection(tuple(kept), (selection.reason + ", valid only").strip(", "))
