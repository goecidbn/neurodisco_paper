"""Splitting a stimulation block into the phases the protocol consists of.

A block is what the handshakes bracket. Inside it the protocol may alternate
between showing a stimulus and showing nothing, as in 15moff-15mon-15moff.
Those stretches are the phases.

A phase is found from the frames alone, not from the protocol name: runs of
frames with no LED on are dark, the rest is stimulus. Runs shorter than
min_frames are not phases of their own but belong to the phase around them,
which keeps a stray dark frame from cutting a block in two.
"""

import logging
from dataclasses import dataclass

import numpy as np

from .panel import leds_on

log = logging.getLogger(__name__)

US_PER_S = 1e6

# A dark stretch has to last this long to count as a phase of the protocol.
# The ones that occur by accident are one or two frames at a block border.
DEFAULT_MIN_FRAMES = 16

DARK = "dark"
STIMULUS = "stimulus"

# The recorded time on either side of the stimulation. It carries no frames
# at all, so it is not a phase but a window.
BEFORE = "before"
AFTER = "after"
BETWEEN = "between"


@dataclass(frozen=True)
class Phase:
    """One stretch of a block in which the same thing was happening."""

    block: int                  # counted from 1
    index: int                  # counted from 1 within the block
    kind: str                   # DARK or STIMULUS
    first: int                  # frame index, inclusive
    last: int                   # frame index, exclusive
    start_us: int
    end_us: int

    @property
    def n_frames(self) -> int:
        return self.last - self.first

    @property
    def duration_s(self) -> float:
        return (self.end_us - self.start_us) / US_PER_S

    @property
    def frames(self) -> slice:
        return slice(self.first, self.last)

    def __str__(self) -> str:
        return (f"block {self.block} phase {self.index}: {self.kind}, "
                f"{self.n_frames} frames, {self.duration_s:.3f} s")


def _runs(flags) -> list[tuple[int, int, bool]]:
    """Contiguous stretches of equal value as (first, last, value)."""
    flags = np.asarray(flags, dtype=bool)
    if not flags.size:
        return []
    borders = np.flatnonzero(np.diff(flags)) + 1
    starts = np.concatenate([[0], borders])
    stops = np.concatenate([borders, [len(flags)]])
    return [(int(a), int(b), bool(flags[a])) for a, b in zip(starts, stops)]


def _merge_short(runs, min_frames) -> list[tuple[int, int, bool]]:
    """Folds runs shorter than min_frames into the run before them.

    Swallowing a short run makes its two neighbours touch, and if they are of
    the same kind they are then one run, not two.
    """
    merged = []
    for first, last, value in runs:
        too_short = last - first < min_frames
        if merged and (too_short or merged[-1][2] == value):
            merged[-1] = (merged[-1][0], last, merged[-1][2])
        else:
            merged.append((first, last, value))

    # The first run can only be folded forwards.
    while len(merged) > 1 and merged[0][1] - merged[0][0] < min_frames:
        first, _, _ = merged.pop(0)
        merged[0] = (first, merged[0][1], merged[0][2])
    return merged


def find_phases(export, min_frames: int = DEFAULT_MIN_FRAMES,
                chunk: int = 1 << 18) -> tuple[Phase, ...]:
    """The phases of every block of one export, in order.

    min_frames  how long a stretch has to last to be a phase of its own
    chunk       how many frames to read at a time
    """
    patterns = export["patterns"]
    times = export["time_mcs"]
    ends = export["block_end_us"][:]

    phases = []
    for block, ((first, last), end) in enumerate(zip(export["blocks"][:], ends),
                                                 start=1):
        first, last = int(first), int(last)
        lit = np.empty(last - first, dtype=bool)
        for start in range(first, last, chunk):
            stop = min(start + chunk, last)
            lit[start - first:stop - first] = leds_on(patterns[start:stop]) > 0

        for index, (a, b, is_lit) in enumerate(
                _merge_short(_runs(lit), min_frames), start=1):
            phases.append(Phase(
                block=block,
                index=index,
                kind=STIMULUS if is_lit else DARK,
                first=first + a,
                last=first + b,
                start_us=int(times[first + a]),
                end_us=int(end if first + b >= last else times[first + b]),
            ))

    log.info(f"RecID {export.attrs.get('recid', '?')}: {len(phases)} phase(s) in "
             f"{len(ends)} block(s)")
    return tuple(phases)


@dataclass(frozen=True)
class Window:
    """A stretch of the recording in which no stimulus ran at all."""

    kind: str                   # BEFORE or AFTER
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def __str__(self) -> str:
        return (f"{self.kind}: {self.duration_s / 60:.1f} min, "
                f"{self.start_s:.1f} s to {self.end_s:.1f} s")


def unstimulated(export, skip_s: float = 0.0,
                 gap: float = 5.0) -> tuple:
    """The recorded time before the stimulation started and after it ended.

    skip_s leaves that much out next to the stimulation, where the light is
    over but its after effect is not. gap says how many frame lengths a step
    between two frames has to exceed before it counts as a stretch without
    stimulus rather than a lost frame.

    The LED log covers the stimulation and nothing else, so the frame arrays
    begin with the first frame and end with the last one. The recorder ran
    before and after that, and those spikes are in the export, but no frame
    points at them. The same is true between two blocks, where the arduino
    shows nothing and writes nothing while the recorder keeps running.
    Anything built on frames is therefore blind to all of it, which is why it
    has to be asked for separately. The windows come back in seconds, not in
    frame indices, because there are no frames in them.
    """
    from ..syncing.export import recorded_span

    span = recorded_span(export)
    if span is None:
        return ()
    times = np.asarray(export["time_mcs"][:], dtype=np.int64)
    if len(times) < 2:
        return ()
    steps = np.diff(times)
    # The length of a frame, taken from the recording itself. A protocol that
    # holds a picture for 250 ms has frames that long, and assuming 62.5 ms
    # would turn every one of its blocks into a gap.
    frame_us = float(np.median(steps))
    first = float(times[0]) / US_PER_S
    last = float(times[-1] + frame_us) / US_PER_S

    found = []
    if span[0] < first - skip_s:
        found.append(Window(BEFORE, span[0], first - skip_s))

    # Between two blocks the recorder keeps running while the arduino shows
    # nothing, so there are no frames there at all. Those stretches carry
    # spikes and no stimulus, which is what this function is for.
    wide = np.flatnonzero(steps > gap * frame_us)
    for index in wide:
        start = float(times[index] + frame_us) / US_PER_S + skip_s
        end = float(times[index + 1]) / US_PER_S - skip_s
        if end > start:
            found.append(Window(BETWEEN, start, end))

    if span[1] > last + skip_s:
        found.append(Window(AFTER, last + skip_s, span[1]))
    found.sort(key=lambda window: window.start_s)
    log.info(f"RecID {export.attrs.get('recid', '?')}: "
             + (", ".join(str(window) for window in found) or
                "no recorded time outside the stimulation"))
    return tuple(found)


def describe(phases) -> str:
    """The phases as a readable list."""
    if not phases:
        return "(no phases)"
    lines = [f"{'block':>5}  {'phase':>5}  {'kind':<9}{'frames':>9}"
             f"{'seconds':>12}  {'from':>10}{'to':>10}"]
    for phase in phases:
        lines.append(f"{phase.block:>5}  {phase.index:>5}  {phase.kind:<9}"
                     f"{phase.n_frames:>9}{phase.duration_s:>12.3f}  "
                     f"{phase.first:>10}{phase.last:>10}")
    return "\n".join(lines)
