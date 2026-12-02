"""What was shown, and which part of it an analysis should look at.

    from pyrave.stim import find_phases, select_phases, describe_phases

    phases = find_phases(export)
    print(describe_phases(phases))

    chosen = select_phases(phases, "stimulus")
    frames = chosen.frames(export)        # (N, 16, 16)
    times = chosen.times(export)          # (N,) MCS microseconds

    kinds = classify_blocks(export)       # what each block showed
    print(describe_blocks(kinds))

Selections are plain frame ranges and carry no opinion about what an analysis
may do with them. select_kind is a convenience for the usual case; any block
can be handed over on its own, whatever it showed:

    select_blocks(export, 1)              # only the first, by number
    select_kind(kinds, "poisson")         # every poisson block
    select_frames(1000, 2000)             # whatever you want

Copy in neurodisco_paper: only the modules the figures use (blocks, panel,
phases, selection). statistics, compare and viewer of pyrave 1.0.0 are not
here.
"""

from .blocks import (
    CERTAIN, CORRELATED, FIXED, HALF_FIELD, POISSON, SUSPECTED, UNKNOWN,
    BlockKind, classify_blocks, measure, select_kind,
)
from .blocks import describe as describe_blocks
from .panel import COLUMNS, PATTERN_BYTES, ROWS, coverage, decode, leds_on
from .phases import (
    AFTER, BEFORE, BETWEEN, DARK, STIMULUS, Phase, Window,
    describe as describe_phases, find_phases, unstimulated,
)
from .selection import (
    Selection, drop_dark, drop_invalid, select_all, select_blocks,
    select_frames, select_phases, skip_start,
)

__all__ = [
    "BlockKind", "CERTAIN", "CORRELATED", "COLUMNS", "DARK", "FIXED",
    "HALF_FIELD", "PATTERN_BYTES", "POISSON", "SUSPECTED",
    "AFTER", "BEFORE", "BETWEEN", "Phase", "ROWS", "STIMULUS", "UNKNOWN", "Window",
    "classify_blocks", "unstimulated",
    "describe_blocks", "measure", "select_kind",
    "Selection", "coverage",
    "decode", "describe_phases", "drop_dark",
    "drop_invalid",
    "find_phases",
    "leds_on", "select_all", "select_blocks",
    "select_frames", "select_phases", "skip_start",
]
