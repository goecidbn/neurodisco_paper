"""Telling apart the kinds of stimulation a recording contains.

A correlated recording is one long correlated block between two poisson ones:
the poisson parts are what an STA is computed from, the correlated part is
what the correlation is studied in. Which block is which is measured from the
frames, not read off the protocol name.

Two numbers separate them, and they agree:

    clustering   how much more likely a neighbour of a lit LED is to be lit
                 than chance. 1.0 for independent LEDs, 1.7 and above for
                 correlated ones. Rows and columns are measured apart and the
                 larger one counts, since a stimulus of lines is clustered in
                 one direction only.
    dispersion   the spread of the per-frame count against the binomial one
                 it would have if the LEDs were independent, taken within each
                 sampled stretch. 1.0 for independent LEDs.
"""

import logging
from dataclasses import dataclass

import numpy as np

from .panel import COLUMNS, ROWS, decode
from .selection import Selection

log = logging.getLogger(__name__)

POISSON = "poisson"
CORRELATED = "correlated"
HALF_FIELD = "half_field"
FIXED = "fixed"
DARK = "dark"
UNKNOWN = "unknown"

CERTAIN = "certain"
SUSPECTED = "suspected"

# Measured on real recordings: poisson blocks sit at 1.00 to 1.05, correlated
# ones at 1.67 and above, so anything in between is a safe place to cut.
CLUSTERING_THRESHOLD = 1.25

# Between these the measurement does not settle it, and the label is only a
# suspicion.
CERTAIN_POISSON = 1.15
CERTAIN_CORRELATED = 1.50

# A stimulus drawn at random cannot have a constant number of LEDs on.
FIXED_DISPERSION = 0.05

DEFAULT_WINDOWS = 24
DEFAULT_WINDOW_FRAMES = 256


@dataclass(frozen=True)
class BlockKind:
    """What one block showed, and the numbers it was judged by."""

    block: int                  # counted from 1
    kind: str
    first: int                  # frame index, inclusive
    last: int                   # frame index, exclusive
    confidence: str             # CERTAIN or SUSPECTED
    detail: str                 # which half, which direction, if known
    coverage: float             # fraction of the panel on, on average
    clustering: float           # the larger of the two below
    clustering_rows: float      # along a row, 1.0 when the LEDs are independent
    clustering_columns: float   # down a column
    dispersion: float           # 1.0 when the count is binomial
    n_sampled: int

    @property
    def n_frames(self) -> int:
        return self.last - self.first

    @property
    def frames(self) -> slice:
        return slice(self.first, self.last)

    @property
    def direction(self) -> str:
        """Which way the clustering runs, when it runs one way at all."""
        rows, columns = self.clustering_rows, self.clustering_columns
        if not max(rows, columns) >= CLUSTERING_THRESHOLD:
            return ""
        if rows > 1.5 * columns:
            return "along rows"
        if columns > 1.5 * rows:
            return "down columns"
        return "both ways"

    @property
    def label(self) -> str:
        """What to call the block, with its detail and how sure that is."""
        # The kind is a machine value, so it reads with an underscore.
        text = self.kind.replace("_", " ") + (f" ({self.detail})"
                                              if self.detail else "")
        return text if self.confidence == CERTAIN else f"{text}?"

    def __str__(self) -> str:
        return (f"block {self.block}: {self.label}, {self.n_frames} frames, "
                f"coverage {self.coverage:.4f}, clustering {self.clustering:.2f}"
                + (f" {self.direction}" if self.direction else "")
                + f", dispersion {self.dispersion:.2f}")


def _sample(patterns, first: int, last: int, windows: int, window_frames: int):
    """A few short stretches spread over a block, read as whole chunks.

    Returns the frames and the length of one stretch. The dispersion needs
    that length: measured over the whole sample it would also pick up the
    slow drift of the coverage over an hour.
    """
    span = last - first
    width = min(window_frames, max(span // max(windows, 1), 1))
    starts = np.unique(np.linspace(first, last - width,
                                   num=min(windows, max(span // width, 1)),
                                   dtype=np.int64))
    return np.concatenate([patterns[int(a):int(a) + width] for a in starts]), width


def _neighbours(images, axis: int, coverage: float) -> float:
    """Of the lit LEDs, how many have a lit neighbour along that axis."""
    first = images[:, :-1, :] if axis == 0 else images[:, :, :-1]
    second = images[:, 1:, :] if axis == 0 else images[:, :, 1:]
    lit = int(first.sum())
    return float((first & second).sum() / lit / coverage) if lit else float("nan")


def measure(images, window: int | None = None) -> dict:
    """coverage, clustering and dispersion of a stack of (N, 16, 16) frames.

    window  how many frames of the stack belong together in time; the
            dispersion is taken within each such stretch
    """
    counts = images.sum(axis=(1, 2)).astype(np.float64)
    coverage = float(counts.mean()) / (ROWS * COLUMNS)
    nothing = {"coverage": coverage, "clustering": float("nan"),
               "clustering_rows": float("nan"),
               "clustering_columns": float("nan"), "dispersion": float("nan")}
    if coverage <= 0:
        return nothing

    columns = _neighbours(images, 0, coverage)
    rows = _neighbours(images, 1, coverage)

    binomial = np.sqrt(ROWS * COLUMNS * coverage * (1 - coverage))
    if not binomial:
        return nothing
    width = window or len(counts)
    spreads = [counts[start:start + width].std() / binomial
               for start in range(0, len(counts), width)
               if len(counts[start:start + width]) > 1]

    return {
        "coverage": coverage,
        "clustering": float(np.nanmax([rows, columns])),
        "clustering_rows": rows,
        "clustering_columns": columns,
        "dispersion": float(np.median(spreads)) if spreads else float("nan"),
    }


def _half_of_the_panel(image) -> str:
    """Which half is on, when exactly one half is and the rest is off."""
    rows, columns = image.mean(axis=1), image.mean(axis=0)
    halves = {"top": (rows[:ROWS // 2], rows[ROWS // 2:]),
              "bottom": (rows[ROWS // 2:], rows[:ROWS // 2]),
              "left": (columns[:COLUMNS // 2], columns[COLUMNS // 2:]),
              "right": (columns[COLUMNS // 2:], columns[:COLUMNS // 2])}
    for name, (lit, dark) in halves.items():
        if lit.min() == 1.0 and dark.max() == 0.0:
            return name
    return ""


def _name_says(export) -> set:
    """What the file name claims the recording contains.

    Most of it is already parsed out of the name and sits in the attributes;
    only the shape of the stimulus is left in the protocol string.
    """
    protocol = str(export.attrs.get("protocol", "")).lower()
    claims = set()
    if export.attrs.get("coverage") is not None:            # pois008, pois025
        claims.add(POISSON)
    if export.attrs.get("correlation") is not None:         # corr075
        claims.add(CORRELATED)
    if "halffield" in protocol or "half_field" in protocol:
        claims.add(HALF_FIELD)
    return claims


def _label(found, images, claims, threshold=CLUSTERING_THRESHOLD) -> tuple[str, str, str]:
    """kind, confidence and detail of one block.

    The frames decide. The file name can only confirm what they say, or cast
    doubt on it; it never overrides a measurement.
    """
    coverage, clustering = found["coverage"], found["clustering"]
    dispersion = found["dispersion"]

    if coverage <= 0:
        return DARK, CERTAIN, ""
    if np.isnan(clustering):
        return UNKNOWN, SUSPECTED, ""

    # The same picture in every frame: the stimulus was not drawn at random.
    if dispersion < FIXED_DISPERSION and bool((images == images[0]).all()):
        half = _half_of_the_panel(images[0])
        if half:
            return HALF_FIELD, CERTAIN, f"{half} half"
        return FIXED, CERTAIN, f"{int(images[0].sum())} LEDs"

    # Clear of the threshold on either side is a measurement; close to it the
    # label is only a suspicion. A moved threshold moves the grey band with it.
    low = min(CERTAIN_POISSON, threshold)
    high = max(CERTAIN_CORRELATED, threshold)
    if clustering < low:
        kind, confidence = POISSON, CERTAIN
    elif clustering > high:
        kind, confidence = CORRELATED, CERTAIN
    else:
        kind = CORRELATED if clustering >= threshold else POISSON
        confidence = SUSPECTED

    # A name that says nothing about this kind leaves room for doubt.
    if claims and kind not in claims:
        confidence = SUSPECTED
    return kind, confidence, ""


def classify_blocks(export, windows: int = DEFAULT_WINDOWS,
                    window_frames: int = DEFAULT_WINDOW_FRAMES,
                    threshold: float = CLUSTERING_THRESHOLD) -> tuple[BlockKind, ...]:
    """Measures every block of an export and names what it showed.

    Only a sample of each block is read, spread over its whole length, which
    is enough for a statistic over thousands of frames and avoids reading
    hundreds of megabytes.
    """
    patterns = export["patterns"]
    claims = _name_says(export)
    kinds = []
    for number, (first, last) in enumerate(export["blocks"][:], start=1):
        first, last = int(first), int(last)
        sampled, width = _sample(patterns, first, last, windows, window_frames)
        images = decode(sampled)
        found = measure(images, window=width)
        kind, confidence, detail = _label(found, images, claims, threshold)

        kinds.append(BlockKind(block=number, kind=kind, confidence=confidence,
                               detail=detail, first=first, last=last,
                               n_sampled=len(sampled), **found))

    _warn_against_the_name(export, kinds)
    for kind in kinds:
        log.info(str(kind))
    return tuple(kinds)


def _warn_against_the_name(export, kinds):
    """Says so when the protocol name and the frames disagree."""
    claims = _name_says(export)
    if not claims:
        return
    found = {kind.kind for kind in kinds}
    for missing in claims - found:
        log.warning(f"The file name says {missing} but no block looks like it: "
                    f"{sorted(found)}")
    for extra in found - claims - {DARK, UNKNOWN, FIXED}:
        log.warning(f"A block looks like {extra} but the file name does not "
                    f"say so: {export.attrs.get('protocol', '')}")


def select_kind(kinds, kind: str = POISSON, which=None) -> Selection:
    """The blocks of one kind, as a selection.

    which   all of them by default. "first" or "last" takes one of them, and
            a list of block numbers takes exactly those.

    A recording that ran poisson, then correlated, then poisson again holds
    two poisson blocks separated by hours. Whether they may be pooled is a
    question about the preparation, so it is asked here rather than assumed.
    """
    chosen = [block for block in kinds if block.kind == kind]
    if which == "first":
        chosen = chosen[:1]
    elif which == "last":
        chosen = chosen[-1:]
    elif which is not None:
        wanted = {int(number) for number in np.atleast_1d(which)}
        missing = wanted - {block.block for block in chosen}
        if missing:
            raise ValueError(
                f"Block(s) {sorted(missing)} are not {kind}; the {kind} blocks "
                f"are {[block.block for block in chosen]}")
        chosen = [block for block in chosen if block.block in wanted]

    numbers = ", ".join(str(block.block) for block in chosen)
    return Selection(tuple((block.first, block.last) for block in chosen),
                     f"{kind} block{'' if len(chosen) == 1 else 's'} {numbers}")


def describe(kinds) -> str:
    """The blocks as a readable table."""
    if not kinds:
        return "(no blocks)"
    header = (f"{'block':>5}  {'kind':<26}{'frames':>9}{'coverage':>10}"
              f"{'clust':>8}{'rows':>7}{'cols':>7}{'disp':>7}  direction")
    lines = [header]
    for block in kinds:
        lines.append(f"{block.block:>5}  {block.label:<26}{block.n_frames:>9}"
                     f"{block.coverage:>10.4f}{block.clustering:>8.2f}"
                     f"{block.clustering_rows:>7.2f}{block.clustering_columns:>7.2f}"
                     f"{block.dispersion:>7.2f}  {block.direction}")
    return "\n".join(lines)
