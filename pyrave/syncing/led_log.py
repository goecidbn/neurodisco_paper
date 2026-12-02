"""The arduino LED log: the line format the arduino writes, its clock, and
the loader that turns a log file into arrays.
"""

import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from tqdm import tqdm

from ..utils.filename_parsing import parse_recid

log = logging.getLogger(__name__)


# micros() on the arduino is a 32 bit counter: it returns to zero every 2**32
# microseconds, which is roughly 71.6 minutes. An 18 h recording wraps 15 times.
MICROS_PERIOD_US = 2 ** 32


class LineType(IntEnum):
    """Different LineTypes."""
    c = ord("c")
    m = ord("m")
    r = ord("r")
    v = ord("v")
    w = ord("w")
    x = ord("x")
    y = ord("y")
    z = ord("z")


def unwrap_clock(timestamps, period: int = MICROS_PERIOD_US) -> np.ndarray:
    """Fixes integer overflows in arduino timestamps.

    Steps below -period/2 count as a counter wrap and shift everything after
    them by period. Smaller backward steps are left unchanged.

    Returns a new int64 array.
    """
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if timestamps.size < 2:
        return timestamps.copy()

    steps = np.diff(timestamps, prepend=timestamps[0])
    return timestamps + period * np.cumsum(steps < -period // 2)


# Line types that carry a frame: timestamp + 32 pattern bytes.
PATTERN_TYPES = frozenset({LineType.v, LineType.w, LineType.x, LineType.y})

# A multiplex line has exactly this many fields; anything else is malformed.
MULTIPLEX_FIELDS = 16


@dataclass
class LEDLog:
    """Content of an arduino-led-log. One instance per recording.

    timestamps, patterns and linetypes are index-synchronized: index i belongs
    to the same frame.

    Times are raw arduino microseconds. The arduino micros() counter overflows
    every 2**32 us (about 71.6 minutes), so the timestamps are NOT monotone for
    long recordings. Unwrapping them is a separate step in the syncing. 
    They are stored as int64 so that differences stay signed
    and an overflow shows up as a negative step instead of a huge positive one.

    multiplex_blocks are the multiplex lines that ran before frame i. They are
    only collected when load_led_log(..., keep_multiplex=True); otherwise the
    field is None. For an 18h recording they are several GB, so collecting
    them is opt-in.

    line_counts maps the last byte of a line to how often it occurred, over the
    WHOLE file, including line types this package does not know. Use it to
    check whether a recording looks the way it should.
    """

    path: str
    recid: int
    timestamps: np.ndarray                      # (n_frames,)     int64, arduino us
    linetypes: np.ndarray                       # (n_frames,)     uint8
    patterns: np.ndarray                        # (n_frames, 32)  uint8
    line_counts: dict[int, int] = field(default_factory=dict)
    n_unparsable: int = 0                       # lines without a readable type byte
    n_malformed_multiplex: int = 0              # z-lines with the wrong field count
    multiplex_blocks: list[np.ndarray] | None = None   # per frame (n_i, 3)

    def __post_init__(self):
        n = len(self.timestamps)
        lengths = {
            "patterns": len(self.patterns),
            "linetypes": len(self.linetypes),
        }
        if self.multiplex_blocks is not None:
            lengths["multiplex_blocks"] = len(self.multiplex_blocks)
        wrong = {name: k for name, k in lengths.items() if k != n}
        if wrong:
            raise ValueError(
                f"Inconsistent lengths in {self.path}: {n} timestamps, but "
                + ", ".join(f"{k} {name}" for name, k in wrong.items())
            )

    @property
    def n_frames(self) -> int:
        return len(self.timestamps)

    @property
    def n_unknown_lines(self) -> int:
        """Lines whose type byte is none the firmware writes.

        A handful of them means single lines arrived damaged.
        """
        known = {int(kind) for kind in LineType}
        return sum(count for byte, count in self.line_counts.items()
                   if int(byte) not in known)

    def count_summary(self) -> str:
        """One-line census of the line types, for logs and reports."""
        known = {int(t): t.name for t in LineType}
        parts = [
            f"{known.get(value, '?')}({value})={n}"
            for value, n in sorted(self.line_counts.items())
        ]
        return " ".join(parts)


def compose_timestamp(row: list[int], multiplex: bool = False) -> int:
    """Four little-endian bytes of an arduino row as one integer.

    Pattern lines carry their time in bytes 1..4, multiplex lines a second one
    in bytes 5..8.
    """
    i = 5 if multiplex else 1
    return row[i] | row[i + 1] << 8 | row[i + 2] << 16 | row[i + 3] << 24


def parse_arduino_line(line: str) -> list[int]:
    """Splits a semicolon-separated line into a list of ints."""
    return [int(entry) for entry in line.split(";")]


def load_led_log(path: str, keep_multiplex: bool = False, progress: bool = True) -> LEDLog:
    """Reads an arduino LED log.

    keep_multiplex=False (default) reads only the type byte of every line and
    parses the pattern lines; almost all lines are multiplex lines, so this is
    much faster and avoids several GB of unused data.

    keep_multiplex=True additionally collects the multiplex lines per frame.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"LED log not found: {path}")

    recid = parse_recid(os.path.basename(path))
    if recid is None:
        raise ValueError(f"No RecID in filename: {os.path.basename(path)}")

    timestamps: list[int] = []
    byte_patterns: list[list[int]] = []
    linetypes: list[int] = []
    multiplex_blocks: list[np.ndarray] = []
    current_mp_block: list[list[int]] = []
    counts: Counter = Counter()
    n_unparsable = 0
    n_malformed_multiplex = 0

    log.info(f"Reading LED log {os.path.basename(path)} (keep_multiplex={keep_multiplex})")

    i = -1
    line = ""
    with open(path, "r") as handle:
        stream = tqdm(handle, unit=" lines", disable=not progress)
        try:
            for i, line in enumerate(stream):
                # Only the type byte is read for every line. Everything else is parsed on demand.
                try:
                    last_byte = int(line.rpartition(";")[-1])
                except ValueError:
                    n_unparsable += 1
                    continue
                counts[last_byte] += 1

                if last_byte in PATTERN_TYPES:
                    row = parse_arduino_line(line.strip())
                    timestamps.append(compose_timestamp(row))
                    byte_patterns.append(row[6:-1])
                    linetypes.append(last_byte)
                    if keep_multiplex:
                        multiplex_blocks.append(
                            np.asarray(current_mp_block, dtype=np.uint32).reshape(-1, 3)
                        )
                        current_mp_block = []

                elif keep_multiplex and last_byte == LineType.z:
                    row = parse_arduino_line(line.strip())
                    if len(row) != MULTIPLEX_FIELDS:
                        n_malformed_multiplex += 1
                        continue
                    current_mp_block.append(
                        [compose_timestamp(row), compose_timestamp(row, multiplex=True), row[9]]
                    )
                # Multiplex lines after the last pattern line belong to no frame and are dropped on purpose.
        except Exception as exc:
            raise RuntimeError(
                f"Error while parsing {path} at line {i}: {line!r}"
            ) from exc

    if not timestamps:
        raise ValueError(f"No pattern lines found in {path}")

    led = LEDLog(
        path=path,
        recid=recid,
        timestamps=np.asarray(timestamps, dtype=np.int64),
        linetypes=np.asarray(linetypes, dtype=np.uint8),
        patterns=np.asarray(byte_patterns, dtype=np.uint8),
        line_counts=dict(counts),
        n_unparsable=n_unparsable,
        n_malformed_multiplex=n_malformed_multiplex,
        multiplex_blocks=multiplex_blocks if keep_multiplex else None,
    )

    frame_dt = np.median(np.diff(led.timestamps)) / 1000 if led.n_frames > 1 else float("nan")
    log.info(
        f"RecID {led.recid}: {led.n_frames} frames, median frame duration "
        f"{frame_dt:.2f} ms, {sum(counts.values())} lines [{led.count_summary()}]"
    )
    if n_unparsable:
        log.warning(f"{n_unparsable} line(s) without a readable type byte in {path}")
    if n_malformed_multiplex:
        log.warning(f"{n_malformed_multiplex} malformed multiplex line(s) in {path}")
    unknown = set(counts) - {int(t) for t in LineType}
    if unknown:
        log.warning(f"Unknown line types in {path}: {sorted(unknown)}")

    return led
