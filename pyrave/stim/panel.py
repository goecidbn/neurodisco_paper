"""Turning the 32 bytes of a frame back into the LED panel.

The arduino writes one bit per LED, 256 of them, as 32 bytes. Within a byte
the first LED is the lowest bit, so the bits come out in little order; a row
of the panel is two bytes.
"""

import numpy as np

ROWS = 16
COLUMNS = 16
PATTERN_BYTES = 32


def decode(patterns) -> np.ndarray:
    """(N, 32) bytes -> (N, 16, 16) uint8 in the geometry of the panel."""
    patterns = np.asarray(patterns, dtype=np.uint8)
    if patterns.ndim == 1:
        patterns = patterns[None, :]
    if patterns.shape[-1] != PATTERN_BYTES:
        raise ValueError(f"A frame is {PATTERN_BYTES} bytes, not "
                         f"{patterns.shape[-1]}")

    return np.unpackbits(patterns, axis=1, bitorder="little").reshape(
        -1, ROWS, COLUMNS)


def leds_on(patterns) -> np.ndarray:
    """(N,) how many LEDs were on in each frame."""
    patterns = np.asarray(patterns, dtype=np.uint8)
    if patterns.ndim == 1:
        patterns = patterns[None, :]
    return np.unpackbits(patterns, axis=1).sum(axis=1).astype(np.int32)


def coverage(patterns) -> np.ndarray:
    """(N,) fraction of the panel that was on in each frame."""
    return leds_on(patterns) / (ROWS * COLUMNS)
