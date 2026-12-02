"""The spike triggered average and its z map.

    sta = compute_sta(data.stim, data.counts, frames, lags)
    sta.z[unit, :, :, lag]        the map an inference runs on
    sta.peak_pixel(unit)          (lag, row, column) of the strongest pixel

The z map is what everything downstream uses:

    z = (STA - E[stim]) / (SD[stim] / sqrt(n_eff))

E[stim] and SD[stim] are taken over exactly the frames that were analysed, so
the map is centred by construction. A nominal coverage from the file name
would write a global offset into every pixel instead, which depends on how
many dark frames the block happened to contain.

n_eff is smaller than the number of spikes: several spikes that saw the same
picture are not independent observations. With m_j spikes on the j-th picture,
N = sum_j m_j and J pictures in all,

    n_eff = N^2 / sum_j (m_j - mean(m))^2     "fano"   (default)
    n_eff = N^2 / sum_j m_j^2                 "kish"
    n_eff = N                                 "none"

"kish" is the textbook formula for a fixed expectation. With a unit firing
about one spike per frame it overcorrects badly: a null that should have an
SD of 1 comes out at 0.46.

What counts as one picture depends on the binning. bin_us splits a stimulus
frame into several bins that all repeat its picture, so m has to be counted
over frames rather than over bins:

    over="frame"   one stimulus frame is one observation   (default)
    over="bin"     one time bin is one observation

The two agree when every bin is a frame of its own. They do not when a frame
was split: counting over bins treats two spikes in different bins of one frame
as two independent looks at that picture, which they are not, so n_eff comes
out too large and the map too confident, by a factor that differs from unit to
unit. Rotating a spike train cyclically against the stimulus gives a map that
must have an SD of 1. Over four recordings of 62.5 ms frames in 10.42 ms bins,
counting over bins gave 1.05 to 1.78 and counting over frames 0.98 to 1.00.
"""

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

FANO = "fano"
KISH = "kish"
NONE = "none"

FRAME = "frame"
BIN = "bin"


def pooled_counts(counts, frame_of=None) -> np.ndarray:
    """(U, J) the spikes of each unit on each picture rather than in each bin.

    counts    (U, T) spikes per bin, over the analysed bins only
    frame_of  (T,) which stimulus frame each bin belongs to; None leaves the
              counts alone, which is right when every bin is its own frame
    """
    counts = np.atleast_2d(np.asarray(counts, dtype=np.float64))
    if frame_of is None:
        return counts
    frame_of = np.asarray(frame_of, dtype=np.int64)
    if len(frame_of) != counts.shape[1]:
        raise ValueError(f"{len(frame_of)} frame numbers but "
                         f"{counts.shape[1]} bins of counts")
    local = np.unique(frame_of, return_inverse=True)[1]
    width = int(local.max()) + 1
    return np.stack([np.bincount(local, weights=row, minlength=width)
                     for row in counts])


def effective_count(counts, frame_of=None, correction: str = FANO) -> np.ndarray:
    """(U,) how many independent observations a set of spike counts is worth.

    counts      (U, T) spikes per bin, over the analysed bins only
    frame_of    (T,) which stimulus frame each bin belongs to, so that the
                bins repeating one picture are pooled before counting; None
                counts every bin as a picture of its own
    correction  "fano", "kish" or "none", see the module text
    """
    pooled = pooled_counts(counts, frame_of)
    total = pooled.sum(axis=1)
    if correction == NONE:
        return total.copy()
    squared = (pooled ** 2).sum(axis=1)
    if correction == FANO:
        # Because the pixel mean is taken over the same frames, only the
        # variation of the count around its mean adds uncertainty.
        squared = squared - total ** 2 / pooled.shape[1]
    elif correction != KISH:
        raise ValueError(f"correction must be {FANO!r}, {KISH!r} or {NONE!r}")
    return total ** 2 / np.maximum(squared, 1e-12)


def frames_of(data, over: str = FRAME):
    """(T,) which frame each analysed bin belongs to, or None for bin level.

    data  a Binned. Its frame numbers are None when it holds one bin per
          frame, in which case the two levels are the same thing anyway.
    """
    if over == BIN:
        return None
    if over != FRAME:
        raise ValueError(f"over must be {FRAME!r} or {BIN!r}, not {over!r}")
    return getattr(data, "frame", None)


@dataclass(frozen=True)
class STA:
    """The average stimulus around a spike, raw and as a z map."""

    units: tuple[str, ...]
    lags: np.ndarray            # (L,) in frames
    raw: np.ndarray             # (U, H, W, L) the average itself
    z: np.ndarray               # (U, H, W, L) how far above the baseline
    pixel_mean: np.ndarray      # (H, W, L) of the analysed frames
    pixel_std: np.ndarray       # (H, W, L)
    n_spikes: np.ndarray        # (U,) in the analysed frames
    n_effective: np.ndarray     # (U,) independent observations
    n_frames: int
    counted_over: str = FRAME   # what one observation was, see the module text

    @property
    def n_units(self) -> int:
        return self.raw.shape[0]

    def unit(self, name) -> int:
        return self.units.index(name) if isinstance(name, str) else int(name)

    @property
    def effect(self) -> np.ndarray:
        """(U, H, W, L) the same difference, in units of the stimulus spread.

        z says how sure a difference is, so it grows with the spikes that went
        into it: the same receptive field measured twice as long comes out
        about 1.4 times as strong. This says how large the difference is and
        does not move with the spike count, which is what two maps built on
        different numbers of spikes have to be compared on.

        effect = z / sqrt(n_eff).
        """
        spread = self.pixel_std[None, :, :, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nan_to_num(
                (self.raw - self.pixel_mean[None, :, :, :]) / spread,
                nan=0.0, posinf=0.0, neginf=0.0)

    def map_of(self, unit=0, lag=None, kind: str = "z") -> np.ndarray:
        """(H, W) one map of one unit at one lag, the strongest by default.

        kind  "z" for the z map, "effect" for the same difference in units of
              the stimulus spread
        """
        if kind not in ("z", "effect"):
            raise ValueError(f"kind is 'z' or 'effect', not {kind!r}")
        row = self.unit(unit)
        source = self.z if kind == "z" else self.effect
        index = (int(np.argmax(np.abs(source[row]).max(axis=(0, 1))))
                 if lag is None else self.lag_index(lag))
        return source[row, :, :, index]

    def lag_index(self, lag: int) -> int:
        found = np.flatnonzero(self.lags == lag)
        if not found.size:
            raise ValueError(f"Lag {lag} was not computed, only {self.lags.tolist()}")
        return int(found[0])

    def peak_pixel(self, unit=0) -> tuple[int, int, int]:
        """(lag, row, column) of the strongest pixel of one unit."""
        row = self.unit(unit)
        flat = int(np.argmax(np.abs(self.z[row])))
        height, width, _ = self.z[row].shape
        pixel_row, pixel_column, lag = np.unravel_index(flat, self.z[row].shape)
        return int(self.lags[lag]), int(pixel_row), int(pixel_column)

    def peak_z(self, unit=0) -> float:
        row = self.unit(unit)
        return float(np.abs(self.z[row]).max())

    def fano(self, unit=0) -> float:
        """How much the spike count varies beyond what the mean alone implies."""
        row = self.unit(unit)
        return float(self.n_spikes[row] / self.n_effective[row])

    def __str__(self) -> str:
        return (f"STA of {self.n_units} unit(s) over {self.n_frames} frames, "
                f"lags {self.lags.tolist()}, one observation per "
                f"{self.counted_over}")


def compute_sta(stim, counts, frames=None, lags=(0,), correction: str = FANO,
                frame_of=None) -> STA:
    """The spike triggered average of every unit, at every lag.

    stim        (T, H, W) what was on the panel
    counts      (U, T) spikes per frame, or (T,) for a single unit
    frames      which frames to use; all of them where every lag fits by default
    lags        in frames. A positive lag looks forward in the stimulus, so
                lag 0 is the frame a spike fell into.
    correction  how to count independent observations, see the module text
    frame_of    (T,) which stimulus frame each bin belongs to, when a frame
                was split into several bins. Without it every bin counts as a
                picture of its own, which overstates n_eff for split frames.
    """
    stim = np.asarray(stim)
    counts = np.atleast_2d(np.asarray(counts))
    lags = np.asarray(list(lags), dtype=np.int64)
    n_frames, height, width = stim.shape

    if counts.shape[1] != n_frames:
        raise ValueError(f"{counts.shape[1]} frames of counts but "
                         f"{n_frames} of stimulus")
    if frames is None:
        frames = np.arange(max(-int(lags.min()), 0),
                           n_frames - max(int(lags.max()), 0), dtype=np.int64)
    frames = np.asarray(frames, dtype=np.int64)
    if not frames.size:
        raise ValueError("No frame is far enough from the ends for these lags")

    pixels = stim.reshape(n_frames, height * width).T.astype(np.float64)  # (D, T)
    taken = np.ascontiguousarray(counts[:, frames], dtype=np.float64)     # (U, n)
    total = taken.sum(axis=1)
    if np.any(total <= 0):
        empty = [index for index, value in enumerate(total) if value <= 0]
        raise ValueError(f"Unit(s) {empty} have no spikes in the analysed frames")

    if frame_of is not None:
        frame_of = np.asarray(frame_of, dtype=np.int64)
        if len(frame_of) != n_frames:
            raise ValueError(f"{len(frame_of)} frame numbers but "
                             f"{n_frames} bins of stimulus")
        frame_of = frame_of[frames]
    effective = effective_count(taken, frame_of, correction)

    size = height * width
    raw = np.empty((size, len(counts), len(lags)))
    pixel_mean = np.empty((size, len(lags)))
    pixel_std = np.empty((size, len(lags)))

    for index, lag in enumerate(lags):
        shown = pixels[:, frames + lag]
        pixel_mean[:, index] = shown.mean(axis=1)
        pixel_std[:, index] = shown.std(axis=1, ddof=1)
        raw[:, :, index] = (shown @ taken.T) / total

    spread = pixel_std[:, None, :] / np.sqrt(effective)[None, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.nan_to_num((raw - pixel_mean[:, None, :]) / spread,
                          nan=0.0, posinf=0.0, neginf=0.0)

    def shaped(array):
        return np.ascontiguousarray(
            array.reshape(height, width, len(counts), len(lags)).transpose(2, 0, 1, 3))

    return STA(units=tuple(f"unit {i}" for i in range(len(counts))),
               lags=lags, raw=shaped(raw), z=shaped(z),
               pixel_mean=pixel_mean.reshape(height, width, len(lags)),
               pixel_std=pixel_std.reshape(height, width, len(lags)),
               n_spikes=total, n_effective=effective, n_frames=len(frames),
               counted_over=BIN if frame_of is None else FRAME)


def sta_of(data, frames=None, lags=(0,), correction: str = FANO,
           over: str = FRAME) -> STA:
    """compute_sta for a Binned, keeping the unit names.

    over  "frame" counts one stimulus frame as one observation, "bin" one
          time bin; they differ only when bin_us split the frames
    """
    from .binning import analysis_frames

    frames = analysis_frames(data, lags) if frames is None else frames
    found = compute_sta(data.stim, data.counts, frames, lags, correction,
                        frames_of(data, over))
    return STA(units=data.units, lags=found.lags, raw=found.raw, z=found.z,
               pixel_mean=found.pixel_mean, pixel_std=found.pixel_std,
               n_spikes=found.n_spikes, n_effective=found.n_effective,
               # One bin per frame makes the two levels the same thing, and
               # frames_of then returns None for either of them.
               n_frames=found.n_frames, counted_over=over)
