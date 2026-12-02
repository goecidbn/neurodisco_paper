"""Is a cluster more than noise.

Builds a null distribution by rotating each unit's spike train cyclically
inside its own block. That keeps the number of spikes, the burst structure and
the stimulus exactly as they are, and only destroys the pairing between them.

    null = cycle_shift_null(data.stim, data.counts, frames, lag=0)
    permutation_p(null.mass[unit], my_cluster.mass(z_map))

The correction runs in two stages, as in MRT and EEG work:

    within one map   the p of a cluster comes from the distribution of the
                     LARGEST cluster mass, which already controls the family
                     of all clusters of that map
    across units     the family is the units, not the clusters. Each unit
                     contributes its smallest cluster p, and those go through
                     Benjamini-Hochberg or Westfall-Young.

Correcting the cluster p values a second time would be a double correction,
and the number of tests would be set by one-pixel noise clusters.
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy import fft

from .clusters import EXCESS, find_clusters
from .sta import FANO, FRAME, effective_count

log = logging.getLogger(__name__)

FDR = "fdr"
FWER = "fwer"


@dataclass(frozen=True)
class NullDistribution:
    """The largest cluster of each rotated map, per unit and permutation."""

    mass: np.ndarray            # (U, P)
    extent: np.ndarray          # (U, P)
    height: np.ndarray          # (U, P)
    threshold: float
    lag: int

    @property
    def n_permutations(self) -> int:
        return self.mass.shape[1]

    def __str__(self) -> str:
        return (f"null of {self.mass.shape[0]} unit(s) from "
                f"{self.n_permutations} rotations at lag {self.lag}")


@dataclass(frozen=True)
class UnitResult:
    """What one unit's strongest cluster came to."""

    unit: str
    index: int
    p: float                    # of its strongest cluster, before correction
    p_fdr: float
    p_fwer: float
    significant: bool
    n_clusters: int


def permutation_p(null, observed) -> float:
    """How often the null reaches the observed value, plus one for itself.

    The plus one keeps the p value from ever being exactly zero: a
    permutation test cannot tell apart "never" from "not often enough".
    """
    null = np.asarray(null, dtype=np.float64)
    return float((1.0 + np.count_nonzero(null >= observed)) / (null.size + 1.0))


def benjamini_hochberg(p_values) -> np.ndarray:
    """Step-up FDR correction. Returns the adjusted p values, in input order."""
    p_values = np.asarray(p_values, dtype=np.float64)
    count = p_values.size
    if count == 0:
        return p_values.copy()

    order = np.argsort(p_values)
    ranked = p_values[order] * count / np.arange(1, count + 1)
    # A larger p may never end up below a smaller one after scaling.
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]

    out = np.empty(count)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def westfall_young_p(null_mass) -> np.ndarray:
    """(P,) the smallest p any unit reached in each permutation.

    Permutation k is the same rotation for every unit, so the units of one
    permutation are comparable and their minimum is the right statistic for
    controlling the family-wise error.
    """
    null_mass = np.asarray(null_mass, dtype=np.float64)
    units, permutations = null_mass.shape
    if not units:
        return np.ones(0)

    # The p of each null value against its own unit's null.
    order = np.argsort(np.argsort(null_mass, axis=1), axis=1)
    p_each = (permutations - order) / float(permutations)
    return p_each.min(axis=0)


def cycle_shift_null(stim, counts, frames=None, lag: int = 0,
                     n_perm: int = 1000,
                     threshold: float = 3.0, seed: int = 0,
                     stretches=None, connectivity: int = 8,
                     mass_type: str = EXCESS,
                     pixel_mean=None, pixel_std=None,
                     n_effective=None, frame_of=None,
                     correction: str = FANO) -> NullDistribution:
    """Rotates every spike train inside its block and measures what survives.

    stim        (T, H, W)
    counts      (U, T)
    frames      which bins the observed STA used; all of them where the lag
                fits by default
    stretches   where a rotation may happen, as data.stretches gives them;
                one stretch over all bins by default. A rotation must not
                cross a break in time.
    n_effective (U,) independent observations, as sta.n_effective holds them;
                counted from the spike trains by default
    frame_of    (T,) which stimulus frame each bin belongs to, passed on to
                that default count, see the sta module

    The null and the map it is read against have to divide by the same n_eff,
    or the two sides of the test sit on different scales. Pass the observed
    map's n_effective whenever it was counted any other way than the default
    here.
    """
    stim = np.asarray(stim)
    counts = np.atleast_2d(np.asarray(counts, dtype=np.float64))
    n_frames, height, width = stim.shape
    if frames is None:
        frames = np.arange(max(-lag, 0), n_frames - max(lag, 0), dtype=np.int64)
    frames = np.asarray(frames, dtype=np.int64)
    pixels = stim.reshape(n_frames, height * width).T.astype(np.float64)

    blocks = _blocks_of(frames, stretches)
    plan = _rotation_plan(pixels, blocks, lag, n_perm,
                          np.random.default_rng(seed))
    pixel_mean, pixel_std = _baseline(pixels, frames, lag, pixel_mean, pixel_std)

    mass = np.zeros((len(counts), n_perm))
    extent = np.zeros((len(counts), n_perm))
    height_stat = np.zeros((len(counts), n_perm))

    if n_effective is None:
        taken = None if frame_of is None else np.asarray(frame_of)[frames]
        n_effective = effective_count(counts[:, frames], taken, correction)

    for unit, train in enumerate(counts):
        observations = float(np.ravel(n_effective)[unit])
        z = _rotated_z(train, blocks, plan, frames, pixel_mean, pixel_std,
                       observations)
        mass[unit], extent[unit], height_stat[unit] = _largest_clusters(
            z, (height, width), threshold, connectivity, mass_type)

    log.info(f"cycle shift null: {len(counts)} unit(s), {n_perm} rotations, "
             f"{len(blocks)} block(s)")
    return NullDistribution(mass=mass, extent=extent, height=height_stat,
                            threshold=threshold, lag=lag)


def null_of(data, frames=None, lag: int = 0, over: str = FRAME,
            **rest) -> NullDistribution:
    """cycle_shift_null for a Binned, counting observations as sta_of does.

    Pairs with sta_of(data, lags=[lag], over=over). Going through the plain
    cycle_shift_null with data.stim and data.counts leaves it counting over
    bins, and a map read against a null of another count is read against the
    wrong scale.
    """
    from .binning import analysis_frames
    from .sta import frames_of

    frames = analysis_frames(data, [lag]) if frames is None else frames
    return cycle_shift_null(data.stim, data.counts, frames, lag=lag,
                            stretches=data.stretches,
                            frame_of=frames_of(data, over), **rest)


def _rotation_plan(pixels, blocks, lag: int, n_perm: int, rng) -> list[dict]:
    """The stimulus of each block in frequency space, and the shifts to read.

    One rfft per block gives every rotation of that block at once: the circular
    cross correlation of a pixel with the spike train, read at the shift. The
    same shifts serve every unit, which is what makes Westfall-Young valid.
    """
    plan = []
    for first, last in blocks:
        taken = pixels[:, first + lag:last + lag]
        plan.append({"spectrum": fft.rfft(taken, axis=1, workers=-1),
                     "length": last - first,
                     "shifts": rng.integers(0, last - first, size=n_perm)})
    return plan


def _baseline(pixels, frames, lag: int, pixel_mean, pixel_std):
    """The mean and the spread of every pixel over the analysed bins.

    Either may be given, and is then used as it stands.
    """
    if pixel_mean is None or pixel_std is None:
        shown = pixels[:, frames + lag]
        if pixel_mean is None:
            pixel_mean = shown.mean(axis=1)
        if pixel_std is None:
            pixel_std = shown.std(axis=1, ddof=1)
    return np.ravel(pixel_mean), np.ravel(pixel_std)


def _rotated_z(train, blocks, plan, frames, pixel_mean, pixel_std,
               observations: float) -> np.ndarray:
    """(D, P) the z map of one unit under every rotation."""
    totals = None
    for block, (first, last) in enumerate(blocks):
        inside = train[first:last]
        rotated = fft.irfft(plan[block]["spectrum"]
                            * np.conj(fft.rfft(inside, workers=-1)),
                            n=plan[block]["length"], axis=1, workers=-1)
        picked = rotated[:, plan[block]["shifts"]]
        totals = picked if totals is None else totals + picked

    spikes = float(train[frames].sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        z = ((totals / spikes - pixel_mean[:, None])
             / (pixel_std[:, None] / np.sqrt(observations)))
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def _largest_clusters(z, shape, threshold: float, connectivity: int,
                      mass_type: str):
    """(P,) the mass, extent and height of the largest cluster of each rotation."""
    n_perm = z.shape[1]
    mass = np.zeros(n_perm)
    extent = np.zeros(n_perm)
    height = np.zeros(n_perm)

    for permutation in range(n_perm):
        page = z[:, permutation].reshape(shape)
        found = find_clusters(page, threshold, connectivity, mass_type)
        if not found:
            continue
        mass[permutation] = found[0].mass(page, mass_type)
        extent[permutation] = max(cluster.extent for cluster in found)
        height[permutation] = max(cluster.height(page) for cluster in found)
    return mass, extent, height


def _blocks_of(frames, stretches) -> list[tuple[int, int]]:
    """The stretches of bins a rotation may happen inside.

    One per given stretch, cut down to the bins that were analysed.
    """
    # A rotation that left its stretch would move spikes across a break of
    # several minutes.
    if stretches is None:
        return [(int(frames.min()), int(frames.max()) + 1)]

    blocks = []
    for first, last in stretches:
        inside = frames[(frames >= first) & (frames < last)]
        if inside.size:
            blocks.append((int(inside.min()), int(inside.max()) + 1))
    return blocks


def correct_across_units(p_values, null_mass=None, alpha: float = 0.05,
                         method: str = FDR, units=None,
                         n_clusters=None) -> list[UnitResult]:
    """Corrects the smallest cluster p of every unit over all units.

    p_values   (U,) the smallest cluster p per unit, 1.0 where none was found
    null_mass  (U, P) for the Westfall-Young alternative; without it only the
               FDR column is filled
    """
    p_values = np.asarray(p_values, dtype=np.float64)
    p_fdr = benjamini_hochberg(p_values)

    if null_mass is not None and np.size(null_mass):
        minimum = westfall_young_p(null_mass)
        permutations = np.asarray(null_mass).shape[1]
        p_fwer = np.array([(1.0 + np.count_nonzero(minimum <= value))
                           / (permutations + 1.0) for value in p_values])
    else:
        p_fwer = np.full(p_values.shape, np.nan)

    chosen = p_fdr if method == FDR else p_fwer
    names = list(units) if units is not None else [f"unit {i}" for i in
                                                   range(len(p_values))]
    counts = (list(n_clusters) if n_clusters is not None
              else [0] * len(p_values))

    return [UnitResult(unit=names[index], index=index, p=float(p_values[index]),
                       p_fdr=float(p_fdr[index]), p_fwer=float(p_fwer[index]),
                       significant=bool(chosen[index] <= alpha),
                       n_clusters=int(counts[index]))
            for index in range(len(p_values))]


def describe_units(results) -> str:
    """The per unit result as a readable table."""
    if not results:
        return "no unit tested"
    header = (f"{'unit':<18}{'clusters':>9}{'p':>9}{'p_fdr':>9}{'p_fwer':>9}"
              f"  significant")
    lines = [header]
    for result in results:
        lines.append(f"{result.unit:<18}{result.n_clusters:>9}{result.p:>9.4f}"
                     f"{result.p_fdr:>9.4f}{result.p_fwer:>9.4f}"
                     f"  {'yes' if result.significant else ''}")
    return "\n".join(lines)
