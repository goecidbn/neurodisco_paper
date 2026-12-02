"""Pictures of a z map: one unit, every lag, or the whole array.

    from pyrave.rfanalysis import plot_z_map, plot_sta_grid, plot_lags

    plot_z_map(sta.map_of(0), threshold=3)
    plot_lags(sta, unit=0)
    plot_sta_grid(sta, threshold=3)

All of them share one colour scale, built by z_norm():

    |z| up to the threshold   a narrow, almost white band
    above it                  colour growing with log(|z| / threshold)

The same scale for every map lets a noise pixel at z = 3.5 stay pale in any
map while a receptive field at z = 40 is strong. One scale per map would paint
the strongest pixel of an empty map as darkly as a real field. The logarithm
is there because peaks run from about 4 to about 75.
"""

import logging

import numpy as np

log = logging.getLogger(__name__)

# RdBu is the usual diverging pair that stays readable with red-green colour
# blindness; the outline and the frame of a significant unit are kept apart by
# line width rather than by hue.
Z_CMAP = "RdBu_r"
SIGNIFICANT = "#000000"
QUIET = "#bbbbbb"
EMPTY = "#f2f2f2"


def z_norm(threshold: float = 3.0, vmax: float = 50.0,
           noise_share: float = 0.2):
    """A colour scale that keeps everything below the threshold pale.

    noise_share is how much of the scale the band below the threshold gets.
    """
    import matplotlib.colors as mcolors

    vmax = max(float(vmax), 1.5 * threshold)
    half = noise_share / 2
    span = np.log(vmax / threshold)

    def forward(value):
        value = np.asarray(value, dtype=float)
        size = np.abs(value)
        inner = half * np.minimum(size, threshold) / threshold
        with np.errstate(divide="ignore", invalid="ignore"):
            outer = np.clip(np.log(np.maximum(size, threshold) / threshold)
                            / span, 0, 1)
        return 0.5 + np.sign(value) * (inner + (0.5 - half) * outer)

    def inverse(position):
        offset = np.asarray(position, dtype=float) - 0.5
        size = np.abs(offset)
        back = np.where(size <= half, size / half * threshold,
                        threshold * np.exp(np.clip(size - half, 0, None)
                                           / (0.5 - half) * span))
        return np.sign(offset) * back

    return mcolors.FuncNorm((forward, inverse), vmin=-vmax, vmax=vmax)


def z_colorbar(image, axis, threshold: float = 3.0, label: str = "z"):
    """A colour bar with ticks at the threshold and on the scale above it."""
    import matplotlib.pyplot as plt

    vmax = image.norm.vmax
    above = [threshold] + [tick for tick in (5, 10, 20, 50, 100)
                           if threshold < tick <= vmax]
    bar = plt.colorbar(image, ax=axis, fraction=0.046, label=label)
    bar.set_ticks([-tick for tick in above[::-1]] + [0] + above)
    bar.set_ticklabels([f"{tick:g}" for tick in
                        [-tick for tick in above[::-1]] + [0] + above])
    return bar


def outline(axis, mask, color=SIGNIFICANT, width: float = 1.4):
    """Draws the border of a mask onto a map, along the edges of its pixels.

    Two pixels touching at a corner keep one common border.
    """
    # A contour at level 0.5 on a grid this coarse would break that corner
    # into two separate diamonds and make one cluster look like several.
    from matplotlib.collections import LineCollection

    mask = np.asarray(mask, bool)
    rows, columns = mask.shape
    edges = []
    for row, column in np.argwhere(mask):
        top, bottom = row - 0.5, row + 0.5
        left, right = column - 0.5, column + 0.5
        if row == 0 or not mask[row - 1, column]:
            edges.append([(left, top), (right, top)])
        if row == rows - 1 or not mask[row + 1, column]:
            edges.append([(left, bottom), (right, bottom)])
        if column == 0 or not mask[row, column - 1]:
            edges.append([(left, top), (left, bottom)])
        if column == columns - 1 or not mask[row, column + 1]:
            edges.append([(right, top), (right, bottom)])

    if edges:
        axis.add_collection(LineCollection(edges, colors=color,
                                           linewidths=width, zorder=5))


def plot_z_map(z_map, threshold: float = 3.0, roi=None, axis=None,
               vmax: float | None = None, title: str = "", bar: bool = True):
    """Draws one z map, with the outline of a region on top.

    vmax=None uses the shared scale, a number scales to that value instead.
    """
    import matplotlib.pyplot as plt

    z_map = np.asarray(z_map, dtype=np.float64)
    if axis is None:
        _, axis = plt.subplots(figsize=(4.5, 4))

    image = axis.imshow(z_map, cmap=Z_CMAP,
                        norm=z_norm(threshold, 50.0 if vmax is None else vmax),
                        interpolation="nearest")
    if roi is not None and np.any(roi):
        outline(axis, roi)
    if bar:
        z_colorbar(image, axis, threshold)

    axis.set_xticks([]), axis.set_yticks([])
    axis.set_title(title or f"peak |z| {np.abs(z_map).max():.1f}", fontsize=10)
    return axis


def plot_lags(sta, unit=0, threshold: float = 3.0, roi=None, vmax=None,
              ncols: int = 5):
    """Draws the map of one unit at every lag that was computed.

    A real receptive field appears at one lag and fades on both sides; a noise
    cluster is equally strong everywhere.
    """
    import matplotlib.pyplot as plt

    row = sta.unit(unit)
    lags = sta.lags.tolist()
    ncols = min(ncols, len(lags))
    nrows = int(np.ceil(len(lags) / ncols))
    figure, axes = plt.subplots(nrows, ncols, figsize=(2.5 * ncols, 2.7 * nrows),
                                squeeze=False)

    peak = float(np.abs(sta.z[row]).max())
    for number, lag in enumerate(lags):
        axis = axes[number // ncols][number % ncols]
        page = sta.z[row, :, :, number]
        plot_z_map(page, threshold, roi, axis, vmax, bar=False,
                   title=f"lag {lag:+d}: |z| {np.abs(page).max():.1f}")
        if np.abs(page).max() == peak:
            for spine in axis.spines.values():
                spine.set_color(SIGNIFICANT)
                spine.set_linewidth(2.0)
    for number in range(len(lags), nrows * ncols):
        axes[number // ncols][number % ncols].set_visible(False)

    name = sta.units[row] if sta.units else f"unit {row}"
    figure.suptitle(f"{name}: the frame around a spike, lag by lag",
                    fontsize=11, y=0.99)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    return axes


def electrode_of(name: str) -> tuple[int, int] | None:
    """(row, column) of a unit name like Channel_14_1, counting from 1.

    None when the name does not carry an electrode.
    """
    parts = str(name).split("_")
    if len(parts) < 2 or not parts[1].isdigit() or len(parts[1]) != 2:
        return None
    return int(parts[1][0]), int(parts[1][1])


def plot_sta_grid(sta, threshold: float = 3.0, significant=None, rois=None,
                  scale: str = "shared", vmax: float | None = None,
                  lag=None, title: str = ""):
    """Draws the map of every electrode, arranged the way the MEA is.

    One box per electrode holding its 16x16 map, electrode 11 at the bottom
    left and 88 at the top right. The unit with the strongest peak is shown
    where an electrode carries several.

    significant  which units to frame, by name or by number
    rois         (U, H, W) regions to outline, if there are any
    scale        "shared" for one scale over all maps, "per_map" for each map
                 up to its own peak
    """
    import matplotlib.pyplot as plt

    chosen = _strongest_per_electrode(sta, lag)
    marked = {sta.unit(name) for name in (significant or [])}

    # None lets every box scale to its own peak.
    shared = (50.0 if vmax is None else vmax) if scale == "shared" else None

    figure, axes = plt.subplots(8, 8, figsize=(12.5, 13.0))
    shown = 0
    for row in range(8):
        for column in range(8):
            axis = axes[7 - row][column]          # electrode row 1 at the bottom
            found = chosen.get((row + 1, column + 1))
            if found is None:
                _empty_box(axis)
                continue
            number, index = found
            _one_box(axis, sta, number, index, f"{row + 1}{column + 1}",
                     threshold, shared,
                     rois[number] if rois is not None else None,
                     number in marked)
            shown += 1

    how = ("each map up to its own peak" if scale == "per_map"
           else f"one log scale, {threshold:g} to {vmax or 50:g}")
    figure.suptitle(title or
                    f"z map per electrode, strongest unit of each\n"
                    f"{shown} of 64 electrodes in use · thick frame = "
                    f"significant · electrode 11 bottom left · {how} "
                    f"· |z| below {threshold:g} pale",
                    fontweight="bold", fontsize=11, y=0.995)
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    return axes


def _empty_box(axis) -> None:
    """An electrode that carries no unit."""
    axis.set_xticks([]), axis.set_yticks([])
    axis.grid(False)
    axis.set_facecolor(EMPTY)
    for spine in axis.spines.values():
        spine.set_color("#dddddd")


def _one_box(axis, sta, number: int, index: int, electrode: str,
             threshold: float, vmax, roi, marked: bool) -> None:
    """One electrode of the grid: its map, its region and its frame.

    vmax=None scales this map to its own peak.
    """
    axis.set_xticks([]), axis.set_yticks([])
    axis.grid(False)

    page = sta.z[number, :, :, index]
    scale = float(np.abs(page).max()) if vmax is None else vmax
    axis.imshow(page, cmap=Z_CMAP, interpolation="nearest",
                norm=z_norm(threshold, scale))
    if roi is not None and np.any(roi):
        outline(axis, roi, SIGNIFICANT, 1.0)

    for spine in axis.spines.values():
        spine.set_color(SIGNIFICANT if marked else QUIET)
        spine.set_linewidth(2.2 if marked else 0.8)

    tail = str(sta.units[number]).rsplit("_", 1)[-1] if sta.units else ""
    axis.set_title(f"{electrode} · {tail}  |z| {np.abs(page).max():.0f}",
                   fontsize=7, pad=1.5,
                   color="black" if marked else "#777777")


def _strongest_per_electrode(sta, lag=None) -> dict:
    """{(row, column): (unit number, lag index)} of the strongest unit of each."""
    best = {}
    for number in range(sta.n_units):
        place = electrode_of(sta.units[number]) if sta.units else None
        if place is None:
            continue
        index = (int(np.argmax(np.abs(sta.z[number]).max(axis=(0, 1))))
                 if lag is None else sta.lag_index(lag))
        peak = float(np.abs(sta.z[number, :, :, index]).max())
        if place not in best or peak > best[place][0]:
            best[place] = (peak, number, index)
    return {place: (number, index) for place, (_, number, index) in best.items()}


def plot_null(null, unit=0, observed: float | None = None, axis=None,
              kind: str = "mass"):
    """Draws the null distribution of one unit, with the observed value in it.

    kind picks which statistic, "mass", "extent" or "height".
    """
    import matplotlib.pyplot as plt

    values = getattr(null, kind)[int(unit)]
    if axis is None:
        _, axis = plt.subplots(figsize=(4.6, 3.0))

    axis.hist(values, bins=40, color=QUIET, edgecolor="none")
    if observed is not None:
        axis.axvline(observed, color=SIGNIFICANT, linewidth=1.6)
        beyond = (1.0 + np.count_nonzero(values >= observed)) / (values.size + 1.0)
        axis.annotate(f"observed {observed:.1f}, p = {beyond:.4f}",
                      (0.97, 0.93), xycoords="axes fraction", ha="right",
                      fontsize=9)

    axis.set_xlabel(f"largest cluster {kind} of a rotated train")
    axis.set_ylabel("rotations")
    axis.set_title(f"{values.size} rotations at lag {null.lag}, "
                   f"threshold {null.threshold:g}", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)
    return axis


def surviving(clusters, page, null, row, alpha: float = 0.05):
    """The clusters of one unit whose mass beats that unit's null."""
    if null is None:
        return list(clusters)
    from .clusters import EXCESS
    from .inference import permutation_p

    return [cluster for cluster in clusters
            if permutation_p(null.mass[row], cluster.mass(page, EXCESS)) <= alpha]


def plot_units(sta, units, threshold: float = 3.0, lag=None, vmax=None,
               ncols: int = 6, outlines: bool = True, min_extent: int = 1,
               null=None, alpha: float = 0.05, kind: str = "z",
               title: str = ""):
    """Draws the map of every named unit in a grid, one box each.

    units       the units to show, by name or by number
    lag         which lag; the strongest of each unit by default
    outlines    draw the border of every cluster above the threshold
    min_extent  outline only the clusters of at least this many pixels
    null        a NullDistribution with one row per unit of the sta. Given
                one, every cluster is outlined in grey and the ones that beat
                it in black, so what the test keeps stands next to what the
                threshold alone found.
    alpha       the level a cluster has to reach against the null
    kind        "z" or "effect", as in STA.map_of

    Returns the axes.
    """
    import matplotlib.pyplot as plt

    from .clusters import find_clusters

    chosen = [sta.unit(name) for name in units]
    if not chosen:
        raise ValueError("No unit to draw")
    ncols = min(ncols, len(chosen))
    nrows = int(np.ceil(len(chosen) / ncols))
    figure, axes = plt.subplots(nrows, ncols,
                                figsize=(2.3 * ncols, 2.5 * nrows),
                                squeeze=False)

    for number, row in enumerate(chosen):
        axis = axes[number // ncols][number % ncols]
        page = sta.map_of(row, lag, kind)
        found = [cluster for cluster in find_clusters(page, threshold)
                 if cluster.extent >= min_extent]
        kept = surviving(found, page, null, row, alpha)
        plot_z_map(page, threshold, None, axis, vmax, bar=False,
                   title=f"{sta.units[row]}\n{len(found)} cluster(s)"
                         + (f", {len(kept)} kept" if null is not None else ""))
        axis.title.set_fontsize(8)
        if outlines:
            for cluster in found:
                # Grey for what the threshold found, black for what the null
                # left standing. Without a null everything is black.
                survived = any(cluster is other for other in kept)
                outline(axis, cluster.mask,
                        color=SIGNIFICANT if survived else QUIET,
                        width=1.2 if survived else 0.8)
    for number in range(len(chosen), nrows * ncols):
        axes[number // ncols][number % ncols].set_visible(False)

    if title:
        figure.suptitle(title, fontsize=11, y=0.99)
    figure.tight_layout(rect=(0, 0, 1, 0.96 if title else 1.0))
    return axes
