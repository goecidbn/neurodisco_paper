"""Connected regions of a map that stand out from the rest.

Works on any 2-D map, not only on an STA: hand it a z-map, a correlation map
or anything else where neighbouring pixels belonging together is meaningful.

    from pyrave.rfanalysis import find_clusters

    clusters = find_clusters(z_map, threshold=3)
    clusters[0].pixels          # [(row, column), ...]
    clusters[0].peak            # (row, column) of the largest value
    clusters[0].mass            # what a permutation test compares
"""

import logging
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import label

log = logging.getLogger(__name__)

EXCESS = "excess"
TOTAL = "total"


@dataclass(frozen=True)
class Cluster:
    """One connected region above the threshold."""

    sign: int                   # +1 above, -1 below
    mask: np.ndarray = field(repr=False)
    threshold: float = 0.0

    @property
    def pixels(self) -> np.ndarray:
        """(n, 2) the row and column of every pixel in the cluster."""
        return np.argwhere(self.mask)

    @property
    def extent(self) -> int:
        return int(self.mask.sum())

    @property
    def centre(self) -> tuple[float, float]:
        rows, columns = self.pixels.T
        return float(rows.mean()), float(columns.mean())

    def values(self, source) -> np.ndarray:
        """The values of a map inside this cluster."""
        return np.asarray(source)[self.mask]

    def height(self, source) -> float:
        """The largest absolute value inside it."""
        return float(np.abs(self.values(source)).max())

    def peak(self, source) -> tuple[int, int]:
        """Row and column of the largest absolute value."""
        pixels = self.pixels
        return tuple(int(v) for v in pixels[np.argmax(np.abs(self.values(source)))])

    def mass(self, source, kind: str = EXCESS) -> float:
        """How far the cluster rises above the threshold, summed."""
        values = np.abs(self.values(source))
        return float((values - self.threshold).sum() if kind == EXCESS
                     else values.sum())


def _structure(connectivity: int) -> np.ndarray:
    if connectivity == 8:
        return np.ones((3, 3), dtype=int)
    if connectivity == 4:
        return np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    raise ValueError(f"connectivity is 4 or 8, not {connectivity}")


def find_clusters(source, threshold: float, connectivity: int = 8,
                  mass: str = EXCESS) -> list[Cluster]:
    """Connected regions above the threshold, positive and negative apart.

    Returned heaviest first, which is the order a permutation test needs.
    """
    source = np.asarray(source, dtype=np.float64)
    if source.ndim != 2:
        raise ValueError(f"find_clusters works on one 2-D map, got shape "
                         f"{source.shape}")

    structure = _structure(connectivity)
    clusters = []
    for sign in (+1, -1):
        labels, found = label(sign * source > threshold, structure)
        for number in range(1, found + 1):
            clusters.append(Cluster(sign=sign, mask=labels == number,
                                    threshold=threshold))
    return sorted(clusters, key=lambda cluster: cluster.mass(source, mass),
                  reverse=True)


def cluster_table(source, clusters, mass: str = EXCESS) -> list[dict]:
    """One row per cluster, for a report or a csv."""
    return [{
        "cluster": number,
        "sign": cluster.sign,
        "extent": cluster.extent,
        "height": round(cluster.height(source), 4),
        "mass": round(cluster.mass(source, mass), 4),
        "peak_row": cluster.peak(source)[0],
        "peak_column": cluster.peak(source)[1],
        "centre_row": round(cluster.centre[0], 2),
        "centre_column": round(cluster.centre[1], 2),
    } for number, cluster in enumerate(clusters, start=1)]


def describe(source, clusters, mass: str = EXCESS) -> str:
    """The clusters as a readable table."""
    rows = cluster_table(source, clusters, mass)
    if not rows:
        return "(no cluster above the threshold)"
    lines = [f"{'#':>3}{'sign':>6}{'pixels':>8}{'height':>9}{'mass':>10}"
             f"{'peak':>12}{'centre':>16}"]
    for row in rows:
        peak = f"{row['peak_row']},{row['peak_column']}"
        centre = f"{row['centre_row']},{row['centre_column']}"
        lines.append(f"{row['cluster']:>3}{row['sign']:>6}{row['extent']:>8}"
                     f"{row['height']:>9.2f}{row['mass']:>10.2f}"
                     f"{peak:>12}{centre:>16}")
    return "\n".join(lines)


def plot_clusters(source, clusters=None, threshold: float = 3.0, axis=None,
                  cmap: str = "RdBu_r", title: str = ""):
    """Draws a map with the outline of every cluster on top."""
    import matplotlib.pyplot as plt

    from .plots import outline

    source = np.asarray(source, dtype=np.float64)
    clusters = (find_clusters(source, threshold) if clusters is None
                else clusters)

    if axis is None:
        _, axis = plt.subplots(figsize=(4.5, 4))
    limit = float(np.abs(source).max()) or 1.0
    image = axis.imshow(source, cmap=cmap, vmin=-limit, vmax=limit,
                        interpolation="nearest")
    axis.figure.colorbar(image, ax=axis, fraction=0.046)

    for number, cluster in enumerate(clusters, start=1):
        # Along the pixel edges, not as a contour: on a 16x16 grid a contour
        # cuts the corner between two diagonal pixels and draws one cluster
        # as two diamonds.
        outline(axis, cluster.mask, color="black", width=1.2)
        row, column = cluster.peak(source)
        axis.plot(column, row, "x", color="black", markersize=7)
        axis.annotate(str(number), (column, row), textcoords="offset points",
                      xytext=(5, 4), fontsize=8)

    axis.set_xticks([]), axis.set_yticks([])
    axis.set_title(title or f"{len(clusters)} cluster(s) above {threshold:g}",
                   fontsize=10)
    return axis


def count_clusters(sta, threshold: float = 3.0, lag=None,
                   connectivity: int = 8, min_extent: int = 1,
                   null=None, alpha: float = 0.05,
                   mass: str = EXCESS) -> list[dict]:
    """How many clusters the z map of every unit holds, one row each.

    lag          which lag to look at; the strongest of each unit by default
    min_extent   clusters of fewer pixels are not counted
    null         a NullDistribution with one row per unit of the sta, in the
                 same order. Without it every cluster above the threshold is
                 counted; with it only those that survive the test below.
    alpha        the level a cluster has to reach when a null is given

    A receptive field is one region. Two of them in one map mean either a
    second field or a cluster the threshold let through, and which it is can
    only be seen by looking or by testing.

    Testing: the null holds the mass of the *largest* cluster of every rotated
    map, so a cluster that beats it would have been the largest by chance
    about alpha of the time. Reading every cluster of a map against that same
    distribution keeps the error rate over the whole map at alpha, which is
    what makes a second cluster a claim rather than a count.
    """
    from .inference import permutation_p

    if null is not None and null.mass.shape[0] != sta.n_units:
        raise ValueError(
            f"The null covers {null.mass.shape[0]} unit(s) and the STA "
            f"{sta.n_units}. It has to hold one row per unit, in order.")

    rows = []
    for number in range(sta.n_units):
        page = sta.map_of(number, lag)
        found = [cluster for cluster in find_clusters(page, threshold,
                                                      connectivity)
                 if cluster.extent >= min_extent]
        if null is not None:
            found = [cluster for cluster in found
                     if permutation_p(null.mass[number],
                                      cluster.mass(page, mass)) <= alpha]
        rows.append({
            "unit": sta.units[number],
            "n_clusters": len(found),
            "extent": sum(cluster.extent for cluster in found),
            "largest": found[0].extent if found else 0,
            "peak_z": round(found[0].height(page), 3) if found else 0.0,
            "second_z": round(found[1].height(page), 3) if len(found) > 1 else None,
            "signs": "".join("+" if cluster.sign > 0 else "-"
                             for cluster in found),
        })
    return rows


def with_several(rows) -> list[str]:
    """The units whose map holds more than one cluster."""
    return [row["unit"] for row in rows if row["n_clusters"] > 1]


def describe_counts(rows, limit: int = 12) -> str:
    """How often a map holds more than one cluster, and in which units."""
    if not rows:
        return "(no unit)"
    several = [row for row in rows if row["n_clusters"] > 1]
    counted = Counter(row["n_clusters"] for row in rows)

    lines = [f"{len(several)} of {len(rows)} units hold more than one cluster "
             f"({100 * len(several) / len(rows):.1f} %)", ""]
    lines.append(f"{'clusters':>9}{'units':>8}")
    for number in sorted(counted):
        lines.append(f"{number:>9}{counted[number]:>8}")

    if several:
        lines += ["", f"{'unit':<18}{'n':>3}{'largest':>9}{'peak z':>9}"
                      f"{'second z':>10}  signs"]
        for row in sorted(several, key=lambda row: -row["n_clusters"])[:limit]:
            lines.append(f"{row['unit']:<18}{row['n_clusters']:>3}"
                         f"{row['largest']:>9}{row['peak_z']:>9.2f}"
                         f"{row['second_z']:>10.2f}  {row['signs']}")
        if len(several) > limit:
            lines.append(f"{len(several) - limit} further unit(s)")
    return "\n".join(lines)
