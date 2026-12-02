"""Receptive fields from the stimulus and the spikes.

Every analysis is one module with three parts: a dataclass for its result, a
function that computes it from plain arrays, and the plots of that result. A
module reaches for another only where the step itself needs it, the way the
sensitivity needs a cluster, so no step has to be run to get at a later one.

    from pyrave.syncing import read_export
    from pyrave.stim import classify_blocks, select_kind
    from pyrave.rfanalysis import binned, sta_of

    export = read_export("synced/RecID-1114.zarr")
    data = binned(export, select_kind(classify_blocks(export), "poisson"))
    sta = sta_of(data, lags=range(0, 4))
    sta.peak_pixel("Channel_53_1")

Copy in neurodisco_paper: only the modules the figures use (binning, sta,
clusters, inference, plots). lnmodel, rates, results, luminance and
sensitivity of pyrave 1.0.0 are not here.
"""

from .clusters import (
    EXCESS, TOTAL, Cluster, cluster_table, count_clusters, describe_counts,
    find_clusters, plot_clusters, with_several,
)
from .clusters import describe as describe_clusters
from .inference import (
    FDR, FWER, NullDistribution, UnitResult, benjamini_hochberg,
    correct_across_units, cycle_shift_null, describe_units, null_of,
    permutation_p, westfall_young_p,
)
from .binning import (
    Binned, analysis_frames, binned, count_into, spike_counts, subdivide,
)
from .plots import (
    electrode_of, outline, plot_lags, plot_null, plot_sta_grid, plot_units,
    plot_z_map, surviving, z_colorbar, z_norm,
)
from .sta import (BIN, FANO, FRAME, KISH, NONE, STA, compute_sta,
                  effective_count, frames_of, pooled_counts, sta_of)

__all__ = [
    "BIN", "FRAME", "effective_count", "frames_of", "pooled_counts",
    "Binned", "Cluster", "EXCESS", "FANO", "FDR", "FWER", "KISH", "NONE",
    "NullDistribution",
    "STA",
    "TOTAL", "UnitResult",
    "analysis_frames", "benjamini_hochberg", "binned", "cluster_table", "compute_sta",
    "correct_across_units", "count_into",
    "cycle_shift_null",
    "count_clusters", "describe_clusters", "describe_counts",
    "with_several",
    "describe_units",
    "electrode_of",
    "find_clusters",
    "null_of", "permutation_p",
    "outline", "plot_clusters", "plot_lags",
    "plot_null", "plot_sta_grid",
    "plot_units", "surviving",
    "plot_z_map",
    "spike_counts", "sta_of", "subdivide",
    "westfall_young_p", "z_colorbar", "z_norm",
]
