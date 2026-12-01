"""Every number the methods paper reports, measured from the exports.

One function per claim in the text, named after the claim. Nothing here is
general purpose: it exists so that each sentence of the manuscript can be
traced to one call, and so that a changed setting shows up in every number at
once.

The recordings are read from the exports pyrave synced (`synced/`, or
PYRAVE_SYNCED), or from the NWB files MEA X exports once PYRAVE_NWB names the
folder that holds them:

    PYRAVE_NWB=/data/nwb jupyter lab paper/Methods_Paper.ipynb

An NWB file that was written from the same sync holds the same frames and the
same spike trains as the export (tests/test_nwb_export.py), so every number
and every panel here comes out the same from either.

The paper runs on the **whole** block, transient included, because that is how
the reported numbers were measured. The light sensitivity project next door
cuts the transient; the two must not be mixed.

    from paper_numbers import SETTING, calibration, fields_and_clusters

    found = fields_and_clusters(1108, SETTING)
"""

import functools
import os
import re
import sys

import numpy as np
import pandas as pd

# The repository this file sits in, so the notebook runs from a clone and
# not only from one machine. `synced` holds the exports the analysis reads;
# PYRAVE_SYNCED points somewhere else when they live outside the clone.
HERE = os.path.dirname(os.path.abspath(__file__))
PYRAVE = os.path.dirname(HERE)
SYNCED = os.environ.get("PYRAVE_SYNCED", os.path.join(PYRAVE, "synced"))
# The same recordings as NWB files, as MEA X exports them with the stimulus
# in them. With PYRAVE_NWB set to the folder that holds them, every number
# and every panel is measured from those files and no export is opened.
NWB = os.environ.get("PYRAVE_NWB", "")
for folder in (HERE, PYRAVE, os.path.join(PYRAVE, "scripts")):
    if folder not in sys.path:
        sys.path.insert(0, folder)

import rf_report                                                  # noqa: E402
from pyrave.rfanalysis import (                                   # noqa: E402
    analysis_frames, binned, compute_sta, find_clusters, frames_of, sta_of,
)
from pyrave.stim import classify_blocks, select_kind              # noqa: E402
from pyrave.syncing import read_export                            # noqa: E402

US_PER_S = 1e6
FRAME_US = 62500

# The four recordings behind Figure 4 and the counts in the text: one culture
# each, the first hour of poisson stimulation of every one.
FOUR = (1108, 1112, 1113, 1114)

# The coverages the protocols are written in. A block measured at 24.1 % was
# asked for 25 %: the panel can only switch whole LEDs. The figures name the
# value that was asked for, as the captions do.
NOMINAL = (0.08, 0.25, 0.5)

# What the paper ran on. The transient is kept, which is what the reported
# numbers were measured with.
#
# `lags` is (first, last) inclusive, in bins of 10.42 ms. The methods text
# says the window ran "from ten bins before to five bins after the bin in
# which the spike fell", so it is (-10, 5) and not the (-4, 1) that stood
# here: with the narrower window the counter phase of a biphasic profile,
# which lies at -100 ms, is outside the map altogether and no unit can be
# counted as biphasic.
SETTING = {
    "kind": "poisson", "which": "first", "skip_s": 0.0,
    "skip_each_block": True, "lag": -1, "lags": (-10, 5),
    # No permutation test runs in this notebook: every count below is a
    # count against the threshold. The key is kept because rf_report wants
    # a complete setting, and it is never used.
    "threshold": 3.0, "min_extent": 3, "permutations": 0,
    "min_spikes": 10, "segment_s": 60.0, "n_boot": 0, "alpha": 0.05,
    "correction": "fano", "connectivity": 8, "method": "fdr",
    "bin_us": 10000,
}


def nwb_of(recid, folder=None) -> str:
    """The NWB file of a recording in a folder, found by its RecID.

    MEA X names the file after the recording, so the RecID is in the name
    and nothing else of the name has to be known.
    """
    folder = folder or NWB
    named = re.compile(rf"RecID[-_]?{int(recid)}(?!\d)", flags=re.IGNORECASE)
    found = sorted(name for name in os.listdir(folder)
                   if name.lower().endswith(".nwb") and named.search(name))
    if len(found) != 1:
        raise FileNotFoundError(
            f"RecID {recid}: expected one NWB file in {folder}, found "
            f"{found if found else 'none'}")
    return os.path.join(folder, found[0])


@functools.lru_cache(maxsize=8)
def _from_nwb(path: str):
    # An NWB file is read into memory as a whole, and a panel asks for its
    # recording several times over. What comes back cannot be written to,
    # so handing out the same one again is safe.
    return read_export(path)


def export_of(recid):
    """The recording an analysis reads: its NWB file where PYRAVE_NWB names
    a folder of them, the export pyrave synced otherwise."""
    if NWB:
        return _from_nwb(nwb_of(recid))
    return read_export(os.path.join(SYNCED, f"RecID-{recid}.zarr"))


def binning_facts(recid=1108) -> dict:
    """How long a bin really is, and how many of them fit in a frame."""
    data = binned(export_of(recid),
                  select_kind(classify_blocks(export_of(recid)), "poisson",
                              "first"), bin_us=SETTING["bin_us"])
    return {"bin_ms": float(np.median(data.durations)) / 1000,
            "bins_per_frame": float(data.bins_per_frame),
            "frame_ms": FRAME_US / 1000,
            "asked_for_ms": SETTING["bin_us"] / 1000}


# --------------------------------------------------- are the maps calibrated

def calibration(recid, setting=None, n_rotations: int = 8,
                n_units: int = 12) -> dict:
    """The spread of a null z map, which has to be one if the maps are right.

    The stimulus is rotated against the spikes, so every unit keeps its rate
    and its bursts and only the assignment to the pictures is destroyed. A
    map built from that has no receptive field in it, so its z values have to
    be standard normal. A spread above one means the map claims more
    certainty than the data carry.
    """
    setting = rf_report.normalised(dict(setting or SETTING))
    export = export_of(recid)
    data = binned(export, rf_report.select(export, setting["kind"],
                                           setting["which"],
                                           setting["skip_s"]),
                  bin_us=setting["bin_us"]).loud()
    frames = analysis_frames(data, [setting["lag"]])
    counts = np.atleast_2d(data.counts)
    loud = np.argsort(-counts[:, frames].sum(axis=1))[:n_units]

    frame_of = frames_of(data, "frame")
    taken = None if frame_of is None else np.asarray(frame_of)[frames]
    spread = []
    rng = np.random.default_rng(0)
    for shift in rng.integers(len(frames) // 8, len(frames) - 1,
                              size=n_rotations):
        rolled = np.roll(data.stim[frames + setting["lag"]], int(shift), axis=0)
        sta = compute_sta(rolled, counts[loud][:, frames],
                          np.arange(len(frames)), lags=(0,),
                          correction=setting["correction"], frame_of=taken)
        spread.extend(np.std(sta.z[:, :, :, 0], axis=(1, 2)).tolist())
    return {"recid": recid, "n_values": len(spread),
            "sd": float(np.mean(spread)), "sd_min": float(np.min(spread)),
            "sd_max": float(np.max(spread))}


# ------------------------------------------------ the fields and the clusters

def _biphasic(sta, row, lag: int, counter: float = 2.0) -> bool:
    """Whether the strongest pixel changes sign at an earlier lag.

    A biphasic profile answers the light one way and then the other. The
    counter phase has to reach counter in z, or every noisy pixel qualifies.
    """
    page = sta.z[row, :, :, sta.lag_index(lag)]
    flat = int(np.argmax(np.abs(page)))
    pixel_row, pixel_column = np.unravel_index(flat, page.shape)
    here = page[pixel_row, pixel_column]
    earlier = [number for number, value in enumerate(sta.lags) if value < lag]
    for number in earlier:
        other = sta.z[row, pixel_row, pixel_column, number]
        if np.sign(other) == -np.sign(here) and abs(other) >= counter:
            return True
    return False


# The two rules the manuscript counts with. They are not the same rule, and
# the two sentences they belong to name different denominators, so keeping
# them apart is the only way both numbers come out.
#
#   a receptive field   at least min_extent pixels above the threshold, at
#                       the lag the figures show (-1). 100 units over the
#                       four recordings, which is the denominator of the
#                       biphasic sentence and, less the one unit missing
#                       from the last hour, of the stability sentence.
#
#   a second component  a further cluster of at least SECOND_EXTENT pixels,
#                       counted at SECOND_LAG. This is the rule that gives
#                       the 21 units the manuscript reports.
SECOND_LAG = 0
SECOND_EXTENT = 2


def _clusters_at(sta, name, setting, lag, min_extent):
    """The clusters of one unit's map at one lag, small ones dropped."""
    page = sta.map_of(sta.unit(name), lag=lag)
    return [cluster for cluster
            in find_clusters(page, setting["threshold"],
                             connectivity=setting["connectivity"])
            if cluster.extent >= min_extent]


def fields_and_clusters(recid, setting=None) -> dict:
    """Units with a field, how large it is, how many clusters, biphasic.

    **No permutation test runs here.** Clusters are counted against the
    threshold and nothing else. A cycle-shift null answers whether a single
    map could have arisen by chance, which is not what any of these
    sentences claims: they count how many units show a thing.
    """
    setting = rf_report.normalised(dict(setting or SETTING))
    export = export_of(recid)
    data = binned(export, rf_report.select(export, setting["kind"],
                                           setting["which"],
                                           setting["skip_s"],
                                           setting.get("skip_each_block",
                                                       True)),
                  bin_us=setting["bin_us"]).loud()
    first, last = setting["lags"]
    sta = sta_of(data, lags=range(first, last + 1),
                 correction=setting["correction"])

    rows = []
    for name in sta.units:
        row = sta.unit(name)
        field = _clusters_at(sta, name, setting, setting["lag"],
                             setting["min_extent"])
        second = _clusters_at(sta, name, setting, SECOND_LAG, SECOND_EXTENT)
        rows.append({
            "recid": recid, "unit": name,
            "n_spikes": int(sta.n_spikes[row]),
            "n_effective": float(sta.n_effective[row]),
            "field_threshold": bool(field),
            "extent": int(max((c.extent for c in field), default=0)),
            "n_clusters": len(field),
            "n_clusters_second_lag": len(second),
            "has_second": bool(len(second) > 1),
            "biphasic": _biphasic(sta, row, setting["lag"]),
            "biphasic_any_sign": _biphasic(sta, row, setting["lag"],
                                           counter=0.0),
        })
    return {"table": pd.DataFrame(rows), "sta": sta, "data": data,
            "export": export}


def pooled(tables) -> dict:
    """The counts the text reports, over the four recordings together."""
    table = pd.concat(tables, ignore_index=True)
    with_field = table[table["field_threshold"]]
    #  the second component is counted at its own lag and its own cluster
    #  size, over the units that have any cluster at that lag
    at_second = table[table["n_clusters_second_lag"] > 0]
    several = at_second[at_second["has_second"]]
    je_aufnahme = {int(recid): float(here["has_second"].mean())
                   for recid, here in at_second.groupby("recid")}
    return {
        "n_units": len(table),
        "n_recordings": table["recid"].nunique(),
        "n_with_field": len(with_field),
        "share_with_field": len(with_field) / max(len(table), 1),
        "extent_median": float(with_field["extent"].median()),
        "extent_upper_quartile": float(with_field["extent"].quantile(0.75)),
        "n_with_field_at_second_lag": len(at_second),
        "n_several": len(several),
        "share_several": len(several) / max(len(at_second), 1),
        "share_several_per_recording": je_aufnahme,
        "n_biphasic": int(with_field["biphasic"].sum()),
        "share_biphasic": float(with_field["biphasic"].mean()),
        "n_biphasic_any_sign": int(with_field["biphasic_any_sign"].sum()),
    }


# ----------------------------------------------------------- the stability

def _field_and_peak(sta, name, setting) -> tuple:
    """(has a field, which pixel is strongest) for one unit of one map."""
    row = sta.unit(name)
    page = sta.map_of(row, lag=setting["lag"])
    clusters = find_clusters(page, setting["threshold"],
                             connectivity=setting["connectivity"])
    # A region of one or two pixels is noise crossing the threshold, which
    # is why the criterion in the methods says "at least three pixels".
    if not any(cluster.extent >= setting["min_extent"]
               for cluster in clusters):
        return False, None
    flat = int(np.argmax(np.abs(page)))
    return True, (flat // page.shape[1], flat % page.shape[1])


def stability(recid, setting=None) -> pd.DataFrame:
    """One row per unit: its field in the first poisson hour and in the last.

    This is the measurement behind "79 % of the units that had an RF in the
    first hour still had one after 16 hours" and behind "in more than half of
    those, the dominant pixel was stationary". A unit counts as having a
    field when its map holds a connected region of at least `min_extent`
    pixels above the threshold; stationary means the strongest pixel is
    literally the same one, not within a tolerance.
    """
    setting = rf_report.normalised(dict(setting or SETTING))
    export = export_of(recid)
    seen = {}
    for which in ("first", "last"):
        here = dict(setting, which=which)
        data = binned(export, rf_report.select(export, here["kind"],
                                               here["which"],
                                               here["skip_s"]),
                      bin_us=here["bin_us"]).loud()
        sta = sta_of(data, lags=(here["lag"],),
                     correction=here["correction"])
        seen[which] = {name: (_field_and_peak(sta, name, here),
                              int(sta.n_spikes[sta.unit(name)]))
                       for name in sta.units}

    both = [name for name in seen["first"] if name in seen["last"]]
    rows = []
    for name in both:
        (first_field, first_peak), first_spikes = seen["first"][name]
        (last_field, last_peak), last_spikes = seen["last"][name]
        rows.append({
            "recid": recid, "unit": name,
            "field_first": first_field, "field_last": last_field,
            "spikes_first": first_spikes, "spikes_last": last_spikes,
            "peak_first": first_peak, "peak_last": last_peak,
            "kept": bool(first_field and last_field),
            "stationary": bool(first_field and last_field
                               and first_peak == last_peak),
            "neighbour": bool(
                first_field and last_field
                and max(abs(first_peak[0] - last_peak[0]),
                        abs(first_peak[1] - last_peak[1])) <= 1),
        })
    return pd.DataFrame(rows)


def stability_pooled(tables) -> dict:
    """The two shares the text reports, over the four recordings together."""
    table = pd.concat(tables, ignore_index=True)
    had = table[table["field_first"]]
    kept = had[had["kept"]]
    return {
        "n_units_in_both_windows": len(table),
        "n_with_field_first": len(had),
        "n_kept": len(kept),
        "share_kept": len(kept) / max(len(had), 1),
        "n_stationary": int(kept["stationary"].sum()),
        "share_stationary_of_kept": float(kept["stationary"].mean())
        if len(kept) else float("nan"),
        "n_neighbour": int(kept["neighbour"].sum()),
        "share_neighbour_of_kept": float(kept["neighbour"].mean())
        if len(kept) else float("nan"),
        "share_stationary_of_all": float(had["stationary"].mean())
        if len(had) else float("nan"),
    }


# ------------------------------------ how many spikes localise a field

def spikes_to_localise(recid, setting=None,
                       shares=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0),
                       seed: int = 0) -> pd.DataFrame:
    """The smallest subset of spikes whose strongest pixel is the final one.

    Spikes are drawn without replacement at a range of fractions, and a map
    is built from each subset. The criterion is that the strongest pixel of
    the subsampled map agrees with the one of the full map **and keeps
    agreeing for every larger subset**. Taking the first subset that happens
    to agree would count a lucky draw at a small sample as sufficient, which
    is the number the text deliberately does not report.

    This is the measurement behind "fewer than 50 spikes, little over a
    minute" and "three quarters reached that point within 150 spikes".
    """
    setting = rf_report.normalised(dict(setting or SETTING))
    export = export_of(recid)
    data = binned(export, rf_report.select(export, setting["kind"],
                                           setting["which"],
                                           setting["skip_s"]),
                  bin_us=setting["bin_us"]).loud()
    lag = setting["lag"]
    frames = analysis_frames(data, [lag])
    counts = np.atleast_2d(data.counts)
    seconds = float(np.asarray(data.durations)[frames].sum()) / US_PER_S
    stimulus = data.stim[frames + lag]
    frame_of = frames_of(data, "frame")
    taken = None if frame_of is None else np.asarray(frame_of)[frames]

    first, last = setting["lags"]
    sta = sta_of(data, lags=range(first, last + 1),
                 correction=setting["correction"])
    strong = [name for name in sta.units
              if _clusters_at(sta, name, setting, lag, setting["min_extent"])]

    rng = np.random.default_rng(seed)
    found = []
    for name in strong:
        row = data.unit(name)
        train = counts[row, frames].astype(np.int64)
        total = int(train.sum())
        if total <= 0:
            continue
        page = sta.map_of(sta.unit(name), lag=lag)
        ziel = int(np.argmax(np.abs(page)))

        agrees, sizes = [], []
        for share in shares:
            thinned = rng.binomial(train, share) if share < 1 else train
            drawn = int(thinned.sum())
            sizes.append(drawn)
            # At half a percent a slow unit can come out with no spikes at
            # all. There is no map to compare then, and the subset counts as
            # not sufficient rather than as an error.
            if drawn == 0:
                agrees.append(False)
                continue
            piece = compute_sta(stimulus, thinned[None, :],
                                np.arange(len(frames)), lags=(0,),
                                correction=setting["correction"],
                                frame_of=taken)
            karte = piece.z[0, :, :, 0]
            agrees.append(int(np.argmax(np.abs(karte))) == ziel)

        # the first subset from which on every larger one agrees too
        genug = None
        for number in range(len(shares)):
            if all(agrees[number:]):
                genug = number
                break
        found.append({"recid": recid, "unit": name, "n_spikes": total,
                      "rate_hz": total / seconds if seconds else np.nan,
                      "n_needed": sizes[genug] if genug is not None else np.nan,
                      "share_needed": shares[genug] if genug is not None
                      else np.nan,
                      "seconds_needed": (sizes[genug] / total * seconds
                                         if genug is not None else np.nan)})
    return pd.DataFrame(found)


def localise_pooled(tables) -> dict:
    """Median and upper quartile of the spikes a field needs."""
    table = pd.concat(tables, ignore_index=True).dropna(subset=["n_needed"])
    return {
        "n_units": len(table),
        "spikes_median": float(table["n_needed"].median()),
        "spikes_upper_quartile": float(table["n_needed"].quantile(0.75)),
        "seconds_median": float(table["seconds_needed"].median()),
        "seconds_upper_quartile": float(table["seconds_needed"].quantile(0.75)),
    }
