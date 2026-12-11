"""The four panels of the paper that come from these recordings.

    Figure 4A    two spatiotemporal receptive fields across five lags
    Figure 4E    two cells before and after 16 h of correlated stimulation
    Figure S8A   how the map fills in as spikes accumulate
    Figure S8B   whether the field stays over fourteen hours

B, C, D, F and G of Figure 4 are not from this data and are not here.

Every panel returns the figure and the numbers its caption states, so the
caption can be checked against the picture it describes.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from paper_numbers import (                                       # noqa: E402
    NOMINAL, SETTING, export_of, normalised, select,
)
from pyrave.rfanalysis import (                                   # noqa: E402
    analysis_frames, binned, compute_sta, find_clusters, sta_of,
)
from pyrave.stim import classify_blocks, select_kind              # noqa: E402

FRAME_MS = 62.5

# The five lags the caption names: 100, 40 and 10 ms before the spike, at
# spike time, and 50 ms after. In bins of 10.4167 ms those are the integers
# below, and the real times are what the labels have to say.
LAGS_4A = (-10, -4, -1, 0, 5)


def data_of(recid, which="first", setting=None):
    setting = normalised(dict(setting or SETTING, which=which))
    export = export_of(recid)
    data = binned(export, select(export, setting["kind"],
                                           setting["which"],
                                           setting.get("skip_s", 0.0)),
                  bin_us=setting["bin_us"]).loud()
    return export, data, setting


def _label(lag, bin_ms) -> str:
    """What a lag really is in milliseconds, not what was asked for."""
    return f"{lag * bin_ms:+.0f} ms" if lag else "Spike"


# The colour scales of the z maps: linear, white at 0, the ends (smallest,
# largest z) and the ticks of the bar. Weak pixels stay nearly white.
# 4a has its own slope for each sign, so that the shadow at -104 ms (z about
# -11) reads as clearly as the field (z about 66); 4e is symmetric.
SCALE_4A, TICKS_4A = (-15, 67), (-15, -10, -5, 30, 60)
SCALE_4E, TICKS_4E = (-40, 40), (-40, -20, 0, 20, 40)


def draw_maps(figure, axes, tiles, scale, ticks):
    """Draws (axis, z map, title) tiles on one linear scale with one bar for all.

    The scale is white at 0 and runs to scale[0] in blue and to scale[1] in
    red, each sign with its own slope. The bar takes its room from every tile
    alike, so none comes out smaller than the others.
    """
    from matplotlib.colors import TwoSlopeNorm

    norm = TwoSlopeNorm(vcenter=0.0, vmin=scale[0], vmax=scale[1])
    for achse, z_map, title in tiles:
        picture = achse.imshow(z_map, cmap="RdBu_r", norm=norm,
                               interpolation="nearest")
        achse.set_xticks([]), achse.set_yticks([])
        achse.set_title(title, fontsize=10)
    figure.tight_layout()
    bar = figure.colorbar(picture, ax=np.ravel(axes).tolist(), fraction=0.02,
                          pad=0.02)
    bar.set_ticks(list(ticks))
    bar.set_ticklabels([f"{tick:g}" for tick in ticks])
    bar.set_label("z-score")
    return bar


def strongest_units(recid, n: int = 2, setting=None) -> list:
    """The units with the strongest map, which is what a panel shows."""
    _, data, setting = data_of(recid, "first", setting)
    sta = sta_of(data, lags=LAGS_4A, correction=setting["correction"])
    peak = [(float(np.abs(sta.z[row]).max()), name)
            for row, name in enumerate(sta.units)]
    peak.sort(reverse=True)
    return [name for _, name in peak[:n]]


# ------------------------------------------------------------- Figure 4A

def panel_4a(recid=1108, units=None, setting=None, scale=SCALE_4A,
             ticks=TICKS_4A):
    """Two receptive fields, one row each, five lags across the columns."""
    export, data, setting = data_of(recid, "first", setting)
    bin_ms = float(np.median(data.durations)) / 1000
    sta = sta_of(data, lags=LAGS_4A, correction=setting["correction"])
    units = units or strongest_units(recid, 2, setting)

    figure, axes = plt.subplots(len(units), len(LAGS_4A),
                                figsize=(2.1 * len(LAGS_4A), 2.3 * len(units)),
                                squeeze=False)
    found, tiles = [], []
    for zeile, name in enumerate(units):
        row = sta.unit(name)
        peak_lag, _, _ = sta.peak_pixel(row)
        shadow = float(sta.z[row][:, :, sta.lag_index(-10)].min())
        found.append({"unit": name, "n_spikes": int(sta.n_spikes[row]),
                      "peak_z": float(np.abs(sta.z[row]).max()),
                      "peak_lag": peak_lag,
                      "peak_ms": peak_lag * bin_ms,
                      "shadow_z_at_100ms": shadow})
        for spalte, lag in enumerate(LAGS_4A):
            tiles.append((axes[zeile, spalte], sta.map_of(row, lag=lag),
                          _label(lag, bin_ms) if zeile == 0 else ""))
        axes[zeile, 0].set_ylabel("{} spikes".format(int(sta.n_spikes[row])),
                                  fontsize=8)
    figure.suptitle(f"Figure 4a — RecID-{recid}, first poisson hour, "
                    f"{bin_ms:.2f} ms bins", fontsize=10)
    draw_maps(figure, axes, tiles, scale, ticks)
    return figure, found


# ------------------------------------------------------------- Figure 4E

def panel_4e(recid=1108, units=None, setting=None, scale=SCALE_4E,
             ticks=TICKS_4E):
    """Two cells, their map in the first hour and in the last."""
    maps, counts, peaks = {}, {}, {}
    for which in ("first", "last"):
        export, data, setting = data_of(recid, which, setting)
        sta = sta_of(data, lags=(setting["lag"],),
                     correction=setting["correction"])
        maps[which], counts[which], peaks[which] = sta, {}, {}
        for row, name in enumerate(sta.units):
            counts[which][name] = int(sta.n_spikes[row])
            peaks[which][name] = float(np.abs(sta.z[row]).max())

    both = [name for name in maps["first"].units if name in maps["last"].units]
    if units is None:
        # One cell that keeps its field and one that loses most of it, which
        # is what the caption contrasts.
        order = sorted(both, key=lambda name: peaks["last"][name]
                       / max(peaks["first"][name], 1e-9))
        units = [order[-1], order[0]]

    gap = hours_between(recid)
    figure, axes = plt.subplots(len(units), 2, squeeze=False,
                                figsize=(5.6, 2.7 * len(units)))
    found, tiles = [], []
    for zeile, name in enumerate(units):
        for spalte, which in enumerate(("first", "last")):
            sta = maps[which]
            tiles.append((axes[zeile, spalte],
                          sta.map_of(sta.unit(name), lag=setting["lag"]),
                          "{} spikes".format(counts[which][name])))
        axes[zeile, 0].set_ylabel(name, fontsize=8)
        found.append({"unit": name,
                      "spikes_first": counts["first"][name],
                      "spikes_last": counts["last"][name],
                      "peak_z_first": peaks["first"][name],
                      "peak_z_last": peaks["last"][name]})
    figure.suptitle(f"Figure 4e — RecID-{recid}, {gap:.0f} h of correlated "
                    f"stimulation between the two windows", fontsize=10)
    draw_maps(figure, axes, tiles, scale, ticks)
    return figure, found


def hours_between(recid) -> float:
    """From the end of the first poisson block to the start of the last."""
    export = export_of(recid)
    kinds = [kind for kind in classify_blocks(export)
             if kind.kind == "poisson"]
    times = np.asarray(export["time_mcs"][:], dtype=np.int64)
    ende = float(times[kinds[0].last - 1]) / 1e6
    anfang = float(times[kinds[-1].first]) / 1e6
    return (anfang - ende) / 3600


# ------------------------------------------------------------ Figure S8A

def thin(counts, keep: int, seed: int = 0):
    """`keep` of the spikes in `counts`, drawn without replacement.

    The methods describe exactly this: the spikes of one unit are expanded
    into a list of individual spikes, a fraction f is drawn without
    replacement, and N_f = floor(f * N) of them are kept. The count that
    comes out is therefore fixed, not random.

    Thinning each bin with a binomial instead, which is the obvious
    shortcut, gives a count that scatters around f * N. That is what put
    171 and 20 spikes into the tiles where the figure says 164 and 16.
    """
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    keep = int(min(max(keep, 0), total))
    if keep == total:
        return counts.copy()
    #  one entry per spike, naming the bin it fell in
    bins = np.repeat(np.arange(len(counts)), counts)
    taken = np.random.default_rng(seed).choice(bins, size=keep, replace=False)
    thinned = np.zeros_like(counts)
    np.add.at(thinned, taken, 1)
    return thinned


def panel_s8a(recid=1033, units=None, shares=(0.01, 0.1, 1.0), setting=None,
              seed: int = 0):
    """The same map from a hundredth, a tenth and all of the spikes.

    The colour is the effect size, not z, so that the three tiles can be
    compared: z grows with the square root of the sample and would make the
    largest sample look strongest for that reason alone. All six tiles share
    one scale for the same reason.

    The neurons stand side by side in one row, three tiles each, and are
    named Neuron 1 and 2 as in the caption; their channels are in the
    numbers. The panel has no colour bar: share_scale gives it the scale of
    S8B, whose bar serves both panels.
    """
    export, data, setting = data_of(recid, "", setting)
    lag = setting["lag"]
    frames = analysis_frames(data, [lag])
    counts = np.atleast_2d(data.counts)
    seconds = float(np.asarray(data.durations)[frames].sum()) / 1e6

    if units is None:
        units = strongest_units(recid, 2, dict(setting, which=""))

    # one column per tile, a narrow empty one between the neurons for the
    # name of the second
    gap = 0.3
    ratios = ([1] * len(shares) + [gap]) * len(units)
    ratios = ratios[:-1]
    tiles = [column for column, ratio in enumerate(ratios) if ratio == 1]
    figure = plt.figure(figsize=(1.75 * sum(ratios), 2.3), layout="constrained")
    grid = figure.add_gridspec(1, len(ratios), width_ratios=ratios)
    found, bilder = [], []
    for nummer, name in enumerate(units):
        row = data.unit(name)
        train = counts[row, frames].astype(np.int64)
        total = int(train.sum())
        for spalte, share in enumerate(shares):
            thinned = thin(train, int(np.floor(share * total)), seed)
            piece = compute_sta(data.stim[frames + lag],
                                thinned[None, :], np.arange(len(frames)),
                                lags=(0,), correction=setting["correction"])
            effect = piece.z[0, :, :, 0] / np.sqrt(max(piece.n_effective[0], 1))
            achse = figure.add_subplot(grid[0, tiles[nummer * len(shares) + spalte]])
            achse.set_xticks([])
            achse.set_yticks([])
            n = int(thinned.sum())
            minutes = n / max(total, 1) * seconds / 60
            achse.set_title("{} spikes\n(≈ {:.1f} min)".format(n, minutes),
                            fontsize=8)
            if spalte == 0:
                achse.set_ylabel(f"Neuron {nummer + 1}", fontsize=9)
            bilder.append((achse, effect))
            found.append({"neuron": nummer + 1, "unit": name,
                          "rate_hz": total / seconds, "share": share,
                          "n_spikes": n, "minutes": minutes,
                          "effect_peak": float(np.abs(effect).max()),
                          "z_peak": float(np.abs(piece.z[0, :, :, 0]).max())})

    #  one scale over all six tiles, which is the point of the effect size
    grenze = max(float(np.abs(effect).max()) for _, effect in bilder)
    for achse, effect in bilder:
        achse.imshow(effect, cmap="RdBu_r", vmin=-grenze, vmax=grenze,
                     interpolation="nearest")
    figure.suptitle(f"Supplementary Figure 8a — RecID-{recid}", fontsize=10)
    return figure, found


# ------------------------------------------------------------ Figure S8B

def panel_s8b(recid=1019, unit=None, per_row: int = 8,
              every_h: float = 2.0, setting=None):
    """The same unit's field through fourteen hours, one row per coverage.

    RecID-1019 runs 96 poisson blocks of 4.3 min, one every 9 min over
    14.3 h, alternating between 8 % and 25 % of the LEDs lit. The LED
    driver ran each block at 5.2, 5.5 or 6.0 V, in shuffled order, 16 blocks
    of each coverage at each voltage. The caption describes two rows of
    eight segments each, so eight blocks are taken per coverage, spread
    evenly over the whole recording: each row therefore spans all three
    voltages rather than holding one fixed.

    The hours are counted from the first frame of the first block, which
    starts one hour after the recording does. Each title names the voltage
    of its block: spike count and effect size follow the voltage, not the
    time, and without it a weak tile would read as drift.

    Colour is the effect size, as in S8A, so that segments built on
    different numbers of spikes can be compared at all.
    """
    export, data, setting = data_of(recid, "", setting)
    lag = setting["lag"]
    kinds = {kind.block: kind for kind in classify_blocks(export)}
    times = np.asarray(export["time_mcs"][:], dtype=np.int64)
    start = float(times[0])

    if unit is None:
        unit = strongest_units(recid, 1, dict(setting, which=""))[0]

    # The two coverages the protocol alternates between, read from the
    # patterns themselves so that this file depends on nothing but pyrave.
    # The panel is asked for 8 % and 25 %; measured over the frames of the
    # blocks they are 8.0 % and 25.0 %. (A sync that counted the dark frames
    # after the last picture into the block measured 7.7 % and 24.1 %.)
    poisson = [kind for kind in classify_blocks(export)
               if kind.kind == "poisson"]
    nominal = {kind.block: min(NOMINAL, key=lambda want:
                               abs(want - float(kind.coverage)))
               for kind in poisson}
    hours = {kind.block: (float(times[kind.first]) - start) / 3.6e9
             for kind in poisson}

    # One block every two hours, picked as the block closest to each mark,
    # not every n-th block: the two coverages alternate and their blocks are
    # not evenly spaced, so counting indices lands on a different hour in
    # each row and the two rows no longer line up in time.
    # Exact two hour marks, as the caption says, not the span divided into
    # equal steps: the recording is 14.3 h long, so dividing it gives marks
    # at 2.04, 4.08, 6.12 h and lands on a different block than "every two
    # hours" does.
    marken = np.arange(per_row) * every_h
    coverages = sorted(set(nominal.values()))

    # The first row is placed on the marks; every other row takes the block
    # nearest in time to the one above it. The protocol alternates between
    # the two coverages, so the partner block is the next one in the
    # recording and both rows then stand at the same instant. Placing each
    # row on the marks independently drifts them apart by up to a block,
    # and the shared hour labels above the columns would be wrong for one
    # of the two.
    erste = [kind.block for kind in poisson
             if nominal[kind.block] == coverages[0]]
    anker = []
    for mark in marken:
        best = min(erste, key=lambda block: abs(hours[block] - mark))
        if best not in anker:
            anker.append(best)

    chosen = [(coverages[0], anker)]
    for coverage in coverages[1:]:
        here = sorted(kind.block for kind in poisson
                      if nominal[kind.block] == coverage)
        genommen = []
        for block in anker:
            # the partner is the next block of that coverage, not the
            # nearest one: nearest can reach backwards past the anchor and
            # then the two rows no longer stand at the same instant
            spaeter = [other for other in here if other > block]
            best = spaeter[0] if spaeter else here[-1]
            if best not in genommen:
                genommen.append(best)
        chosen.append((coverage, genommen))

    # The voltage of the LED driver per block, in the order of the blocks.
    # Only the NWB file knows it, from the voltage log of the power supply.
    voltage = export.attrs["block_voltage_v"]
    unknown = [block for _, numbers in chosen for block in numbers
               if voltage[block - 1] is None]
    if unknown:
        raise ValueError(
            f"The NWB file of RecID-{recid} has no voltage for blocks "
            f"{unknown}. It needs the one with the voltage log added "
            f"(data/recordings.toml names its sha256).")

    selection = select_kind(classify_blocks(export), "poisson")
    piece = binned(export, selection, bin_us=setting["bin_us"])
    stamps = np.asarray(piece.times)
    name_row = piece.unit(unit)
    counts = np.atleast_2d(piece.counts)
    frame_of = (np.asarray(piece.frame) if piece.frame is not None else None)

    figure, axes = plt.subplots(len(chosen), per_row, squeeze=False,
                                figsize=(1.75 * per_row, 2.0 * len(chosen)))
    found, bilder = [], []
    for zeile, (coverage, numbers) in enumerate(chosen):
        for spalte in range(per_row):
            achse = axes[zeile, spalte]
            achse.set_xticks([])
            achse.set_yticks([])
            if spalte >= len(numbers):
                achse.set_visible(False)
                continue
            kind = kinds[numbers[spalte]]
            inside = ((stamps >= times[kind.first])
                      & (stamps < times[min(kind.last, len(times) - 1)]))
            taken = analysis_frames(piece, [lag])
            taken = taken[inside[taken]]
            if len(taken) < 50 or counts[name_row, taken].sum() == 0:
                achse.set_visible(False)
                continue
            sta = compute_sta(piece.stim, counts[[name_row]], taken,
                              lags=(lag,), correction=setting["correction"],
                              frame_of=frame_of)
            effect = sta.z[0, :, :, 0] / np.sqrt(max(sta.n_effective[0], 1))
            hour = (float(times[kind.first]) - start) / 3.6e9
            flat = int(np.argmax(np.abs(effect)))
            found.append({
                "block": int(kind.block), "hour": hour,
                "voltage": voltage[kind.block - 1],
                "coverage": float(coverage),
                "coverage_measured": float(kind.coverage),
                "n_spikes": int(counts[name_row, taken].sum()),
                "effect_peak": float(np.abs(effect).max()),
                "peak_pixel": flat,
                "peak_row": flat // effect.shape[1],
                "peak_column": flat % effect.shape[1],
                "z_peak": float(np.abs(sta.z[0, :, :, 0]).max())})
            bilder.append((achse, effect))
            achse.set_title("{:.1f} h ({:.1f} V)\n{} spikes".format(
                hour, found[-1]["voltage"], found[-1]["n_spikes"]),
                fontsize=7)
        axes[zeile, 0].set_ylabel(f"{100 * coverage:.0f}% coverage",
                                  fontsize=8)

    #  one scale for every tile, which is the point of the effect size
    grenze = max(float(np.abs(effect).max()) for _, effect in bilder)
    for achse, effect in bilder:
        picture = achse.imshow(effect, cmap="RdBu_r", vmin=-grenze,
                               vmax=grenze, interpolation="nearest")
    # Attached to every axis, not to the last column alone: taking the room
    # out of one column makes that tile smaller than the fifteen next to it,
    # and in a figure whose whole point is that the tiles are comparable
    # that is the one thing it must not look like.
    bar = figure.colorbar(picture, ax=axes.ravel().tolist(), fraction=0.02,
                          pad=0.015)
    bar.set_label("effect size", fontsize=8)
    figure.suptitle(f"Supplementary Figure 8b — RecID-{recid}, {unit}",
                    fontsize=10)
    return figure, found


def share_scale(*figures) -> float:
    """Give every tile of ``figures`` one colour scale; returns its limit.

    S8A and S8B stand in one figure with one colour bar, the one of S8B, so
    their tiles take the scale of the strongest tile of either. The effect
    size is what makes maps on different numbers of spikes comparable on one
    scale. A colour bar follows the tile it was made from.
    """
    tiles = [image for figure in figures for achse in figure.axes
             for image in achse.images]
    grenze = max(float(np.abs(image.get_array()).max()) for image in tiles)
    for image in tiles:
        image.set_clim(-grenze, grenze)
    return grenze
