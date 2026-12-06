import os
import numpy as np
from cycler import cycler
import matplotlib.pyplot as plt
from ndpaper.data import nwb_of, output_dir
from ndpaper.figures import save_figure

def apply_style(palette='RdBu_r'):
    cmap = plt.get_cmap(palette)
    colors = cmap(np.linspace(0.0, 1.0, 8))

    plt.rcParams.update({
        'font.family': "sans-serif",
        'font.sans-serif': ["Arial"],
        'font.size': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'axes.linewidth': 0.8,
        'lines.linewidth': 1.5,
        'figure.dpi': 600,
        'axes.titlesize': 13,
        'figure.titlesize': 12,
        'grid.alpha': 0.4,
        'axes.prop_cycle': cycler(color=colors)
    })

apply_style('RdBu_r')

def sta_from_nwb(nwb_path, channels=None, dt=0.01, lags=range(-5, 1), window_s=3600.0,
                 coverage=0.08, correction='fano'):
    """The z maps of the given units (all, if none are named), computed with pyrave from the NWB file.

    The panel shows the maps of the first hour of stimulation, from the blocks
    with 8 % of the LEDs lit, in bins of 10 ms: the blocks that start within window_s of the first one and
    show the given coverage, every frame cut into bins of about dt.

    correction says how spikes that fell on the same picture are counted, see
    pyrave.rfanalysis.sta. 'fano': several spikes on one picture are one look
    at that picture, not several; the z values then have a standard deviation
    of 1 where there is no receptive field. 'none' counts every spike as an
    observation of its own, which is what the panel drawn first did; for a
    unit that fires in bursts its z values come out too large.

    Returns a dict with Channel, Lag, STA, Spike_count, N_effective and
    Stim_duration, one entry per unit and lag.

    The STA itself is computed by pyrave (the copy in `pyrave/` at the root of
    this repository). This function is the only place of this folder that
    calls it.
    """
    from pyrave.rfanalysis import binned, sta_of
    from pyrave.stim import classify_blocks, select_blocks
    from pyrave.syncing import read_export

    export = read_export(nwb_path)
    times = export["time_mcs"]
    kinds = classify_blocks(export)
    first_start = float(times[kinds[0].first]) / 1e6
    blocks = [kind.block for kind in kinds
              if float(times[kind.first]) / 1e6 < first_start + window_s
              and abs(float(kind.coverage) - coverage) < 0.04]
    if not blocks:
        raise ValueError(f"No block with {100 * coverage:g} % of the LEDs lit in the first "
                         f"{window_s:g} s of stimulation in {os.path.basename(nwb_path)}")

    data = binned(export, select_blocks(export, blocks),
                  units=None if channels is None else list(channels),
                  bin_us=int(round(dt * 1e6)))
    sta = sta_of(data, lags=lags, correction=correction)
    seconds = float(np.asarray(data.durations).sum()) / 1e6
    found = {"Channel": [], "Lag": [], "STA": [], "Spike_count": [],
             "N_effective": [], "Stim_duration": []}
    for channel in sta.units:
        row = sta.unit(channel)
        for lag in lags:
            found["Channel"].append(channel)
            found["Lag"].append(int(lag))
            found["STA"].append(sta.z[row, :, :, sta.lag_index(lag)])
            found["Spike_count"].append(int(sta.n_spikes[row]))
            found["N_effective"].append(float(sta.n_effective[row]))
            found["Stim_duration"].append(seconds)
    print(f"STA from {os.path.basename(nwb_path)}: {len(sta.units)} unit(s), blocks {blocks}, "
          f"{seconds:.0f} s of stimulus, correction {correction!r}")
    return {key: np.asarray(value) for key, value in found.items()}

def plot_three_sta(maps, recid, channels, lag=-1, vmin=-40, vmax=40, cmap="RdBu_r", titles=None, figsize=None):
    """Draws the z maps of three units at one lag; maps as sta_from_nwb returns them."""
    d = maps
    all_channels = np.array(d["Channel"], dtype=str)
    lags = np.array(d["Lag"]).astype(int)
    stas = d["STA"]

    if figsize is None:
        figsize = (3.54, 7.1)

    fig, axes = plt.subplots(3, 1, figsize=figsize)
    fig.subplots_adjust(left=0.14, right=0.80, top=0.97, bottom=0.07, hspace=0.08)
    im = None

    for i, (ch, ax) in enumerate(zip(channels, axes)):
        mask = (all_channels == str(ch)) & (lags == int(lag))
        if not np.any(mask):
            raise ValueError(
                f"Could not find (RecID={recid}, Channel={ch}, Lag={lag}) "
                f"in the maps computed from the NWB file"
            )
        idx = np.where(mask)[0][0]
        sta_img = stas[idx]
        im = ax.imshow(sta_img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks([])
        ax.set_yticks([])
        if titles is not None:
            ax.set_ylabel(titles[i], rotation=90, va='center', labelpad=4)
    

    fig.canvas.draw()
    positions = [ax.get_position() for ax in axes]
    y_bottom = min(p.y0 for p in positions)
    y_top = max(p.y1 for p in positions)
    x_right = max(p.x1 for p in positions)

    # Colorbar spanning from the bottom of the last panel to the top of the first
    cax = fig.add_axes([x_right + 0.03, y_bottom , 0.04, y_top - y_bottom])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([vmin, vmin/2, 0, 0.5*vmax, vmax])
    cbar.set_label("z-score", labelpad=0)

# --- Scalebar below last panel ---
    fig.canvas.draw() 
    um_per_pixel = 112
    scalebar_um = 500
    scalebar_px = scalebar_um / um_per_pixel  # ~4.46 pixels, out of 16

    # Fraction of image width the scalebar occupies
    scalebar_frac = scalebar_px / 16

    # Add a small dedicated axes below the last panel
    last_ax = axes[2]
    pos = last_ax.get_position()  # [x0, y0, width, height] in figure coords

    bar_height = 0.02
    gap = 0.0
    bar_ax = fig.add_axes([pos.x0, pos.y0 - gap - bar_height, pos.width, bar_height])
    bar_ax.set_axis_off()

    # Draw scalebar centered under the last panel
    x_center = 0.01
    x0 = x_center - scalebar_frac / 2
    x1 = x_center + scalebar_frac / 2

    bar_ax.plot([x0, x1], [0.5, 0.5],
                color="black", linewidth=2, solid_capstyle="butt",
                transform=bar_ax.transAxes)
    bar_ax.text(x_center, 0.0, f"{scalebar_um} µm",
                color="black", ha="center", va="top",
                transform=bar_ax.transAxes)
    return fig, axes

rec_id = 875
selected_channels = ['Channel_37_1', 'Channel_41_2', 'Channel_75_1']

nwb_file       = nwb_of(rec_id)            # the recording as NWB file: data/<name of the recording>.nwb, see data/README.md
sta_correction = 'fano'                    # 'fano': spikes on the same picture are one observation; 'none': every spike is one, as in the panel drawn first. See README
z_limit        = 20                        # ends of the colour scale. The maps without correction were shown up to 40

if sta_correction not in ('fano', 'none'):
    raise ValueError(f"sta_correction has to be 'fano' or 'none', not {sta_correction!r}")
maps = sta_from_nwb(nwb_file, dt=0.01, correction=sta_correction)

fig, axes = plot_three_sta(
    maps, recid=rec_id, channels=selected_channels,
    lag=-1, vmin=-z_limit, vmax=z_limit,
    titles=["unit 37-1", "unit 41-2", "unit 75-1"])

plot_dir = output_dir('fig5')
plot_tag = "_uncorrected" if sta_correction == 'none' else f"_{sta_correction}"
save_figure(fig, os.path.join(plot_dir, f"STA-{rec_id}_{'-'.join(selected_channels)}{plot_tag}.svg"))
