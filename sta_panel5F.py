import os
import sys
import numpy as np
from cycler import cycler
import matplotlib.pyplot as plt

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

module_path = os.path.abspath(os.path.join('../modules'))
if module_path not in sys.path:
    sys.path.append(module_path)

def _find_recid_file(export_dir, recid, dt=None):
    files = [f for f in os.listdir(export_dir)
             if f.startswith(f"sta_export_recid_{recid}") and f.endswith(".npz")]

    if not files:
        raise FileNotFoundError(f"No export file found for RecID {recid} in {export_dir}")

    if dt is not None:
        dt_tag = f"_dt{dt:.6g}s"
        dt_files = [f for f in files if dt_tag in f]
        if dt_files:
            files = dt_files

    return os.path.join(export_dir, sorted(files)[-1])

def plot_three_sta(export_dir, recid, channels, lag=-1, dt=None, vmin=-40, vmax=40, cmap="RdBu_r", titles=None, figsize=None):

    npz_path = _find_recid_file(export_dir, recid, dt=dt)
    d = np.load(npz_path, allow_pickle=True)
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
                f"in {os.path.basename(npz_path)}"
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

export_dir = r"E:\DataAnalysis\file_code_sharing_figure5\data\STA"
rec_id = 875
selected_channels = ['Channel_37_1', 'Channel_41_2', 'Channel_75_1']
fig, axes = plot_three_sta(
    export_dir,recid=rec_id,channels=selected_channels,
    lag=-1,dt=0.01,vmin=-40,vmax=40,
    titles=["unit 37-1", "unit 41-2", "unit 75-1"])

plot_dir = r"E:\DataAnalysis\file_code_sharing_figure5\plots"
os.makedirs(plot_dir, exist_ok=True)
fig.savefig(os.path.join(plot_dir, f"STA-{rec_id}_{selected_channels}.svg"))

plt.show()