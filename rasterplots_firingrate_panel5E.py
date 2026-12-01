import pandas as pd
import matplotlib.pyplot as plt
import toml
import h5py 
import numpy as np 
import os 
import matplotlib.gridspec as gridspec
import re
from nwb_io import load_nwb_to_dict, load_nwb_stimulus

de_length = 0.0625 #s
Experiment = "18h"

base = '2025-06-30T16-24-58_RecID-875_45580_Typ4-18h-1N-14p4I-2N_pois008-025_5p2V-5p5V-6V_DIV25_2'

# ── auto-derived from base ──────────────────────────────────────
match  = re.search(r'RecID-(\d+)_(\d+)', base)
rec_id = int(match.group(1))
MEA    = match.group(2)

data_dir = r"E:\DataAnalysis\file_code_sharing_figure5\data"

csv_file           = f'{base}_only-de_correction_log.csv'
h5_file            = f'{base}_spikesonly.h5'
nwb_file           = f'{base}.nwb'             # the same units as NWB file, exported by MEA X
spike_format       = 'h5'                      # 'h5': read h5_file, 'nwb': read nwb_file
stimulus_format    = 'npz'                     # 'npz': read led_file and the two csv files, 'nwb': read frames and blocks from nwb_file
led_file           = f'{base}_only-de_corrected.npz'
handshake_csv_file = f'{base}_grouped-handshake.csv'

figsize = (3.54, 3.54)
dpi = 600
plt.rcParams.update({
    "figure.figsize":    figsize,
    "figure.dpi":        dpi,
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial"],
    "font.size":         12,
    "axes.labelsize":    10,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
    "lines.linewidth":   1.5,
    "axes.titlesize":    13,
})


class UnitProcessor:
    def __init__(self, data_dict, led_data, rec_id = None, config_file:str='config.toml',  verbose=False):
        with open(config_file, "r") as f:
            config = toml.load(f)
        
        self.dt = config["unit_processor"]["dt"]
        self.save_plots = config["unit_processor"]["save_plots"]
        self.plot_folder = config["unit_processor"]["plot_folder"]
        self.rec_id = rec_id
        
        self.data_dict = data_dict
        self.led_timestamps = led_data['timestamps'] / 1e6
        self.patterns = led_data['patterns']

def load_h5_to_dict(filename):
    """
    Loads an HDF5 file and converts it into a dictionary.

    Args:
        filename (str): Name of the HDF5 file to load.

    Returns:
        dict: Dictionary loaded from the HDF5 file.
    """
    with h5py.File(filename, 'r') as f:
        data = {}
        for key in f.keys():
            value = f[key][()]
            if isinstance(value, np.ndarray):
                data[key] = value
            else:
                data[key] = value[0]
        return data

def fix_spike_times_shift(data):
    
    """
    Fix spike times if recording overflow caused negative values.
    Shifts the negative block so that the minimum negative spike starts at abs(min_negative).
    
    Args:
        spikes (dict): {neuron_id: spike_times}
    
    Returns:
        dict: corrected spike dictionary
    """
    all_times = np.concatenate(list(data.values()))
    
    if not np.any(all_times < 0):
        print("No negative spike times found. Nothing to fix.")
        return {k: np.asarray(v, dtype=float) for k, v in data.items()}
    
    min_negative = np.min(all_times[all_times < 0])
    shift = 2 * 2**(32)/100000  # move so it starts at abs(min_negative)
    
    print(f"Shifting negative spikes by {shift:.3f} s so minimum starts at {abs(min_negative):.3f} s")
    
    corrected_spikes = {}
    for key, times in data.items():
        times = np.array(times, dtype=float)
        times[times < 0] += shift
        corrected_spikes[key] = times
    
    return corrected_spikes    

def channel_to_unit(channel_name):
    # "Channel_45_2" → "45-2"
    parts = channel_name.replace("Channel_", "").split("_")
    return "-".join(parts)

def population_firing_rate(time,data,dt):
    """
    Calculate the population firing rate for each time bin, averaged across all units.

    Parameters
    ----------
    time : list or np.array
        Time bin edges.
    spikes : dict
        Dictionary where each key corresponds to spike times for a given unit/neuron.

    Returns
    -------
    pop_rate : np.array
        Population firing rate (mean spike rate across all units).
    """
    
    spike_counts_per_unit = np.array([np.histogram(data[key], bins=time)[0] for key in data])# Compute spike counts for each key/unit (individual unit spike counts)
    pop_spike_counts = np.mean(spike_counts_per_unit, axis=0) # Calculate the mean spike count across all units for each bin
    
    pop_rate = pop_spike_counts / dt

    return pop_rate

def raster_with_population_rate_clean(spikes, time_periods, selected_channels, hours, duration=60, dt=0.001, start_offset=20, tick_step=10):
    
    n_channels = len(selected_channels)
    
    fig = plt.figure(figsize=(3.54, 3.5))

    # Outer GridSpec: rasters (top) and population rate (bottom)
    outer_gs = gridspec.GridSpec(
        2, 1,
        height_ratios=[n_channels, 1.3],
        hspace=0.1,       # gap between 3rd raster and population rate
    )

    # Inner GridSpec: one row per raster channel, tightly packed
    inner_gs = gridspec.GridSpecFromSubplotSpec(
        n_channels, 1,
        subplot_spec=outer_gs[0],
        hspace=0.03,      #  tight gap between raster rows
    )

    # Raster axes (all share x with the first), then the population rate axis
    axes = []
    for i in range(n_channels):
        if i == 0:
            ax = fig.add_subplot(inner_gs[i])
        else:
            ax = fig.add_subplot(inner_gs[i], sharex=axes[0])
        axes.append(ax)
    axes.append(fig.add_subplot(outer_gs[1], sharex=axes[0]))

    # ---------- RASTER PLOTS ----------
    for ci, key in enumerate(selected_channels):
        ax_raster = axes[ci]

        if key not in spikes:
            print(f"Channel {key} not found.")
            continue
        
        
        for p, (t_start, t_end) in enumerate(time_periods):
            seg_spikes = [t - t_start for t in spikes[key] if t_start <= t <= t_end]
            y_offset = len(time_periods) - p
            ax_raster.scatter(
                seg_spikes,
                [y_offset] * len(seg_spikes),
                s=40,
                marker="|",
                linewidth=0.4,
                color="black",
            )

        ax_raster.set_ylabel(f"unit\n{channel_to_unit(key)}", rotation=90, labelpad=20, va='center')
        ax_raster.set_yticks([])
        ax_raster.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
        for side in ('top', 'right', 'bottom', 'left'):
            ax_raster.spines[side].set_visible(False)
        ax_raster.set_xlim(0, duration)
        ax_raster.set_ylim(0, len(time_periods) + 1)

    # ---------- POPULATION FIRING RATE ----------
    ax_pfr = axes[-1]
    colors = ["black", "blue", "green", "orange"]
    t_bins = np.arange(0, duration + dt, dt)

    for p, (t_start, t_end) in enumerate(time_periods):
        period_spikes = {
            ch: [t - t_start for t in spikes[ch] if t_start <= t <= t_end]
            for ch in spikes
        }
        pop_rate = population_firing_rate(t_bins, period_spikes, dt)
        ax_pfr.plot(
            t_bins[:-1],
            pop_rate,
            color=colors[p % len(colors)],
            label=f"P{p+1} ({hours[p]}h)" if p < len(hours) else f"P{p+1}"
        )
    
    ticks = np.arange(0, duration + 1, tick_step)   
    
    ax_pfr.set_xlabel("Time from period onset [s]")
    ax_pfr.set_ylabel("$\\nu_{pop}$ [Hz]")
    ax_pfr.legend(bbox_to_anchor=(1, 1.2), frameon=False, loc="upper right", ncols = 1)
    ax_pfr.set_xticks(ticks)
    ax_pfr.set_xticklabels([f"{v:g}" for v in ticks + start_offset])
    ax_pfr.set_yticks([0, 200, 400])
    ax_pfr.spines['top'].set_visible(False)
    ax_pfr.spines['right'].set_visible(False)
    ax_pfr.set_xlim(0, duration)

    fig.subplots_adjust(
        left=0.16,
        right=0.97,
        top=0.97,
        bottom=0.15,
    )

    return fig

def compute_time_periods(onset_values, led_timestamps, i_range=(300, 331), end_offset=960, start_offset = 20.0):
    start_index, end_index = [], []
    start, end = [], []
    for onset in onset_values:
        for i in range(*i_range):
            diff = led_timestamps[onset + i] - led_timestamps[onset]
            if diff >= start_offset:
                start.append(led_timestamps[onset + i])
                start_index.append(onset+i)
                end.append(led_timestamps[onset + i + end_offset])
                end_index.append(onset+i+end_offset)
                break
    return list(zip(start, end))

#--------------------------------------- Load data ---------------------------------------------------------------------------------------------#
h5_filename = os.path.join(data_dir, h5_file)
led_filename = os.path.join(data_dir, led_file)
config_file = os.path.join(data_dir, 'config.toml')
csv_join = os.path.join(data_dir, csv_file)
handshake_join = os.path.join(data_dir, handshake_csv_file)

if spike_format == 'nwb':
    data_dict = load_nwb_to_dict(os.path.join(data_dir, nwb_file))
else:
    data_dict = load_h5_to_dict(h5_filename)
if stimulus_format == 'nwb':
    # frame times, stimulation blocks (with their voltage) and the frames the
    # LED log lost, all from the NWB file
    led_data, handshake_df, index_offset = load_nwb_stimulus(os.path.join(data_dir, nwb_file))
else:
    led_data = np.load(led_filename, allow_pickle=True)

data_dict_corrected = fix_spike_times_shift(data_dict)

analysis = UnitProcessor(data_dict_corrected, led_data, config_file=config_file, rec_id = rec_id, verbose = False)

# Get LED timestamps and patterns 
led_timestamps = analysis.led_timestamps

#--------------------Shifting--------------------#

# Load LED timestamp indices and shift offsets from CSV
if stimulus_format == 'nwb':
    # one offset per frame, as the correction log has one per line
    led_indices, shift_offsets = np.arange(len(index_offset)), index_offset * de_length
else:
    csv_correction = pd.read_csv(csv_join, usecols=['original_index', 'index_offset'])
    led_indices   = csv_correction['original_index'].values
    shift_offsets = csv_correction['index_offset'].values * de_length

# Create a full shift array aligned with led_timestamps
full_shift_array = np.zeros(len(led_timestamps))
for led_idx, shift_val in zip(led_indices, shift_offsets):
    if led_idx < len(led_timestamps):
        full_shift_array[led_idx] = shift_val

# shift spikes based on which LED interval they fall into
all_spike_times_shifted = {}
for unit_key in data_dict_corrected.keys():
    spike_times = data_dict_corrected[unit_key]
    
    interval_indices = np.searchsorted(led_timestamps, spike_times, side='right') - 1
    interval_indices = np.clip(interval_indices, 0, len(full_shift_array) - 1)
    spike_times_shifted = spike_times + full_shift_array[interval_indices]
    all_spike_times_shifted[unit_key] = spike_times_shifted

print(all_spike_times_shifted.keys())

#--------------------Loading timestamps--------------------#

condition_map = {
    (6.0, '8%',  0): 'A',
    (6.0, '8%',  1): 'B',
    (6.0, '8%',  2): 'C',
    (6.0, '8%',  3): 'D',
    (5.5, '8%',  0): 'A2',
    (5.5, '8%',  1): 'B2',
    (5.5, '8%',  2): 'C2',
    (5.5, '8%',  3): 'D2',
    (5.2, '8%',  0): 'A3',
    (5.2, '8%',  1): 'B3',
    (5.2, '8%',  2): 'C3',
    (5.2, '8%',  3): 'D3',
    (6.0, '25%',  0): 'A25',
    (6.0, '25%',  1): 'B25',
    (6.0, '25%',  2): 'C25',
    (6.0, '25%',  3): 'D25',
    (5.5, '25%',  0): 'A25_2',
    (5.5, '25%',  1): 'B25_2',
    (5.5, '25%',  2): 'C25_2',
    (5.5, '25%',  3): 'D25_2',
    (5.2, '25%',  0): 'A25_3',
    (5.2, '25%',  1): 'B25_3',
    (5.2, '25%',  2): 'C25_3',
    (5.2, '25%',  3): 'D25_3',
}

pattern_info = {label: (voltage, pct) for (voltage, pct, _), label in condition_map.items()}
onset_values_dict = {key: [] for key in condition_map.values()}

# Load onset_values from grouped_handshakes (single read)
if stimulus_format != 'nwb':   # else read from the NWB file above
    handshake_df = pd.read_csv(handshake_join, usecols=['first_pattern_index', 'voltage', 'pattern', 'percentage', 'handshake_num'])
for onset, voltage, duration, pct, handshake in zip(handshake_df['first_pattern_index'].values, handshake_df['voltage'].values, handshake_df['pattern'].values, handshake_df['percentage'].values, handshake_df['handshake_num'].values,):
    if pd.isna(onset):  # skip empty separator rows
        continue
    if handshake in (0, 95):         # skip invalid handshakes (for recording ID 842 to 1024)
        continue
    key = (voltage, pct, duration)
    if key in condition_map:
        onset_values_dict[condition_map[key]].append(onset)

#--------------------Plotting information, loading timestamps, plotting--------------------#
current_pattern = 'A'
selected_channels = ["Channel_37_1", "Channel_41_2", "Channel_75_1"]

start_offset = 20 # s after stimulus onset at which each period starts
plot_duration = 60 # s shown per period

# Filename labels, derived from the chosen pattern so they can't go out of sync
general_pattern = current_pattern[0]
pattern_voltage, pattern_pct = pattern_info[current_pattern]
voltage_tag = f"{pattern_voltage:g}V"
noise_tag   = pattern_pct.replace('%', 'per')
length      = f"{start_offset:g}to{start_offset + plot_duration:g}s"

time_periods = compute_time_periods(onset_values_dict[current_pattern], led_timestamps, start_offset=start_offset, i_range=(0,2000))
selected_hours = [round(t_start / 3600, 2) for t_start, t_end in time_periods]


fig = raster_with_population_rate_clean(
    all_spike_times_shifted, time_periods, 
    selected_channels = selected_channels, hours = selected_hours, duration=plot_duration, dt=0.001, start_offset=start_offset)

file_stem = (
    f"Rasterplot_RecID-{rec_id}_MEA{MEA}-{Experiment}_pattern{general_pattern}-"
    f"{'_'.join(selected_channels)}-{voltage_tag}-{noise_tag}-{length}"
)

plot_dir = r"E:\DataAnalysis\file_code_sharing_figure5\plots"
os.makedirs(plot_dir, exist_ok=True)
fig.savefig(os.path.join(plot_dir, f"{file_stem}.svg"))

plt.show()