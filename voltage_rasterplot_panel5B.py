import pandas as pd
import matplotlib.pyplot as plt
import toml
import h5py 
import numpy as np 
import os 
import seaborn as sns
import re 
from nwb_io import load_nwb_to_dict, load_nwb_stimulus

de_length = 0.0625 #s
Experiment = "192blocks"
base = '2026-04-25T12-59-23_RecID-1216_45613_Typ4-18h-1N-15p4I-1N_pois008_5p4V-5p6V-5p8V-6V_DIV23_HS277'

# ── auto-derived from base ──────────────────────────────────────
match  = re.search(r'RecID-(\d+)_(\d+)', base)
rec_id = int(match.group(1))
MEA    = match.group(2)

data_dir            = r'E:\DataAnalysis\Figure5_code_data\data'

csv_file           = f'{base}_only-de_correction_log.csv'
h5_file            = f'{base}_spikesonly.h5'
nwb_file           = f'{base}.nwb'             # the same units as NWB file, exported by MEA X
spike_format       = 'h5'                      # 'h5': read h5_file, 'nwb': read nwb_file
stimulus_format    = 'npz'                     # 'npz': read led_file and the two csv files, 'nwb': read frames and blocks from nwb_file
led_file           = f'{base}_only-de_corrected.npz'
handshake_csv_file = f'{base}_grouped-handshake.csv'


sns_blues = sns.color_palette("Purples", 20)
voltage_colors   = {6.0: sns_blues[17], 5.8: sns_blues[13], 5.6: sns_blues[8], 5.4: sns_blues[3]} #{6.0: 'C0', 5.5: 'C1', 5.2: 'C2'}

plt.rcParams.update({
    "figure.dpi":        600,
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
    shift = 2 * 2**(32)/100000 
    
    print(f"Shifting negative spikes by {shift:.3f} s so minimum starts at {abs(min_negative):.3f} s")
    
    corrected_spikes = {}
    for key, times in data.items():
        times = np.array(times, dtype=float)
        times[times < 0] += shift
        corrected_spikes[key] = times
    
    return corrected_spikes    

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

def raster_single_channel_multi_voltage(spikes, time_periods_dict, channel, 
                                         voltage_labels, duration=110, tick_step = 10, start_offset = 10.0):
    """
    Raster plot for a single channel across multiple voltage conditions.
    Each condition gets its own labeled section, periods stacked within each.

    Parameters
    ----------
    spikes : dict
        Dictionary with spike times per channel.
    time_periods_dict : dict
        Dict mapping voltage label (e.g. 'B', 'B2') → list of (start, end) tuples.
    channel : str
        Channel to plot.
    unit : str
        Unit label for y-axis title.
    voltage_labels : list
        Ordered list of condition keys, e.g. ['B', 'B2', 'B3', 'B4'].
    duration : float
        Aligned duration per period (s).
    dt : float
        Bin width (s) — kept for API compatibility.
    """
    spike_times = np.asarray(spikes[channel])
 
    total_periods = sum(len(time_periods_dict.get(label, [])) for label in voltage_labels)
 
    fig, ax = plt.subplots(figsize=(7.1, 7.1))
 
    row = 0  # number of periods already drawn (top of the plot = first period)
    for label in voltage_labels:
        periods = time_periods_dict.get(label, [])
 
        # Vertical extent of this condition's band
        band_top    = total_periods - row + 0.5
        band_bottom = band_top - len(periods)
 
        for t_start, t_end in periods:
            y_pos = total_periods - row
            in_period = spike_times[(spike_times >= t_start) & (spike_times <= t_end)] - t_start
            ax.scatter(in_period, np.full(len(in_period), y_pos), s=40, marker="|", linewidth=0.3, color="black")
            
            row += 1
 
        voltage = voltage_map[label]
        bg_color = voltage_colors[voltage]
        ax.axhspan(band_bottom, band_top, facecolor=(*bg_color[:3], 0.65), zorder=0)
        ax.text(-0.01, (band_bottom + band_top) / 2, f"{voltage} V", transform=ax.get_yaxis_transform(), ha='right', va='center', rotation=90, clip_on=False)
 
    ticks = np.arange(0, duration + 1, tick_step)
    tick_labels = [f"{v:g}" for v in ticks + start_offset]
 
    short_label = channel.replace('Channel_', 'unit ').replace('_', '-')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlabel("Time from period onset [s]")
    ax.set_title(short_label)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_xlim(0, duration)
    ax.set_ylim(0.5, total_periods + 0.5)
 
    plt.tight_layout()
    return fig


#Load data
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
patterns = analysis.patterns

#--------------------Shifting--------------------#

# Load LED timestamp indices and shift offsets from CSV
if stimulus_format == 'nwb':
    # one offset per frame, as the correction log has one per line
    led_indices, shift_offsets = np.arange(len(index_offset)), index_offset * de_length
else:
    csv_data_led_index = pd.read_csv(csv_join, usecols=['original_index'])
    csv_data_shift = pd.read_csv(csv_join, usecols=['index_offset'])

    led_indices = csv_data_led_index['original_index'].values
    shift_offsets = csv_data_shift['index_offset'].values * de_length

# shift spikes based on which LED interval they fall into
all_spike_times_shifted = {}

# Create a full shift array aligned with led_timestamps
full_shift_array = np.zeros(len(led_timestamps))

# Map the shifts to their corresponding LED indices
for led_idx, shift_val in zip(led_indices, shift_offsets):
    if led_idx < len(led_timestamps):
        full_shift_array[led_idx] = shift_val

for unit_key in data_dict_corrected.keys():
    spike_times = data_dict_corrected[unit_key]
    
    # Find which LED interval each spike falls into
    interval_indices = np.searchsorted(led_timestamps, spike_times, side='right') - 1
    
    # Clip to valid range
    interval_indices = np.clip(interval_indices, 0, len(full_shift_array) - 1)
    
    # Apply shifts in one operation
    spike_times_shifted = spike_times + full_shift_array[interval_indices]
    
    all_spike_times_shifted[unit_key] = spike_times_shifted

#--------------------Loading timestamps--------------------#

condition_map = {
    (6.0, '8%',  0): 'A',
    (6.0, '8%',  1): 'B',
    (5.8, '8%',  0): 'A2',
    (5.8, '8%',  1): 'B2',
    (5.6, '8%',  0): 'A3',
    (5.6, '8%',  1): 'B3',
    (5.4, '8%',  0): 'A4',
    (5.4, '8%',  1): 'B4',
}
onset_values_dict = {key: [] for key in condition_map.values()}
voltage_map = {label: voltage for (voltage, _, _), label in condition_map.items()}

#Load onset_values from grouped_handshakes
if stimulus_format != 'nwb':   # else read from the NWB file above
    handshake_df = pd.read_csv(handshake_join, usecols=['first_pattern_index', 'voltage', 'pattern', 'percentage'])
for onset, voltage, duration, pct in zip(handshake_df['first_pattern_index'].values, handshake_df['voltage'].values, handshake_df['pattern'].values, handshake_df['percentage'].values,):
    if pd.isna(onset):  # skip empty separator rows
        continue
    key = (voltage, pct, duration)
    if key in condition_map:
        onset_values_dict[condition_map[key]].append(onset)

#--------------------Plotting: single channel, all voltages--------------------#

end_offset   = 1760
start_offset = 10.0
plot_duration = 110

voltage_patterns   = ['A', 'A2', 'A3', 'A4'] #or ['B', 'B2', 'B3', 'B4'] for pattern B

# The following variables are only used for the filename
general_pattern = 'A'
noise_strength = "8per" 
length = "10to120s"

# None = plot all channels; or a single channel / list of channels to plot only those, e.g. 'Channel_36_2'  or  ['Channel_36_2', 'Channel_12_1']
channel_selection = 'Channel_26_2'

# Compute time periods for each voltage condition once
time_periods_per_condition = {}
for pattern in voltage_patterns:
    time_periods_per_condition[pattern] = compute_time_periods(onset_values_dict[pattern], led_timestamps, end_offset=end_offset, start_offset=start_offset, i_range=(0,2000))

save_dir = r"E:\DataAnalysis\Figure5_code_data\plots"
os.makedirs(save_dir, exist_ok=True)
dpi = 1000

all_channels = list(all_spike_times_shifted.keys())
if channel_selection is None:
    channels_to_plot = all_channels
else:
    channels_to_plot = [channel_selection] if isinstance(channel_selection, str) else list(channel_selection)
    missing = [ch for ch in channels_to_plot if ch not in all_spike_times_shifted]
    if missing:
        raise KeyError(f"Channel(s) not found in recording: {missing}. Available: {all_channels}")
 
print(f"Total channels to process: {len(channels_to_plot)}")
 
for ch_idx, selected_channel in enumerate(channels_to_plot):
    print(f"[{ch_idx+1}/{len(all_channels)}] Processing channel: {selected_channel}")

    try:
        fig = raster_single_channel_multi_voltage(
            all_spike_times_shifted,
            time_periods_per_condition,
            channel=selected_channel,
            voltage_labels=voltage_patterns,
            duration=plot_duration,
            start_offset = start_offset)
    
    except Exception as e:
        print(f"  Error processing {selected_channel}: {e}")
        continue


    save_path = (f"{save_dir}\\Colored_Rasterplot_RecID-{rec_id}_MEA{MEA}-{Experiment}_pattern{general_pattern}-{selected_channel}-all-voltages-{noise_strength}-{length}.svg")
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)  
    print(f"  Saved to {save_path}")
