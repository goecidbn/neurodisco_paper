import pandas as pd
import matplotlib.pyplot as plt
import toml
import h5py 
import numpy as np 
import os 
import quantities as pq
from neo import SpikeTrain
from elephant.spike_train_correlation import spike_time_tiling_coefficient
from matplotlib.colors import LinearSegmentedColormap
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

#--------------------------------------- Functions ---------------------------------------------------------------------------------------------#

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

def make_custom_cmap():
    rdbu = plt.cm.RdBu
    
    # Negative part: log stretched
    log_points = np.logspace(-0.5, 0, 128)         
    log_points = (log_points - log_points.min()) / (log_points.max() - log_points.min())
    neg = rdbu(0.5 + 0.5 * log_points[::-1])

    # Positive part: linear (0 to 1)
    pos = rdbu(np.linspace(0.5, 0, 128))          # white -> red
    

    colors = np.vstack([neg, pos])
    custom_cmap = LinearSegmentedColormap.from_list('custom_sttc', colors)
    
    return custom_cmap

def compute_sttc_across_periods(spikes, channel, time_periods, dt=0.01):
    """
    Compute STTC values across multiple periods for one channel.
    Periods are realigned to a common [0, duration] window.
    Optional per-period time shifts can be applied.
    """

    duration = time_periods[0][1] - time_periods[0][0]

    spike_trains = []
    for p_idx, (t_start, t_end) in enumerate(time_periods):


        period_spikes = [
            (t - t_start)
            for t in spikes[channel]
            if t_start <= t <= t_end
        ]

        # Keep only spikes within [0, duration]
        period_spikes = [t for t in period_spikes if 0 <= t <= duration]

        spike_trains.append(
            SpikeTrain(
                period_spikes * pq.s,
                t_start=0 * pq.s,
                t_stop=duration * pq.s
            )
        )

    n = len(spike_trains)
    sttc_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            val = spike_time_tiling_coefficient(
                spike_trains[i],
                spike_trains[j],
                dt=dt * pq.s
            )
            sttc_matrix[i, j] = sttc_matrix[j, i] = val
        sttc_matrix[i, i] = 1.0

    return sttc_matrix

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

custom_cmap = make_custom_cmap()

#--------------------------------------- Load data ---------------------------------------------------------------------------------------------#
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

# Load LED timestamp indices and shift offsets from CSV
if stimulus_format == 'nwb':
    # one offset per frame, as the correction log has one per line
    led_indices, shift_offsets = np.arange(len(index_offset)), index_offset * de_length
else:
    csv_data_led_index = pd.read_csv(csv_join, usecols=['original_index'])
    csv_data_shift = pd.read_csv(csv_join, usecols=['index_offset'])

    led_indices = csv_data_led_index['original_index'].values
    shift_offsets = csv_data_shift['index_offset'].values * de_length

# Create a full shift array aligned with led_timestamps
full_shift_array = np.zeros(len(led_timestamps))

# Map the shifts to their corresponding LED indices
for led_idx, shift_val in zip(led_indices, shift_offsets):
    if led_idx < len(led_timestamps):
        full_shift_array[led_idx] = shift_val

# shift spikes based on which LED interval they fall into
all_spike_times_shifted = {}
for unit_key in data_dict_corrected.keys():
    spike_times = data_dict_corrected[unit_key]
    
    # Find which LED interval each spike falls into
    interval_indices = np.searchsorted(led_timestamps, spike_times, side='right') - 1
    
    # Clip to valid range
    interval_indices = np.clip(interval_indices, 0, len(full_shift_array) - 1)
    
    # Apply shifts in one operation
    spike_times_shifted = spike_times + full_shift_array[interval_indices]
    
    all_spike_times_shifted[unit_key] = spike_times_shifted

all_channels = list(all_spike_times_shifted.keys())

print(f"\nAvailable units in recording ({len(all_channels)} total):")
for i, ch in enumerate(all_channels):
    n_spikes = len(all_spike_times_shifted[ch])
    print(f"  [{i:3d}] {ch}  —  {n_spikes} spikes")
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

# Load onset_values from grouped_handshakes
if stimulus_format != 'nwb':   # else read from the NWB file above
    handshake_df = pd.read_csv(handshake_join, usecols=['first_pattern_index', 'voltage', 'pattern', 'percentage'])

for onset, voltage, duration, pct in zip(handshake_df['first_pattern_index'].values, handshake_df['voltage'].values, handshake_df['pattern'].values, handshake_df['percentage'].values,):
    if pd.isna(onset):  # skip empty separator rows
        continue
    key = (voltage, pct, duration)
    if key in condition_map:
        onset_values_dict[condition_map[key]].append(onset)
 
#--------------------------------------- Heatmap settings ---------------------------------------------------------------------------------------------#

dt_heatmap          = 0.02
end_offset          = 1760
start_offset        = 10.0
save_dir            = r"E:\DataAnalysis\Figure5_code_data\plots"
length              = "10to120s" #only used for filename

time_periods_by_pattern = {}
for pattern in ['A', 'A2', 'A3', 'A4', 'B', 'B2', 'B3', 'B4']:
    time_periods_by_pattern[pattern] = compute_time_periods(onset_values_dict[pattern], led_timestamps, end_offset=end_offset, start_offset=start_offset, i_range=(0, 500))

# None = plot all channels; or a single channel / list of channels to plot only those, e.g. 'Channel_36_2'  or  ['Channel_36_2', 'Channel_12_1']
channel_selection   = 'Channel_26_2'

# ─────────────────────────────────────────────────────────────────────────────
#  Layout (identical for every channel)
#  organised by pattern first, then voltage
#  A: 5.4V, 5.6V, 5.8V, 6.0V | B: 5.4V, 5.6V, 5.8V, 6.0V
# ─────────────────────────────────────────────────────────────────────────────
 
voltage_pattern_pairs_bypattern = [
    (5.4, 'A4'), (5.6, 'A3'), (5.8, 'A2'), (6.0, 'A'),
    (5.4, 'B4'), (5.6, 'B3'), (5.8, 'B2'), (6.0, 'B'),
]
voltage_sublabels   = ['5.4V', '5.6V', '5.8V', '6.0V']
pattern_block_labels = ['A', 'B']
 
all_time_periods_bypattern   = []
pattern_separators_bypattern = []  # start index of each voltage group
 
for voltage, pattern in voltage_pattern_pairs_bypattern:
    pattern_separators_bypattern.append(len(all_time_periods_bypattern))
    all_time_periods_bypattern.extend(time_periods_by_pattern[pattern])
 
n_trials_bypattern = len(all_time_periods_bypattern)
 
# Thick separators: every 4 groups = new pattern (A -> B)
tick_separators_bypattern = pattern_separators_bypattern[::4]
 
# Centers of each voltage group (for sublabels)
voltage_group_ends = pattern_separators_bypattern[1:] + [n_trials_bypattern]
voltage_centers = [(s + e) / 2 - 0.5 for s, e in zip(pattern_separators_bypattern, voltage_group_ends)]
 
# Centers of each pattern block (for A / B labels)
pattern_block_starts  = tick_separators_bypattern
pattern_block_ends    = pattern_block_starts[1:] + [n_trials_bypattern]
pattern_block_centers = [(s + e) / 2 - 0.5 for s, e in zip(pattern_block_starts, pattern_block_ends)]
 
dt_str = str(dt_heatmap).replace('.', 'p')
os.makedirs(save_dir, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  Per-channel plotting
# ─────────────────────────────────────────────────────────────────────────────

if channel_selection is None:
    channels_to_plot = all_channels
else:
    channels_to_plot = [channel_selection] if isinstance(channel_selection, str) else list(channel_selection)
    missing = [ch for ch in channels_to_plot if ch not in all_spike_times_shifted]
    if missing:
        raise KeyError(f"Channel(s) not found in recording: {missing}. See the unit list printed above.") 

for channel_of_interest in channels_to_plot:
    print(f"Pattern-organised | Total trials: {n_trials_bypattern} | Channel: {channel_of_interest}")
 
    sttc_matrix_bypattern = compute_sttc_across_periods(all_spike_times_shifted, channel_of_interest, all_time_periods_bypattern, dt=dt_heatmap)
 
    fig, ax = plt.subplots(figsize=(7.1, 7.1))
 
    im = ax.imshow(sttc_matrix_bypattern, vmin=-1, vmax=1, cmap=custom_cmap, aspect='auto', origin='lower')
 
    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02, shrink=0.9, aspect=30)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.set_label('STTC', labelpad=0.6)
 
    # No individual tick labels
    ax.set_xticks(np.arange(n_trials_bypattern))
    ax.set_yticks(np.arange(n_trials_bypattern))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)
 
    # Thick lines between pattern blocks (A | B)
    for sep in tick_separators_bypattern[1:]:
        ax.axhline(sep - 0.5, color='black', linewidth=0.8, linestyle='-')
        ax.axvline(sep - 0.5, color='black', linewidth=0.8, linestyle='-')
 
    # Thin dashed lines between voltage groups within each pattern block
    for sep in pattern_separators_bypattern:
        if sep not in tick_separators_bypattern:
            ax.axhline(sep - 0.5, color='dimgrey', linewidth=0.8, linestyle='--')
            ax.axvline(sep - 0.5, color='dimgrey', linewidth=0.8, linestyle='--')
 
    # ── Voltage sublabels ─────────────────────────────────────────────────────────
    for pair_idx, v_center in enumerate(voltage_centers):
        label = voltage_sublabels[pair_idx % 4]
 
        ax.annotate(label, xy=(v_center, 0), xycoords=('data', 'axes fraction'),
                    xytext=(0, -5), textcoords='offset points',
                    ha='center', va='top', annotation_clip=False, fontsize=8)
 
        ax.annotate(label, xy=(0, v_center), xycoords=('axes fraction', 'data'),
                    xytext=(-5, 0), textcoords='offset points',
                    ha='right', va='center', annotation_clip=False, fontsize=8)
 
    # ── Pattern block labels (A and B) ────────────────────────────────────────────
    for center, label in zip(pattern_block_centers, pattern_block_labels):
        ax.annotate(label, xy=(center, 0), xycoords=('data', 'axes fraction'), xytext=(0, -15), textcoords='offset points', ha='center', va='top', fontweight='bold', annotation_clip=False)
        ax.annotate(label, xy=(0, center), xycoords=('axes fraction', 'data'), xytext=(-15, 0), textcoords='offset points', ha='right', va='center', fontweight='bold', annotation_clip=False)
 
    short_label = channel_of_interest.replace('Channel_', 'unit ').replace('_', '-')
    ax.set_title(f'{short_label}')
 
    plt.tight_layout()
    plt.savefig(f"{save_dir}\\STTC-Heatmap-TrialxTrial-ByPattern_{channel_of_interest}_dt{dt_str}_{rec_id}_MEA{MEA}_{Experiment}_{length}.svg", bbox_inches='tight')
    plt.close()


