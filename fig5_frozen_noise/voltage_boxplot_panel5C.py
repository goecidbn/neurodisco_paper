import pandas as pd
import matplotlib.pyplot as plt
import toml
import h5py 
import numpy as np 
import os 
import seaborn as sns
import quantities as pq
from neo import SpikeTrain
from elephant.spike_train_correlation import spike_time_tiling_coefficient
import re 
from nwb_io import load_nwb_to_dict, load_nwb_stimulus

Experiment = "192blocks"

de_length = 0.0625 #s
base = '2026-04-25T12-59-23_RecID-1216_45613_Typ4-18h-1N-15p4I-1N_pois008_5p4V-5p6V-5p8V-6V_DIV23_HS277'

# ── auto-derived from base ──────────────────────────────────────
match  = re.search(r'RecID-(\d+)_(\d+)', base)
rec_id = int(match.group(1))
MEA    = match.group(2)

data_dir            = r'E:\DataAnalysis\file_code_sharing_figure5\data'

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
    shift = 2 * 2**(32)/100000  # move so it starts at abs(min_negative)
    
    print(f"Shifting negative spikes by {shift:.3f} s so minimum starts at {abs(min_negative):.3f} s")
    
    corrected_spikes = {}
    for key, times in data.items():
        times = np.array(times, dtype=float)
        times[times < 0] += shift
        corrected_spikes[key] = times
    
    return corrected_spikes    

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

def get_average_sttc(sttc_matrix):
    """
    Calculate the average STTC excluding diagonal values.
    
    Args:
        sttc_matrix: n x n numpy array of STTC values
    
    Returns:
        float: average STTC from off-diagonal elements
    """
    # Get upper triangle indices (excluding diagonal)
    n = sttc_matrix.shape[0]
    upper_triangle_indices = np.triu_indices(n, k=1)
    
    # Extract off-diagonal values
    off_diagonal_values = sttc_matrix[upper_triangle_indices]
    
    # Return average
    return np.mean(off_diagonal_values)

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

# Get LED timestamps
led_timestamps = analysis.led_timestamps

# Load LED timestamp indices and shift offsets from CSV
if stimulus_format == 'nwb':
    # one offset per frame, as the correction log has one per line
    led_indices, shift_offsets = np.arange(len(index_offset)), index_offset * de_length
else:
    csv_correction = pd.read_csv(csv_join, usecols=['original_index', 'index_offset'])
    led_indices   = csv_correction['original_index'].values
    shift_offsets = csv_correction['index_offset'].values * de_length

# Full shift array aligned with led_timestamps
full_shift_array = np.zeros(len(led_timestamps))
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

# Load onset_values from grouped_handshakes (single read)
if stimulus_format != 'nwb':   # else read from the NWB file above
    handshake_df = pd.read_csv(handshake_join, usecols=['first_pattern_index', 'voltage', 'pattern', 'percentage'])
for onset, voltage, duration, pct in zip(
    handshake_df['first_pattern_index'].values,
    handshake_df['voltage'].values,
    handshake_df['pattern'].values,
    handshake_df['percentage'].values,):
    if pd.isna(onset):  # skip empty separator rows
        continue
    key = (voltage, pct, duration)
    if key in condition_map:
        onset_values_dict[condition_map[key]].append(onset)
 
# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────

patterns_to_analyze = ['A', 'A2', 'A3', 'A4'] # or: ['B', 'B2', 'B3', 'B4'], or both
dt_values           =  [0.02]
voltages_ordered    = [5.4, 5.6, 5.8, 6.0]
end_offset   = 1760
start_offset = 10.0
i_range      = (0, 2000)
length = "10to120s" #only needed for filename

sns_purples = sns.color_palette("Purples", 20)
voltage_colors   = {6.0: sns_purples[17], 5.8: sns_purples[13], 5.6: sns_purples[8], 5.4: sns_purples[3]} 

# ── Highlighted channels: {channel: colour} ───────────────────────────────────
chosen_channels = {
    'Channel_26_2':  '#882255',   
    'Channel_27_2':  '#AA4499',   
    'Channel_34_2':  '#CC6677',  
}
pattern_to_voltage  = {pat: v for (v, _, _), pat in condition_map.items()}
all_channels = list(all_spike_times_shifted.keys())

# Plot / output settings 
figsize  = (0.6*3.54, 3.1)
pattern_tag = "".join(sorted({p[0] for p in patterns_to_analyze}))   # 'A', 'B' or 'AB', only used for filename
save_dir = r"E:\DataAnalysis\file_code_sharing_figure5\plots"
os.makedirs(save_dir, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Compute per-unit, per-pattern, per-voltage average STTC
# results_per_unit[dt][channel][voltage][pattern] = float (avg STTC)
# ─────────────────────────────────────────────────────────────────────────────
results_per_unit = {dt: {ch: {v: {} for v in voltages_ordered} for ch in all_channels}
                    for dt in dt_values}

for pattern in patterns_to_analyze:
    voltage   = pattern_to_voltage[pattern]
    time_periods = compute_time_periods(onset_values_dict[pattern], led_timestamps, end_offset=end_offset, start_offset=start_offset, i_range=i_range)

    if len(time_periods) == 0:
        continue

    for ch in all_channels:
        for dt in dt_values:
            sttc_matrix = compute_sttc_across_periods(
                all_spike_times_shifted, ch, time_periods, dt=dt
            )
            avg = get_average_sttc(sttc_matrix)
            results_per_unit[dt][ch][voltage][pattern] = avg
            if avg > 0.6:
                print(avg, ch)

    print(f"Pattern {pattern} (voltage {voltage} V): {len(time_periods)} periods done")


# ─────────────────────────────────────────────────────────────────────────────
# Plot: boxplot + stripplot
# x-axis: voltage  |  each point: one average STTC value per unit per pattern
# ─────────────────────────────────────────────────────────────────────────────

for dt in dt_values:
    fig, ax = plt.subplots(figsize=figsize)

    legend_done = set()   # so each channel appears only once in the legend

    for v_idx, voltage in enumerate(voltages_ordered):
        # collect (channel, pattern, value) for every point at this voltage
        entries = [
            (ch, pattern, avg)
            for ch in all_channels
            for pattern, avg in results_per_unit[dt][ch][voltage].items()
            if not np.isnan(avg)
        ]
        if len(entries) == 0:
            continue

        all_vals = np.array([e[2] for e in entries])
        print(f"Voltage {voltage} V | patterns: {set(e[1] for e in entries)} | "
            f"mean={np.mean(all_vals):.3f}, std={np.std(all_vals):.3f}, n={len(all_vals)}")

        color = voltage_colors[voltage]

        ax.boxplot(all_vals, positions=[v_idx], widths=0.4,
                patch_artist=True, showfliers=False,
                medianprops=dict(color='black', linewidth=1.5),
                boxprops=dict(facecolor=color, alpha=0.65, linewidth=0.5),
                whiskerprops=dict(color='black'),
                capprops=dict(color='black'))

        jitter = np.random.uniform(-0.15, 0.15, size=len(all_vals))
        x_pos = v_idx + jitter
        ax.scatter(x_pos, all_vals, color='black', linewidths=0.5, s=15, alpha=0.8, zorder=3)

        # highlight rings: centered on the exact (jittered) position of the dot
        for (ch, pattern, val), x in zip(entries, x_pos):
            if ch in chosen_channels:
                label = None
                if ch not in legend_done:
                    label = ch.replace('Channel_', 'unit ').replace('_', '-')
                    legend_done.add(ch)
                ax.scatter(x, val, s=50, marker='o',
                        facecolors='none', edgecolors=chosen_channels[ch],
                        linewidths=0.8, zorder=5, label=label)

    if legend_done:
        ax.legend(loc='upper left', frameon=False, handletextpad=0.3, borderpad=0.2, fontsize=7)
    ax.set_xticks(np.arange(len(voltages_ordered)))
    ax.set_xticklabels([f'{v} V' for v in voltages_ordered])
    ax.set_xlim(-0.6, len(voltages_ordered) - 0.4)
    ax.set_xlabel('LED driver voltage (V)')
    ax.set_ylabel('Average STTC (per unit per pattern)')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False) 
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    dt_str = str(dt).replace('.', 'p')

    plt.savefig(os.path.join(save_dir, f"STTC-Boxplot-PerPattern_A_dt{dt_str}_{rec_id}_MEA{MEA}_{Experiment}_{length}.svg"), bbox_inches='tight')
    plt.show()
    plt.close(fig)


