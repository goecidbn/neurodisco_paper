# Burst detection on its own: burst masks

This note shows how to use the burst detection of the pipeline without the latency-rank analysis. The input has the same structure as the example data: one HDF5 dataset per channel containing absolute spike times in seconds, plus one or more absolute time intervals to analyze.

## What the detector returns

`burst_mask` is a **population-level time mask**, not one mask per channel. All selected channels contribute to it:

1. A channel-specific ISI threshold is estimated.
2. Runs of at least four spikes with sufficiently short ISIs are retained as that channel's burstlet spikes.
3. A time bin is part of a population burst when at least two channels have burstlet spikes in it.
4. Burst sections separated by fewer than `min_quiet_bins` quiet bins are merged.

The detector returns, per interval:

- `burst_mask`: one Boolean value per time bin after merging (`True` means population burst);
- `burst_activity`: the number of burstlet spikes per bin, before merging.

The same population mask can be used to classify the spikes of every channel (see below).

## Minimal workflow for one interval

Run this from the package root after installing the environment and the package.

```python
from pathlib import Path

import numpy as np
import pandas as pd

from burstcorr.config import AnalysisConfig
from burstcorr.detection import (
    burst_windows_from_detection_results,
    run_burst_detection_over_intervals,
)
from burstcorr.io import load_spike_times

SPIKE_H5 = Path("example_data") / (
    "2025-06-27T17-33-35_RecID-873_45581_Typ4-18h-1N-14p4I-2N_"
    "pois008-025_5p2V-5p5V-6V_DIV22_3_spikesonly.h5"
)
config = AnalysisConfig()
dt_s = config.burst_detect_bin_s

# Dataset names are channel/unit IDs; values are absolute spike times in s.
spikes_by_channel = load_spike_times(SPIKE_H5)

# Replace these with the absolute recording-time limits to analyze.
interval_start_s = 0.0
interval_end_s = 3600.0

intervals = pd.DataFrame(
    {
        "start": [interval_start_s],
        "end": [interval_end_s],
        "pattern": ["recording"],
        "voltage": [np.nan],
    }
)

detection_results = run_burst_detection_over_intervals(
    intervals,
    spikes_by_channel,
    dt_s,
    min_quiet_bins=config.min_quiet_bins,
    isi_slice_kwargs=None,
    burst_slice_kwargs=None,
    threshold_isi_fraction=config.threshold_isi_fraction,
    max_threshold_s=config.max_threshold_s,
    min_isis_for_threshold=config.min_isis_for_threshold,
    min_spikes=config.min_spikes_per_burstlet,
)

result = detection_results[0]
population_burst_mask = np.asarray(result["burst_mask"], dtype=bool)
population_burst_activity = np.asarray(result["burst_activity"])

detection_start_s, detection_end_s = result["detection_interval"]
mask_time_s = detection_start_s + np.arange(population_burst_mask.size) * dt_s
```

The aligned outputs are:

| Object | Shape | Meaning |
|---|---:|---|
| `population_burst_mask` | `(n_time_bins,)` | Merged population burst state |
| `population_burst_activity` | `(n_time_bins,)` | Burstlet spikes per bin before merging |
| `mask_time_s` | `(n_time_bins,)` | Absolute time at the left edge of each mask bin |

With the defaults (`burst_detect_bin_s = 0.01`, `min_quiet_gap_s = 1.0`), internal quiet gaps shorter than 1 s are filled. To obtain the mask without merging, pass `min_quiet_bins=1`.

## Convert the mask to burst intervals

These are the fixed analysis windows used for latency ranking:

```python
burst_windows = burst_windows_from_detection_results(
    [result],
    burst_detect_bin_s=dt_s,
    burst_onset_preroll=config.burst_onset_preroll_s,
    window_size_s=config.burst_window_s,
)[["burst_start", "burst_onset", "burst_end"]]
```

They are **not** the complete durations of the `True` runs in the mask: each row starts 5 ms before a detected rising edge and lasts 100 ms. For the actual start and end of every merged `True` run:

```python
changes = np.diff(np.r_[False, population_burst_mask, False].astype(np.int8))
start_bins = np.flatnonzero(changes == 1)
end_bins = np.flatnonzero(changes == -1)

population_burst_intervals = pd.DataFrame(
    {
        "start_s": detection_start_s + start_bins * dt_s,
        "end_s": detection_start_s + end_bins * dt_s,
    }
)
```

The intervals are half-open: a time belongs to a burst when `start_s <= time < end_s`.

## Classify every spike on every channel

The following creates a dictionary with the same keys as `spikes_by_channel`. Each Boolean array is aligned element-for-element with that channel's spike-time array and is `True` when the spike falls in a population-burst bin.

```python
spike_is_in_population_burst = {}

for channel, spike_times in spikes_by_channel.items():
    spike_times = np.asarray(spike_times, dtype=float)
    spike_mask = np.zeros(spike_times.shape, dtype=bool)

    bin_index = np.floor((spike_times - detection_start_s) / dt_s).astype(np.int64)
    valid = (
        (spike_times >= detection_start_s)
        & (spike_times < detection_end_s)
        & (bin_index >= 0)
        & (bin_index < population_burst_mask.size)
    )
    spike_mask[valid] = population_burst_mask[bin_index[valid]]
    spike_is_in_population_burst[channel] = spike_mask
```

For example, `spikes_by_channel[channel][spike_is_in_population_burst[channel]]` returns all spikes of that channel that occurred during a population burst.

## Several intervals

Pass several rows in `intervals`; the function returns one result per row. Every mask is relative to its own `detection_interval`, so keep that interval together with the mask and do not concatenate masks without accounting for the gaps between intervals.

To reproduce the main analysis for ordinary intervals, use the slice settings of the configuration:

```python
isi_slice_kwargs = dict(config.main_isi_slice_kwargs)      # last 160 s
burst_slice_kwargs = dict(config.main_burst_slice_kwargs)  # last 160 s
```

This analyzes only the last 160 s of each interval. To detect bursts in each complete interval, set `burst_slice_kwargs=None`; thresholds can still be estimated from a 160 s section by keeping `isi_slice_kwargs`.

For long or nonstationary recordings, a single threshold estimated over the entire recording may be inappropriate. Prefer meaningful parent intervals or consecutive chunks, estimate thresholds consistently within them, and keep the absolute time offset stored in each result.

## Channel-level burstlet masks

Three objects answer different questions:

| Object | Definition |
|---|---|
| Population burst mask | One time mask produced jointly from all selected channels (the pipeline output) |
| Per-channel spike membership | One Boolean array per channel, aligned to that channel's spikes, indicating membership in the population mask |
| Per-channel burstlet-bin mask | One Boolean time mask per channel marking bins with that channel's burstlet spikes |

The last one can be built from the detector's intermediate output:

```python
channel_order = list(spikes_by_channel)
channel_burstlet_mask = np.zeros(
    (len(channel_order), population_burst_mask.size),
    dtype=bool,
)

for row, channel in enumerate(channel_order):
    relative_times = np.asarray(
        result["burstlet_data"]["spike_times"][channel],
        dtype=float,
    )
    bin_index = np.floor(relative_times / dt_s).astype(np.int64)
    valid = (bin_index >= 0) & (bin_index < population_burst_mask.size)
    channel_burstlet_mask[row, np.unique(bin_index[valid])] = True
```

Rows follow `channel_order`; columns follow `mask_time_s`. These are bins with qualifying burstlet spikes, not independently detected bursts of each channel.

## Checks before using the mask

- `population_burst_mask.dtype == bool` and `len(mask_time_s) == len(population_burst_mask)`.
- Spike times and interval times are both absolute seconds.
- Plot the mask under a raster for several representative intervals.
- Record the bin width, ISI-threshold settings, minimum burstlet size, interval slicing, and merge gap with the result.
