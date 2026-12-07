# Fig. 2 and 3: firing rates, bursts, and burst latency-rank correlation
**Author: Cyprian Sebastian Adler
Date: 02.09.2026**

This package detects population bursts in long multichannel spike recordings, summarizes firing rates and burst statistics over the recording, and tests whether neurons preserve their relative first-spike order across bursts. The two notebooks are thin callers: all computation is done by the `burstcorr` package, and the notebooks supply the recording and figure-specific settings.

`firing_rate_overview.ipynb` makes the firing-rate overview of Fig. 2, `burst_correlation_pipeline.ipynb` the burst-order figure of Fig. 3. Both read the NWB file of RecID 873 from `data/` at the root of the repository (see `data/README.md`).

## What the pipeline calculates

For each requested condition, the pipeline:

1. selects the relevant stimulus intervals;
2. detects unit-level burstlets using adaptive interspike-interval (ISI) thresholds;
3. combines burstlets across units into a population burst mask;
4. merges burst sections separated by a quiet gap shorter than `min_quiet_gap_s` (the only burst-merging rule);
5. converts population-burst onsets into fixed 100 ms analysis windows;
6. calculates each active neuron's first-spike latency and rank in each window;
7. builds a consensus rank reference from the bursts of the first spontaneous interval (0–277 s in the example; `n_reference_intervals`);
8. compares every other burst with that reference;
9. calculates all eligible within-condition burst-pair rank similarities; and
10. separately analyzes the first detected burst after stimulation onset.

The default rank-similarity statistic is Kendall's tau-b. Only neurons active in both compared bursts are used, and a comparison requires at least `min_overlap` shared neurons.

## Files

| Path | Purpose |
|---|---|
| `burst_correlation_pipeline.ipynb` | Burst statistics, burst-order overview figure, and all-to-all similarity matrices (about 5 min) |
| `firing_rate_overview.ipynb` | Firing-rate overview figure, burst statistics over time, and population-MFR table (about 1 min) |
| `burstcorr/config.py` | Analysis parameters and conditions; the single place to change them |
| `burstcorr/style.py` | Colors, condition labels, axis labels, and Matplotlib settings shared by all figures |
| `burstcorr/io.py` | Loading of spike times and stimulus intervals: the NWB file of a recording (read by `ndpaper.nwb`), or a spike-time HDF5 file and an interval CSV |
| `burstcorr/stimuli.py` | Stimulus table, interval selection and slicing, example events |
| `burstcorr/detection.py` | ISI thresholds, burstlets, population burst mask, quiet-gap merging, burst windows |
| `burstcorr/burst_stats.py` | Burst statistics per detection interval and per condition |
| `burstcorr/rates.py` | Firing rates per window, relative to baseline, and population rate |
| `burstcorr/ranks.py` | First-spike latencies, midranks, latency order, consensus reference |
| `burstcorr/similarity.py` | Overlap-aware Kendall/Spearman similarity and clustering of similarity matrices |
| `burstcorr/pipeline.py` | `analyze_recording` and `compute_burst_statistics` |
| `burstcorr/plot_*.py` | Figures; they only read precomputed results |
| `burstcorr/csv_converter.py` | Conversion of stimulation-event CSV files into the interval table format |
| `tests/` | Tests (`python -m pytest` at the root of the repository) |
| `BURST_MASK_NOTE.md` | Using the burst detection on its own to obtain burst masks |

## Installation

The package is installed with the repository: the environment of the root `README.md` installs `burstcorr` together with `ndpaper`, which finds and reads the NWB file.

## Input data

In this repository both notebooks read one file, the NWB file of the recording (see [NWB file](#nwb-file-exported-by-mea-x)). The package also reads the two files the analysis was first run with, described here because the interval table of the recording is kept as a reference (`reference/fig2_fig3/RecID-873_stimulus_intervals.csv`).

### Spike-time HDF5 file

The HDF5 root contains one dataset per unit. Each dataset is a one-dimensional array of spike times on the recording's absolute time axis, in seconds. Unit identifiers are the dataset names. Negative spike times are rejected.

The NWB file that the MEA X export writes next to the spike-time file (`python -m meax.export <store.zarr>`) can be used instead: point `SPIKE_SOURCE` at the `.nwb` file. Its units table holds the same spike trains under the same names (`units/unit_name`); it is read with h5py, so no additional package is needed. Spike times exported by MEA X are already corrected for the sample-counter wrap-around.

The spike-time file of RecID 873 contained spike times after correction for the 32-bit sample-counter wrap-around of the acquisition export (times that had wrapped to negative values were shifted by 2 × 2^31 samples / 50 kHz = 85 899.346 s). No correction is applied during the analysis.

### Stimulus-interval CSV file

| Column | Meaning |
|---|---|
| `start` | Interval start in absolute recording seconds |
| `end` | Interval end in absolute recording seconds |
| `pattern` | Stimulation pattern, or `spont` for spontaneous intervals |
| `voltage` | Stimulation voltage; empty for spontaneous intervals |

Optional `wid` and `filename` columns are retained. If absent, the pipeline creates an interval identifier and an empty filename field. Spike times and interval boundaries must use the same clock and units. Event-style stimulation files can be converted with `burstcorr.csv_converter.convert_recording_csv` (optional cell in `burst_correlation_pipeline.ipynb`).

### NWB file exported by MEA X

The NWB file of a recording (`python -m meax.export <store.zarr>`) holds both inputs once its stimulus has been synced: the notebooks point `SPIKE_SOURCE` and `STIM_SOURCE` at the same `.nwb` file. It is read with h5py by `ndpaper.nwb`.

The stimulus intervals come from its table of stimulation blocks (`intervals/stimulus_blocks`), loaded with `burstcorr.io.load_stimulus_table`:

- Each block is one stimulation interval, from the start of its first frame to the end of its last. Its `pattern` is the fraction of lit LEDs stated in the recording name (`coverage_nominal`, e.g. `0.08`), its `voltage` the voltage of the LED driver.
- The time before, between and after the blocks is filled with spontaneous intervals, from zero to the end of the recording. A stretch longer than `spont_max_s` (300 s by default) is divided into the smallest number of equal parts no longer than that. With this rule the blocks of RecID 873 give exactly its interval table: 13 spontaneous intervals of 276.9 s in the first hour, so the reference interval stays 0–277 s.
- The voltage of a block is not part of the LED log. For a recording that ran at several voltages it has to be written into the NWB file from the table of conditions of the experiment (`python -m meax.export <file.nwb> --conditions <table.csv>`); the interval CSV described above is such a table. A file whose blocks carry no voltage is rejected with a message that says so.

## Running the notebooks

Open either notebook and run all cells; no edits are needed once the NWB file of RecID 873 is in `data/`. `python make_figures.py fig2_fig3` at the root of the repository runs both and writes the executed notebooks to `outputs/fig2_fig3/`. To analyze another recording, change `RECID` in the input cell.

### Conditions and parameters

Conditions and all analysis parameters are defined once in `burstcorr/config.py` and used by both notebooks:

```python
CONDITIONS = (
    ("spont", None),
    ("0.08", 5.2), ("0.08", 5.5), ("0.08", 6.0),
    ("0.25", 5.2), ("0.25", 5.5), ("0.25", 6.0),
)
```

Condition keys are formatted as `pattern_voltage`, for example `0.08_5.2`; spontaneous activity is `spont_nan`. Colors and short labels (`spont.`, `s1`–`s3` for sparse, `d1`–`d3` for dense stimulation) are in `burstcorr/style.py`.

| `AnalysisConfig` field | Default | Meaning |
|---|---:|---|
| `n_reference_intervals` | 1 | Number of initial spontaneous intervals whose bursts form the reference order; they must precede the first stimulation and are excluded from all comparisons |
| `metric` | `kendall` | Rank similarity; `kendall` or `spearman` |
| `min_overlap` | 5 | Minimum number of neurons with finite ranks in both compared bursts |
| `burst_detect_bin_s` | 0.01 s | Temporal resolution of the population burst mask |
| `min_quiet_gap_s` | 1.0 s | Burst sections separated by a shorter quiet gap are merged; a gap of exactly this length remains a separator. Must be a multiple of `burst_detect_bin_s` |
| `burst_onset_preroll_s` | 0.005 s | Time included before the detected onset |
| `burst_window_s` | 0.1 s | Fixed window used for latency ranking |
| `threshold_isi_fraction` | 0.25 | Burstlet ISI threshold as a fraction of the unit's mean ISI |
| `max_threshold_s` | 0.1 s | Upper bound of the burstlet ISI threshold |
| `min_spikes_per_burstlet` | 4 | Minimum consecutive spikes in a burstlet |

The main analysis estimates ISI thresholds from the last 160 s of each selected parent interval and detects bursts in the last 160 s. The stimulation-onset analysis estimates thresholds from the first 160 s but searches for the first burst only in the first 1 s. Spontaneous intervals before the first and after the last stimulation are analyzed in full. These slice choices affect which data are analyzed and are scientific parameters.

## Firing-rate overview notebook

`firing_rate_overview.ipynb` writes to `outputs/fig2_fig3/firing_rate_overview/`:

| File | Contents |
|---|---|
| `firing_rate_overview.svg/.png` | Multi-grid figure: space for the experimental design, relative firing-rate heatmap, four burst statistics over 18 h, population rate and rasters around a spontaneous burst and two stimulation onsets |
| `burst_statistics_over_time.svg/.png` | Seven burst statistics per detection interval over recording time |
| `pop_mfr_by_condition.csv` | Mean, SD (ddof = 1), and number of detection intervals of `pop_mfr` per condition |

Burst statistics come from `burstcorr.pipeline.compute_burst_statistics`, which runs only the burst-detection stage of `analyze_recording` and returns a table identical to `result["burst_statistics_table"]`.

- **Relative firing rate.** Each stimulus-table interval is split into five equal sub-windows. A unit's rate in a sub-window is divided by the unit's mean rate over all sub-windows that end at or before the first stimulation onset. Units without baseline spikes are removed automatically; `HEATMAP_EXCLUDE_UNITS` lists units removed by choice (in the example, `Channel_34_5`, 0.005 Hz over 18 h). Rows are shown in a reproducible random order.
- **Population rate.** All spikes are pooled, convolved with a Gaussian kernel (σ = 1 s, sampled every 1 s; `elephant.statistics.instantaneous_rate`), and divided by the number of units. The first and last 10 s are discarded.
- **`pop_mfr`.** Spikes of all units in a detection interval divided by the interval duration and by the number of units.

The example times (`SPONT_EXAMPLE_ONSET_S`, `STIM_EXAMPLES`) select the spontaneous burst and the stimulation presentations shown in rows 2–4 and must be adapted for other recordings.

## Burst-correlation notebook

`burst_correlation_pipeline.ipynb` runs `analyze_recording` once and writes to `outputs/fig2_fig3/burst_correlation/`:

| File | Contents |
|---|---|
| `burst_statistics_over_time.svg/.png` | Seven burst statistics per detection interval over recording time |
| `burst_statistics_by_condition.csv` | Burst statistics pooled per condition |
| `fig3.svg/.pdf/.png` | Figure 3 as one figure. a-f: two example bursts with units ordered by first-spike latency in burst A, their latency ranks against each other with the rank similarity, similarity of every spontaneous burst to the reference over time, similarity per condition (violin), and similarity of the first burst after each stimulation onset (box plot). g, h: clustered within-condition burst-by-burst similarity matrices, framed in the color of the condition |

The example bursts are set by `EXAMPLE_A_START_S`, `EXAMPLE_B_START_S`, and `EXAMPLE_WINDOW_S` (150 ms windows at 626.06 s and 61 884.925 s). Their rank similarity uses the same overlap-aware statistic as the analysis (τ = 0.54, 42 shared units).

The `result` dictionary of `analyze_recording` contains:

| Key | Contents |
|---|---|
| `config` | Exact parameters used for the run |
| `stim_times` | Validated, chronological stimulus table |
| `spontaneous_selection` | Intervals selected for spontaneous analysis |
| `reference_intervals` | Spontaneous interval(s) whose bursts form the reference |
| `burst_statistics_table` | Interval-level burst rates, durations, spike counts, and participation |
| `units` | Stable unit order used by all matrices |
| `burst_table` | One row per main burst, including condition, timing, reference status, active-unit count, and similarity to the reference |
| `latencies` | Unit-by-burst first-spike latency matrix; inactive units are `inf` |
| `ranks` | Unit-by-burst latency-rank matrix; inactive units are `NaN` |
| `reference_ranks` | Consensus ordering from the reference bursts |
| `condition_matrices` | Within-condition all-to-all similarities, overlaps, windows, and cluster order |
| `pairwise_table` | One row per finite upper-triangle burst pair; mirrored duplicates and the diagonal are excluded |
| `first_burst_table` | Earliest detected burst in each stimulation interval and its reference similarity |

Matrix columns align with `burst_table["burst_column"]`; matrix rows align with `result["units"]`.

## Tests

```bash
python -m pytest fig2_fig3_bursts/tests
```

Run from the root of the repository. The tests check the merging rule, the reference selection, rank similarity against SciPy, firing-rate normalization, and, with the NWB file of RecID 873 in `data/`, its interval table and burst statistics (about 30 s). The complete analysis of that recording (several minutes) runs only when `RUN_SLOW_TESTS=1` is set.

## Troubleshooting (Windows)

If the Jupyter kernel dies without a Python error at the first violin plot (exit code `0xC06D007F`), the kernel was started without activating the conda environment and Windows loaded an incompatible linear-algebra (MKL/OpenMP) DLL. Use the `neurodisco-paper` environment from `environment.yml` (`python -m ipykernel install --user --name neurodisco-paper` and select that kernel), or start the editor from a prompt in which the environment is activated (`conda activate neurodisco-paper`, then `code .` or `jupyter lab`).
