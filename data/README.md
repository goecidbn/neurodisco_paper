# The recordings

The figures read one NWB file per recording. The files are not part of the
repository: put them into this folder, or point `NEURODISCO_DATA` at the
folder that holds them. [recordings.toml](recordings.toml) lists the nine
recordings and what each is used for;

```bash
python -m ndpaper.data
```

says which of them are found.

**Where the files come from.** The nine NWB files are in Dandiset
[002174](https://dandiarchive.org/dandiset/002174/draft) on DANDI. It is
still a draft, without a DOI: once it is published, this section names the
DOI of its version. `recordings.toml` holds the checksum of every file, and
the files on DANDI have the same. To put them into this folder (with
`pip install dandi`):

```bash
dandi download https://dandiarchive.org/dandiset/002174/draft
```

## How a file is found

By the number of its recording. Every file is named after its recording,
e.g.

    2025-06-30T16-24-58_RecID-875_45580_Typ4-18h-1N-14p4I-2N_pois008-025_5p2V-5p5V-6V_DIV25_2.nwb

and `ndpaper.data.nwb_of(875)` returns the one `.nwb` file in this folder or
a folder in it whose name holds `RecID-875`. Nothing else of the name has to
match. A download from DANDI can therefore stay as it is, with a folder per
culture and a longer name for every file:

    sub-<culture>/sub-<culture>_ses-2025-06-30T16-24-58-RecID-875-45580-....nwb

## What a file holds

An NWB file is an HDF5 file with a fixed layout. The figure code reads these
parts of it (with h5py, in [ndpaper/nwb.py](../ndpaper/nwb.py)); all times
are seconds from the start of the recording, on one clock.

| Path in the file | What it is |
|---|---|
| `general/session_id` | name of the recording |
| `units/spike_times`, `units/spike_times_index` | spike times of all sorted units in one array, and where the train of each unit ends |
| `units/unit_name` | name of each unit, `Channel_<electrode>_<cluster>` |
| `units/obs_intervals` | start and end of the recording |
| `stimulus/presentation/StimulusPatterns/data` | every frame the LED panel showed: (frames, 16, 16), 1 for a lit LED |
| `stimulus/presentation/StimulusPatterns/timestamps` | start of every frame |
| `stimulus/presentation/StimulusFrameValid/data` | 0 for a frame the LED log lost. The recorder saw the frame, so it keeps its place and repeats the picture before it |
| `intervals/stimulus_blocks` | one row per stimulation block, see below |

Columns of `intervals/stimulus_blocks`:

| Column | What it is |
|---|---|
| `start_time`, `stop_time` | the block in seconds |
| `block` | number of the block, from 1 |
| `first_frame`, `n_frames` | its frames in `StimulusPatterns` |
| `sequence` | blocks that showed the same frames share a number |
| `voltage` | voltage of the LED driver during the block, which sets the light power |
| `coverage`, `coverage_nominal` | share of lit LEDs, as measured and as stated in the name of the recording (0.08, 0.25) |
| `kind` | what the block showed, e.g. `poisson` |
| `pattern_label` | name of the frozen pattern in the table of conditions of the recording |

## How a file is made

Not with this repository. It holds the code of the figures only; the two
tools before it are separate:

1. **MEA X** sorts the spikes of a recording and exports the units as NWB
   file.
2. **neurodisco** (pyrave before December 2026) aligns the log of the LED
   panel with the recording. MEA X writes the synced stimulus and its blocks
   into the NWB file.

The voltage of the LED driver is not part of the LED log. For a recording
that ran at several voltages it comes from the voltage log of the power
supply and is written into the NWB file on export.

Before a file is archived it goes through the checks of
[CHECKS.md](CHECKS.md).
