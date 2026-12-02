# Check protocol: the NWB file of a recording

Every NWB file of the paper goes through these checks before it is archived
and its checksum is entered in [recordings.toml](recordings.toml). One copy
of the table at the end per recording. A check that fails is written down
with what was seen; nothing is adjusted to make it pass.

## Once, before the first recording

| | Check | Result |
|---|---|---|
| 0.1 | MEA X with the export of the stimulation blocks and the voltage log is installed. Commit: | |
| 0.2 | pyrave 1.0.0 is installed for the export: MEA X runs its sync, which later versions of pyrave no longer hold. The figures use the copy in this repository. Version: | |
| 0.3 | This repository is installed and `python -m pytest` passes (tests that need recordings are skipped). Commit: | |

## Per recording

**A. What goes in**

| | Check | Result |
|---|---|---|
| A1 | Sorted store of the recording (`<recording>.zarr`), with the sorting the figures of the paper were made from | |
| A2 | LED log of the recording (`.txt`, `RecID-<n>` in its name) and its digital events | |
| A3 | Voltage: the recording name states one voltage, or the voltage log of the power supply is at hand (`..._voltage_log_<date>.csv`) | |

**B. Export** (MEA X; its `Export.md` has the details)

```bash
python -m meax.export <recording>.zarr --out <exports> --led-dir <LED logs> \
    --pyrave-repo <pyrave> --pyrave-python <python of pyrave> \
    --conditions-dir <voltage logs>
```

| | Check | Result |
|---|---|---|
| B1 | The export ends without error; the manifest (`<recording>_export.json`) lists no missing step | |
| B2 | pyrave synced the stimulus: every handshake found. Frames the LED log lost: | |
| B3 | Voltage log (if used): the channel chosen is the one of this RecID; one switch in the dark pause before every block. Lead of the switch before the light (min / median / max, expected about 80 s): | |
| B4 | No warning about blocks without voltage or about several voltages | |

**C. The file**

| | Check | Result |
|---|---|---|
| C1 | `python -m ndpaper.data` finds the file by its RecID | |
| C2 | `nwbinspector <file>.nwb` reports nothing critical (`pip install nwbinspector`) | |
| C3 | Units: same names and same number of spikes per unit as in the spike file the figures were made from (873: 45 units, 875: 39, 1216: 34). Units: | |
| C4 | Stimulation blocks: number as in the protocol (873, 875: 96; 1216: 192). Blocks: | |
| C5 | Every block has a voltage, and the voltages are balanced over the conditions (873, 875: 16 blocks per voltage and coverage; 1216: 24 per voltage and pattern) | |
| C6 | Voltage of every block equal to the table used so far (grouped handshakes, interval table), where there is one | |
| C7 | Start of every block within one frame (62.5 ms) of the table used so far | |

**D. The figures** (this repository, with the file in `data/`)

| | Check | Result |
|---|---|---|
| D1 | `python -m pytest`: no test of this recording is skipped, all pass. A test of Fig. 5 that fails by a few spikes per trial is a finding, not an error of the file: write down the numbers | |
| D2 | `python make_figures.py <figure>` runs; the panels in `outputs/` look like those in `reference/` | |
| D3 | Fig. 4 and S8 only: the notebook gives the numbers stored in it | |

**E. Result**

| | | |
|---|---|---|
| E1 | Recording (RecID, name) | |
| E2 | Passed / failed, with the findings | |
| E3 | sha256 of the file (`python -c "from ndpaper.data import *; print(sha256_of(nwb_of(<RecID>)))"`), entered in `recordings.toml` | |
| E4 | Checked by, date | |

## What a finding means

The NWB files in use until now for RecID 873, 875 and 1216 were built from
the files of the earlier tools. A file from the full chain can differ from
them in small ways: frame times from another sync, a spike at the edge of a
trial. Then the reference numbers of Fig. 5 (`reference/fig5/numbers.npz`)
are written anew from the archived files, and the commit says what changed
and by how much. A difference in the units (C3), in the number of blocks
(C4) or in a voltage (C6) is not such a case: it has to be explained before
the file is archived.
