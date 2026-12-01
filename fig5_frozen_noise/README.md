# Fig. 5: frozen noise at several light powers

One script per panel. Each reads the NWB file of its recording from `data/`
at the root of the repository (see `data/README.md`) and writes its panel to
`outputs/fig5/`. Run one with `python <script>`, or all with
`python make_figures.py fig5` at the root.

| Panel | Script | Recording | Panel as drawn for the paper, in `reference/fig5/` |
|---|---|---|---|
| 5B | `voltage_rasterplot_panel5B.py` | RecID 1216 | `Colored_Rasterplot_RecID-1216_MEA45613-192blocks_patternA-Channel_26_2-all-voltages-8per-10to120s.svg` |
| 5C | `voltage_boxplot_panel5C.py` | RecID 1216 | `STTC-Boxplot-PerPattern_A_dt0p02_1216_MEA45613_192blocks_10to120s.svg` |
| 5D | `sttc_heatmap_panel5D.py` | RecID 1216 | `STTC-Heatmap-TrialxTrial-ByPattern_Channel_26_2_dt0p02_1216_MEA45613_192blocks_10to120s.svg` |
| 5E | `rasterplots_firingrate_panel5E.py` | RecID 875 | `Rasterplot_RecID-875_MEA45580-18h_patternA-Channel_37_1_Channel_41_2_Channel_75_1-6V-8per-20to80s.svg` |
| 5F | `sta_panel5F.py` | RecID 875 | `STA-875_Channel_37_1-Channel_41_2-Channel_75_1_fano.svg` |

Specifics of a recording are in its name (e.g. `HS277`: headstage 277).
Panel 5E is from the first experiments, with 4 identical repetitions of a
stimulus instead of 24.

Further files:

- `config.toml`: settings of `UnitProcessor` in the panel scripts.
- `nwb_io.py`: gives the panel scripts their recording in the shapes they
  were written for. The scripts were made for the files of the tools before
  MEA X and pyrave (a spike file, the frames of the LED log, the grouped
  handshakes and the sync log); the NWB file holds all of it, and `nwb_io.py`
  returns it in those shapes, so the code after loading stayed as it was. The
  file itself is read by `ndpaper.nwb`.

## What the scripts need from the NWB file

The units, the synced stimulus with the frames the LED log lost marked, and
the stimulation blocks with their voltage and pattern. The voltage is not
part of the LED log: for these recordings it was written into the NWB file
from the table of conditions of the recording (its grouped handshakes), with
the pattern numbers 0 to 3 of that table.

## Checked

When the scripts were moved from the earlier files to the NWB file, both were
held against each other for both recordings, on NWB files built from those
earlier files (frames as pyrave writes them, with the frames the LED log
lost kept and marked; voltages and pattern numbers from the grouped
handshakes):

- The spike times are identical.
- 5B, 5C, 5D and 5E select the same blocks and the same time periods, and
  every spike during a stimulation is shifted by the same amount.
- 5B, 5D and 5E come out identical (the svg differs in its creation date
  only). In 5C all STTC values are identical; its dots sit at a random
  horizontal position, which has a fixed seed now.
- Spikes between two stimulations can be shifted differently, because the
  sync log also held the lines after the light went off. No panel uses them.

Not checked: an NWB file whose stimulus was synced by pyrave from the raw
LED log.

`tests/test_fig5.py` runs every script on its recording and holds the
numbers behind its panel against `reference/fig5/numbers.npz`.

## Panel 5F

`sta_panel5F.py` draws three z maps of the spike triggered average: first
hour of stimulation, the four blocks with 8 % of the LEDs lit, bins of 10 ms,
lag -1. The maps are computed with pyrave in one function, `sta_from_nwb`;
nothing else of this folder uses pyrave. Its settings:

- `sta_correction` says how spikes that fell on the same picture are counted.
  `'fano'` (default): several spikes on one picture are one look at that
  picture, not several. `'none'`: every spike is an observation of its own,
  as in the panel drawn first (`reference/fig5/STA-875_..._uncorrected.svg`).
- `z_limit` sets the ends of the colour scale: 20, where the maps without
  correction were shown up to 40.

Why the correction: these units fire in bursts, and 91 % / 25 % / 72 % of the
spikes of units 37-1 / 41-2 / 75-1 share a picture with another spike. A z
map made with the stimulus rotated against the spikes holds no receptive
field, so its values have to have a standard deviation of 1. Without
correction it is 3.9 / 1.3 / 3.6, so those z values are too large by that
factor; with `'fano'` it is 1.02 / 0.99 / 1.00. The corrected z is the same
number as the correlation between the spike count per picture and the LED,
times the square root of the number of pictures. Counting several spikes on
one frame as one event is what Okatan (2023, Signal, Image and Video
Processing 17:3759, doi:10.1007/s11760-023-02603-1) does for the significance
of spike triggered averages; rotating the spike train against the stimulus is
the test of Schwartz et al. (2006, Journal of Vision 6:484).

What it changes in the panel: the strongest LED of every unit stays the same,
since a whole map is scaled by one factor. The peaks go from z = 12.0 / 27.5 /
24.5 to 3.2 / 19.3 / 5.9. For unit 37-1 that leaves one LED above 3 and none
above 4; among 256 LEDs a peak of 3.2 turns up by chance in about one map of
three, so this map alone does not show a receptive field.

The maps of all 39 units (lags -5 to 0, with the number of spikes and of
effective observations of every unit) are stored in
`reference/fig5/sta_recid_875_dt0.01s_first60mins_fano.npz`; a test holds the
maps computed from the NWB file against them. Against the maps the first panel
was drawn from, pyrave with `'none'` selects the same blocks and
finds 1259 / 343 / 1770 spikes against 1262 / 343 / 1768; the maps correlate
with r = 0.99 / 0.98 / 0.98, single LEDs differ by up to 1.6 / 1.9 / 3.4 z,
and where that comes from was not pinned down.
