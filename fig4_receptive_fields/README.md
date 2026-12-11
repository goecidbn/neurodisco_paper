# Fig. 4 and S8: receptive fields

`Methods_Paper.ipynb` makes the four panels that come from these recordings
and measures every number the results section and the captions quote on
them. It contains nothing else.

| Panel | What it shows | Recording |
|---|---|---|
| Fig. 4A | two spatiotemporal receptive fields across five lags | RecID 1108 |
| Fig. 4E | two cells before and after 16 h of correlated stimulation | RecID 1108 |
| Fig. S8A | how a map fills in as spikes accumulate | RecID 1033 |
| Fig. S8B | whether a field stays over fourteen hours | RecID 1019 |
| numbers in the text | fields per recording, their extent, stability | RecID 1108, 1112, 1113, 1114 |

Panels B, C, D, F and G of Fig. 4 are not from this data and are not here.

- `paper_numbers.py`: one function per claim in the text, named after the
  claim, and the setting the paper ran on (`SETTING`).
- `paper_figures.py`: one function per panel. Each returns the figure and
  the numbers its caption states. The z maps of 4A and 4E are linear and
  white at 0, with one colour bar per panel: 4A from -15 to 67, each sign
  with its own slope, 4E from -40 to 40 (`SCALE_4A`, `SCALE_4E` and their
  ticks). S8A and S8B share one colour scale
  (`share_scale`), and the colour bar next to S8B serves both. Each tile
  of S8B names its hour, counted from the first block, and the voltage of
  the LED driver in its block, which the NWB file of RecID 1019 holds
  since its voltage log was added (`data/CHECKS_RESULTS.md`).
- `Methods_Paper.ipynb`: calls both, explains what every map is, and writes
  the panels and the numbers to `outputs/fig4/`. The results stored in the
  notebook are those of the recordings of the paper.

The recordings are read from their NWB files in `data/` at the root of the
repository (see `data/README.md`). Run the notebook with `jupyter lab`, or
with `python make_figures.py fig4` at the root.

The analysis itself is not in this folder: the spike triggered average, its
z values (with the correction for spikes that fell on the same picture), the
clusters and the classification of the stimulation blocks are the package
pyrave. The part of it used here is in `pyrave/` at the root of this
repository, copied from pyrave 1.0.0 (`pyrave/README.md`).

## Checked

On a synthetic recording that went through the whole chain (export of the
units, syncing of the LED log, NWB file with stimulus and blocks), numbers
and all four panels come out the same from the NWB file as from the export
pyrave syncs to, and the same here as from the code in the pyrave repository
this folder came from. `tests/test_fig4.py` runs the code on a small
recording with two planted fields.

The six recordings of the paper, as the NWB files on DANDI
(`data/README.md`), give the numbers stored in the notebook. Those files are
synced with neurodisco 1.1.0: a stimulation block ends with its last picture.
The numbers of version 2 of the preprint were made with the sync of pyrave
1.0.0, which also counted the dark frames the LED panel shows after the last
picture, until the stop handshake, as part of the block. What that changed is
listed in `reference/CHANGES_vs_preprint_v2.md`.
