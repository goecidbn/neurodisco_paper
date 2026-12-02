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
  the numbers its caption states.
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

Not checked here: the six recordings of the paper as NWB files. Once they
are in `data/`, the notebook has to give the numbers stored in it.
