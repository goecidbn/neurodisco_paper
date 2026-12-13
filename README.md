# NeuroDisco: code of the figures

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25140158.svg)](https://doi.org/10.5281/zenodo.25140158)

The code that makes the data figures of

> Adler CS, Schwarz F, Kerger HZ, et al. *NeuroDisco: Interfacing neuronal
> populations - cell by cell, millisecond by millisecond, day by day.*
> bioRxiv 2026. <https://doi.org/10.64898/2026.11.08.764989>

It starts from one NWB file per recording, with the sorted spikes and the
synced light stimulus in it, and ends at the panels. Spike sorting and the
syncing of the stimulus are done by other tools before and are not part of
this repository ([what is not here](#what-is-not-here)).

## Which figure is made where

| Figure | Recording | Code |
|---|---|---|
| Fig. 2: firing rates and bursts over 18 h | RecID 873 | [fig2_fig3_bursts/firing_rate_overview.ipynb](fig2_fig3_bursts/firing_rate_overview.ipynb) |
| Fig. 3: order of the units in a burst | RecID 873 | [fig2_fig3_bursts/burst_correlation_pipeline.ipynb](fig2_fig3_bursts/burst_correlation_pipeline.ipynb) |
| Fig. 4A, 4E, S8A, S8B: receptive fields, and the numbers on them in the text | RecID 1108, 1112, 1113, 1114, 1033, 1019 | [fig4_receptive_fields/Methods_Paper.ipynb](fig4_receptive_fields/Methods_Paper.ipynb) |
| Fig. 5B: responses to a frozen pattern at four light powers | RecID 1216 | [fig5_frozen_noise/voltage_rasterplot_panel5B.py](fig5_frozen_noise/voltage_rasterplot_panel5B.py) |
| Fig. 5C: similarity of the responses against light power | RecID 1216 | [fig5_frozen_noise/voltage_boxplot_panel5C.py](fig5_frozen_noise/voltage_boxplot_panel5C.py) |
| Fig. 5D: similarity of all 192 responses of one unit | RecID 1216 | [fig5_frozen_noise/sttc_heatmap_panel5D.py](fig5_frozen_noise/sttc_heatmap_panel5D.py) |
| Fig. 5E: responses of three units and the population rate | RecID 875 | [fig5_frozen_noise/rasterplots_firingrate_panel5E.py](fig5_frozen_noise/rasterplots_firingrate_panel5E.py) |
| Fig. 5F: receptive fields of these three units | RecID 875 | [fig5_frozen_noise/sta_panel5F.py](fig5_frozen_noise/sta_panel5F.py) |

Panels that are not listed are schemes and photographs, or come from other
measurements (patch clamp, HD-MEA, optical characterisation); their code is
not here. Every folder has a README with the details of its figures.

## Install

With conda (Linux, macOS, Windows):

```bash
conda env create --file environment.yml
```

```bash
conda activate neurodisco-paper
```

or with pip in a virtual environment of Python 3.12:

```bash
python -m pip install -r requirements.txt
```

```bash
python -m pip install -e .
```

Both install the pinned versions of the packages the figures use and this
repository itself: the package `ndpaper`, which finds and reads the NWB
files, `burstcorr`, the burst analysis of Fig. 2 and 3, and `pyrave`, the
part of the receptive field analysis that Fig. 4, S8 and 5F use
([pyrave/README.md](pyrave/README.md)).

## Data

The figures read nine recordings, one NWB file each. They are not part of
the repository but on DANDI, Dandiset
[002174](https://dandiarchive.org/dandiset/002174/draft) (a draft for now);
[data/README.md](data/README.md) says how to download them,
what such a file holds and how the code finds it. Put the files into `data/`
(or point `NEURODISCO_DATA` at their folder) and check with

```bash
python -m ndpaper.data
```

## Make the figures

```bash
python make_figures.py
```

runs every script and notebook whose recordings are there and writes the
panels to `outputs/<figure>/`. One figure only: `python make_figures.py fig5`
(`fig2_fig3`, `fig4`, `fig5`). The scripts and notebooks can also be run one
by one; a notebook is opened with `jupyter lab`.

The figures as in the paper: Fig. 2 and 3 come out of their notebooks as one
figure each; the panels of Fig. 4, 5 and S8 are put together with their
drawings at the end (`python -m ndpaper.compose`), in `outputs/figures/`. The
drawings, schemes and the HD-ND panels of Fig. 4, are images in
[figure_assets/](figure_assets/README.md). PDF and PNG of the composed figures
need cairosvg and the cairo library (macOS: `brew install cairo`); without it
they are written as SVG.

Fig. 5 takes about half a minute, Fig. 2 and 3 about three minutes.

## Tests

```bash
python -m pytest
```

The tests of the reader, of the receptive field code (Fig. 4) and of the
burst package run on small synthetic data. With the NWB files in `data/`,
they also run the code of Fig. 2, 3 and 5 on the recordings and hold the
numbers behind the panels against the stored ones in `reference/`; without
the files these tests are skipped. `RUN_SLOW_TESTS=1` adds the complete burst
analysis (several minutes).

`reference/` also holds the panels as they were drawn for the paper, to hold
a new figure against by eye. They are not compared by the tests: a font or a
version of Matplotlib changes a file without changing the figure.

## Layout

    ndpaper/                 shared: finding the NWB file of a recording, reading it,
                             composing the figures
    figure_assets/           the drawings of the figures (schemes, HD-ND panels)
    fig2_fig3_bursts/        Fig. 2 and 3: package burstcorr, two notebooks, its tests
    fig4_receptive_fields/   Fig. 4 and S8: numbers, panels, one notebook
    fig5_frozen_noise/       Fig. 5B to 5F: one script per panel
    pyrave/                  the part of pyrave 1.0.0 that Fig. 4, S8 and 5F use
    data/                    the NWB files go here; recordings.toml lists them
    reference/               panels and numbers to compare with
    tests/                   tests of ndpaper and of Fig. 4 and 5
    make_figures.py          runs everything
    environment.yml, requirements.txt, pyproject.toml

The three figure folders were written in three repositories and were
brought here with their history (`git log -- fig5_frozen_noise`):
`burst_corr_method_paper` (C. S. Adler), the folder `paper/` of `pyrave`
(L. A. Bode) and `methodspaper-hzk` (H. Z. Kerger).

## What is not here

- **MEA X**, the spike sorting pipeline. It writes the NWB file of a
  recording.
- **Syncing of the light stimulus** with the recording, done by neurodisco
  (by pyrave before December 2026). Its result is in the NWB file.
- **The rest of pyrave.** Of the receptive field analysis only the part that
  Fig. 4, S8 and 5F call is here, copied from pyrave 1.0.0
  ([pyrave/README.md](pyrave/README.md)).
- **The recordings.** They are on DANDI ([Data](#data)).

## License and citation

The code is under the GNU Affero General Public License, version 3 or later
([LICENSE](LICENSE)). To cite it, cite the paper; [CITATION.cff](CITATION.cff)
has the entry. The code itself is archived on Zenodo, with the DOI
[10.5281/zenodo.25140158](https://doi.org/10.5281/zenodo.25140158) for all
versions; it leads to the newest.
