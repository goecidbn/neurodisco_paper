# pyrave: the part the figures use

The receptive field analysis of Fig. 4, S8 and 5F is done with pyrave. This
folder holds the part of pyrave that these figures call, copied from version
1.0.0 (tag `v1.0.0`, commit `1b5ae3a`), so that this repository runs on its
own.

**What is here.** 14 modules and `utils/__init__.py`, unchanged byte for
byte:

| Package | Modules | What the figures use it for |
|---|---|---|
| `rfanalysis` | `binning`, `sta`, `clusters`, `inference`, `plots` | spike triggered average, z maps, clusters |
| `stim` | `blocks`, `panel`, `phases`, `selection` | which blocks showed which stimulus |
| `syncing` | `export`, `nwb`, `spikes`, `led_log` | reading the NWB file of a recording |
| `utils` | `filename_parsing` | RecID and settings from a file name |

Changed are only the four `__init__.py`: they import just the modules above,
and `pyrave/__init__.py` states the version instead of looking it up.

**What is not here.** The sync of the LED log with the recording (the NWB
files of the figures are synced already), and the analyses of pyrave the
figures do not use: linear-nonlinear model, rates, sensitivity, luminance,
the result folders, the stimulus viewer and statistics, the scripts and the
tests of pyrave.

**It stays here.** This folder is all the figures need of pyrave, so pyrave does
not have to be installed. If it is installed all the same, check that the
figures take this copy: `python -c "import pyrave; print(pyrave.__file__)"`.

The license is the one of this repository and of pyrave, the GNU Affero
General Public License, version 3 or later.
