methodspaper/data: includes spike-file as .h5, LED_timestamps as .npz, grouped_handshakes and sync_log as .csv and config.toml, which is needed for UnitProcessor in the plotting codes. Specifics about Recording 875 and 1216 can be found in the title of each file (i.e. HS277 -> Headstage 277)

plots: included example plots for unit 26_2 and other plots shown in Figure 5

sttc_heatmap_panelD.py: replicates Figure 5D (with RecID 1216), i.e. STTC-Heatmap-TrialxTrial-ByPattern_Channel_26_2_dt0p02_1216_MEA45613_192blocks_10to120s.svg in plots
voltage_rasterplot_panelB.py: replicates Figure 5B (with RecID 1216), i.e. Colored_Rasterplot_RecID-1216_MEA45613-192blocks_patternA-Channel_26_2-all-voltages-8per-10to120s.svg in plots

voltage_boxplot_panel5C.py: replicates Figure 5C (with RecID 1216), i.e. 
STTC-Boxplot-PerPattern_A_dt0p02_1216_MEA45613_192blocks_10to120s.svg in plots

rasterplots_firingrate_panel5E.py: replicates Figure 5E (with RecID **875**), i.e. 
Rasterplot_RecID-875_MEA45580-18h_patternA-Channel_37_1_Channel_41_2_Channel_75_1-6V-8per-20to80s.svg in plots
Note that this code is based on first experiments with 4 identical stimulus repetitions instead of 24.

sta_panel5F.py: replicates Figure 5F (with RecID **875**)

nwb_io.py: reads a recording from the NWB file that MEA X exports (`python -m meax.export <store.zarr>` writes `<base>_spikesonly.h5` and `<base>.nwb` with the same units). The panel scripts 5B-5E have two settings at the top, both read `<base>.nwb` from the data folder:

- `spike_format = 'nwb'` (default `'h5'`): the spike times come from the units of the NWB file instead of the spike-file.
- `stimulus_format = 'nwb'` (default `'npz'`): the frame times, the stimulation blocks with their voltage and pattern, and the frames the LED log lost come from the NWB file instead of `LED_timestamps` (.npz), `grouped_handshakes` (.csv) and `sync_log` (.csv). With both set, a script needs the NWB file and config.toml only.

For `stimulus_format = 'nwb'` the NWB file has to hold the stimulus synced by pyrave, which MEA X adds on export, and the voltage of every block. The voltage is not part of the LED log: for a recording that ran at several voltages it is written into the NWB file from a table of conditions, e.g. its grouped_handshakes csv (`python -m meax.export <base>.nwb --conditions <base>_grouped-handshake.csv`). The pattern numbers 0-3 of that table are kept with it.

With the defaults nothing changes. Checked for both recordings on NWB files built from the files in data/ (frames as pyrave writes them, with the frames the LED log lost kept and marked; voltages and pattern numbers from the grouped_handshakes csv):

- The spike times are identical from both spike files.
- Figure 5B, 5C, 5D (RecID 1216) and 5E (RecID 875) select the same blocks and the same time periods from the NWB file, and every spike during a stimulation is shifted by the same amount.
- Figure 5B, 5D and 5E come out identical (the .svg differs in its creation date only). In Figure 5C all STTC values are identical; its dots sit at a random horizontal position that the script does not seed, so two runs never give the same file.
- Spikes between two stimulations can be shifted differently, because the correction log also holds the lines after the light went off. No panel uses them.

Not checked: an NWB file whose stimulus was synced by pyrave from the raw LED log, which is not in this repository.

sta_panel5F.py has the setting `sta_format = 'nwb'` (default `'npz'`): the three maps are then computed with pyrave from `<base>.nwb` instead of being read from the stored `sta_export` npz in data/STA. pyrave has to be installed for it (`pip install -e <pyrave checkout>`); it is imported in one function, `sta_from_nwb`, and nowhere else. The stored maps are those of the first hour of stimulation, from the four blocks with 8 % of the LEDs lit, in bins of 10 ms; the same is computed from the NWB file.

`sta_correction` says how spikes that fell on the same picture are counted:

- `'none'` (default) counts every spike as an observation of its own, as the stored maps did. Checked for RecID 875 on the NWB file built from the files in data/: the same blocks, 1259 / 343 / 1770 spikes for units 37-1 / 41-2 / 75-1 against 1262 / 343 / 1768 in the stored file, the maps correlate with r = 0.99 / 0.98 / 0.98, the strongest LED is the same, and the peak is z = 12.2 / 25.7 / 21.2 against 12.0 / 27.5 / 24.5. The maps are not identical: single LEDs differ by up to 1.6 / 1.9 / 3.4 z. Where that comes from was not pinned down.
- `'fano'` is the default of pyrave. Spikes that fell on the same picture are not independent observations, and these units fire in bursts: 91 % / 25 % / 72 % of their spikes share a picture with another spike. A z map made with the stimulus rotated against the spikes holds no receptive field and has to have a standard deviation of 1. Without correction it has 3.9 / 1.3 / 3.6, so the z values of the stored maps are too large by that factor; with `'fano'` it has 1.02 / 0.99 / 1.00, and the peaks are z = 3.2 / 19.3 / 5.9.
