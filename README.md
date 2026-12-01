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
