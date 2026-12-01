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

nwb_io.py: reads the spike times from the NWB file that MEA X exports next to the spike-file (`python -m meax.export <store.zarr>` writes `<base>_spikesonly.h5` and `<base>.nwb` with the same units). The panel scripts 5B-5E read the .h5 by default; set `spike_format = 'nwb'` at the top of a script to read `<base>.nwb` from the data folder instead. The LED timestamps and the correction/handshake .csv files are read as before. Checked for both recordings: the spike times are identical from both files, and Figure 5B comes out byte-identical.
