# What changed against version 2 of the preprint

The figures are now made from the NWB files on DANDI (`data/README.md`). They
hold the same spike trains and the same starts of the stimulation blocks as
the files version 2 of the preprint was made from. Only the end of a block
differs:

- **Now (neurodisco 1.1.0):** a block ends with its last picture. The dark
  frames the LED panel shows after it, until the stop handshake, are not
  stimulation and are left out.
- **Fig. 4 and S8 of version 2** were made with the sync of pyrave 1.0.0,
  which counted those dark frames into the block: 10 to 10.5 s in RecID 1108
  and 1019, 0.1 to 0.8 s in RecID 1112 to 1114, up to 20 s in RecID 1033.
- **Fig. 2 and 3 of version 2** were made from an earlier export of RecID 873
  whose blocks ended one frame (62.5 ms) before their last picture ended.
- **Fig. 5** is the same: its panels give the stored numbers exactly.

No statement changes direction or crosses a threshold. Every count of fields,
the stability of the fields, the reference bursts of Fig. 3 and the order of
the conditions in Fig. 2 stay as they were. Two numbers now agree better with
the paper itself: the full block of Fig. S8A is the 880 s its caption names,
and the measured coverage of Fig. S8B is the 8 % and 25 % of the protocol.

Values are rounded as the notebooks print them; rows equal after rounding are
left out.

| Number | Preprint v2 | Now | Where it is used |
|---|---|---|---|
| Main bursts of RecID 873 | 3,334 | 3,326 | Fig. 3 |
| Burst pairs, all to all (min_overlap = 5) | 1,971,007 | 1,969,730 | legend of Fig. 3h |
| Population rate, spontaneous (Hz, mean and SD over its intervals) | 1.3231 ± 0.2680 | 1.3231 ± 0.2681 | Fig. 2 |
| Population rate, 8 %, 5.5 V (Hz, mean and SD over its intervals) | 1.3640 ± 0.1443 | 1.3646 ± 0.1476 | Fig. 2 |
| Population rate, 8 %, 6.0 V (Hz, mean and SD over its intervals) | 1.5765 ± 0.0604 | 1.5755 ± 0.0583 | Fig. 2 |
| Population rate, 25 %, 5.2 V (Hz, mean and SD over its intervals) | 1.1849 ± 0.0860 | 1.1849 ± 0.0859 | Fig. 2 |
| Population rate, 25 %, 5.5 V (Hz, mean and SD over its intervals) | 1.1333 ± 0.0515 | 1.1333 ± 0.0514 | Fig. 2 |
| Population rate, 25 %, 6.0 V (Hz, mean and SD over its intervals) | 1.2528 ± 0.0468 | 1.2527 ± 0.0469 | Fig. 2 |
| Bins per frame | 6.0001736 | 6.0001741 | methods |
| SD of the null maps, 1108 | 1.005 | 0.987 | methods (calibration) |
| SD of the null maps, 1112 | 1.004 | 0.988 | methods (calibration) |
| SD of the null maps, 1113 | 0.987 | 0.988 | methods (calibration) |
| SD of the null maps, 1114 | 0.996 | 1.005 | methods (calibration) |
| SD of the null maps, mean of the four | 0.998 | 0.992 | methods (calibration) |
| Peak z, Channel_74_1 | 65.99 | 65.84 | caption of Fig. 4A |
| z of the shadow at -100 ms, Channel_74_1 | -11.25 | -11.32 | caption of Fig. 4A |
| Peak z, Channel_34_1 | 33.38 | 33.28 | caption of Fig. 4A |
| z of the shadow at -100 ms, Channel_34_1 | -1.99 | -2.05 | caption of Fig. 4A |
| Peak z, first hour, Channel_34_1 | 33.36 | 33.26 | caption of Fig. 4E |
| Peak z, last hour, Channel_34_1 | 36.88 | 36.78 | caption of Fig. 4E |
| Peak z, first hour, Channel_12_1 | 39.45 | 39.37 | caption of Fig. 4E |
| Peak z, last hour, Channel_12_1 | 10.74 | 10.71 | caption of Fig. 4E |
| Effect size, Channel_56_1, 1 % of the spikes | 1.017 | 0.997 | caption of Fig. S8A |
| Peak z, Channel_56_1, 1 % of the spikes | 4.069 | 3.987 | caption of Fig. S8A |
| Effect size, Channel_56_1, 10 % of the spikes | 0.964 | 0.944 | caption of Fig. S8A |
| Peak z, Channel_56_1, 10 % of the spikes | 12.361 | 12.103 | caption of Fig. S8A |
| Effect size, Channel_56_1, 100 % of the spikes | 0.949 | 0.929 | caption of Fig. S8A |
| Peak z, Channel_56_1, 100 % of the spikes | 33.652 | 32.947 | caption of Fig. S8A |
| Effect size, Channel_65_1, 1 % of the spikes | 1.479 | 1.455 | caption of Fig. S8A |
| Peak z, Channel_65_1, 1 % of the spikes | 5.916 | 5.820 | caption of Fig. S8A |
| Effect size, Channel_65_1, 10 % of the spikes | 1.398 | 1.375 | caption of Fig. S8A |
| Peak z, Channel_65_1, 10 % of the spikes | 17.868 | 17.570 | caption of Fig. S8A |
| Effect size, Channel_65_1, 100 % of the spikes | 1.344 | 1.321 | caption of Fig. S8A |
| Peak z, Channel_65_1, 100 % of the spikes | 53.735 | 52.830 | caption of Fig. S8A |
| Length of the full block (min) | 15.000 | 14.666 | caption of Fig. S8A (880 s) |
| Measured coverage, 8 % blocks | 0.0769 | 0.0798 | caption of Fig. S8B |
| Measured coverage, 25 % blocks | 0.2407 | 0.2500 | caption of Fig. S8B ("24 %" becomes 25 %) |
| Smallest peak z of a segment, 8 % | 8.232 | 7.983 | caption of Fig. S8B |
| Smallest peak z of a segment, 25 % | 17.973 | 17.364 | caption of Fig. S8B |
| Peak effect size, 8 % (mean of the segments) | 1.66 | 1.63 | caption of Fig. S8B |
| Peak effect size, 25 % (mean of the segments) | 1.07 | 1.04 | caption of Fig. S8B |
| Spikes per segment, 25 % (mean) | 720 | 719 | caption of Fig. S8B |
| Biphasic fields (of 100 units with a field) | 32 | 33 | results: receptive fields |
| Biphasic fields, either sign (of 100) | 56 | 57 | results: receptive fields |
| Spikes to localise a field, median | 32.5 | 33.5 | results, paragraph 3 |
| Time to localise a field, median (s) | 34.2 | 37.9 | results, paragraph 3 |
| Time to localise a field, upper quartile (s) | 162.5 | 107.1 | results, paragraph 3 (2.7 min becomes 1.8 min) |
