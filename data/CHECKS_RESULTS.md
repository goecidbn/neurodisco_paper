# Check results: the nine NWB files of the first archived version

The checks of [CHECKS.md](CHECKS.md), run on 2026-12-07 on the nine files as
exported on 2026-12-06, before they were archived. The voltage log of 1019 was
added to its file on 2026-12-07 (see Findings). ✓ passed, ✗ failed
(see Findings), – does not apply. Checked by:

## Once

| | Result |
|---|---|
| 0.1 | MEA X 95b6fde (on the cluster) |
| 0.2 | neurodisco v1.1.0 (f82e410) |
| 0.3 | this repository at 636ff51 with the sync fix 5fa71bc: `python -m pytest` 55 passed, 1 skipped (the full analysis of Fig. 2 and 3); that one with `RUN_SLOW_TESTS=1`: passed |

## Per recording

| | 873 | 1108 | 1112 | 1113 | 1114 | 1033 | 1019 | 1216 | 875 |
|---|---|---|---|---|---|---|---|---|---|
| A1 store named in the manifest | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| A2 LED log named in the manifest | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| A3 voltage from | table | name (5.8 V) | name (5.8 V) | name (5.8 V) | name (5.8 V) | name (6 V) | voltage log | table | table |
| A4 table of the frozen patterns | – | – | – | – | – | – | – | ✓ | ✓ |
| B1 manifest: no step missing | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| B2 frames the LED log lost | 95 of 399,360 | 327 of 1,036,308 | 54 of 1,036,786 | 246 of 1,036,783 | 14 of 1,036,788 | 7 of 20,080 | 280 of 399,360 | 14 of 383,808 | 255 of 399,360 |
| B3 voltage log: channel, lead of the switch (min / median / max) | – | – | – | – | – | – | ✓ channel 2, 95.0 / 96.6 / 97.3 s | – | – |
| B4 every block has a voltage | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| C1 found by its RecID | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| C2 nwbinspector, nothing critical | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| C3 units | 45 | 65 | 49 | 30 | 44 | 84 | 25 | 34 | 39 |
| C3 spikes | 4,016,330 | 2,581,919 | 2,397,721 | 738,540 | 2,636,939 | 1,108,743 | 581,578 | 2,443,295 | 3,170,447 |
| C3 same units and spikes as before | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| C4 blocks | 96 ✓ | 3 | 3 | 3 | 3 | 6 | 96 | 192 ✓ | 96 ✓ |
| C5 voltages balanced | ✓ 16 per voltage and coverage | ✓ one voltage | ✓ one voltage | ✓ one voltage | ✓ one voltage | ✓ one voltage | ✓ 16 per voltage and coverage | ✓ 24 per voltage and pattern | ✓ 16 per voltage and coverage |
| C6 voltage as in the table | ✓ 96 of 96 | – | – | – | – | – | – | ✓ 192 of 192 | ✓ 96 of 96 |
| C7 block start as in the table, largest difference | ✓ 0 ms | – | – | – | – | – | – | ✓ 0 ms | ✓ 12 ms |
| C8 no folder of a computer in the file | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| D1 tests of the recording pass | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| E2 result | passed | passed | passed | passed | passed | passed | passed, see Findings | passed | passed |
| E3 sha256 in recordings.toml | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| E5 named for the archive | open | open | open | open | open | open | open | open | open |

How each was checked:

- **A, B** from the export manifest next to each file (`<recording>_export.json`) and
  from the file. The tables are those in the folder of conditions of the export:
  the interval table of 873 and the grouped handshakes of 875 and 1216. The
  blocks of 1108 to 1114 and 1033 ran at the one voltage their name states; those
  of 1019 come from the voltage log of the power supply.
- **C2** `nwbinspector --config dandi` 0.7.2 (pynwb 4.2.0) on all nine files: no
  critical issue. One best-practice violation in every file: the electrode
  location "cortical cell culture" is no term of the Allen Mouse Brain atlas,
  which does not apply to a culture. Suggestions: no experiment description and
  no keywords in the file; columns that are all NaN (`rrpv`, `waveform_mean`,
  `waveform_sd` in seven files, `z` and `imp` of the electrodes).
  Subject, species and sex are present (sex `U`, unknown).
- **C3** names of the units and spikes per unit, compared with the manifest, with
  the earlier export of the same sorted stores (sync of pyrave 1.0.0) and, for
  873, 875 and 1216, with the NWB files in use until now. All equal. The unit
  counts of 873, 875 and 1216 are those CHECKS.md expects.
- **C4** 1108 to 1114: two blocks of Poisson noise and one of correlated noise in
  18 hours; 1033: five half-field blocks and one of Poisson noise. CHECKS.md
  states no number for these; the export manifest gives the same.
- **C7** the 12 ms of 875 is the same in every block, less than a frame (62.5 ms).
- **C8** every text and attribute of the file searched for folder names, and the
  bytes of the file for `/user/`, `/Users/` and `dir.project`: none. The notes
  name the recording and its sorted store; the comment of `StimulusPatterns` is
  "Synced stimulus read from RecID-<n>.npz".
- **D1** `python -m pytest` with the nine files in `NEURODISCO_DATA`; no test skipped
  for lack of a file. The tests of Fig. 5 match `reference/fig5/numbers.npz`, so
  the reference numbers stay as they are.
- **D2** `python make_figures.py` ran all steps (fig2_fig3, fig4, fig5) on these
  files on 2026-12-07. The panels of Fig. 5 look like those in `reference/fig5`;
  only the axes name the light power in µW where the reference has the voltage
  (changed on purpose, a4cbd91). `reference/` holds no panels of Fig. 2 to 4.
- **D3** the numbers the notebook of Fig. 4 and S8 prints are those stored in
  `fig4_receptive_fields/Methods_Paper.ipynb`: every cell gives the same output,
  except the last, which lists the output folder.
- **E5** waits until the archive is chosen.

## Findings

**1019: the voltage log was added after the export.** The name states three
voltages (5.2, 5.5 and 6 V), so the voltage of each block has to come from the
voltage log of the power supply. The log
(`Rec-ID1016-1019_..._voltage_log_20250807_091452.csv`, from `voltage_logs/FrozenNoise`
of the project folder) had not been given to the export, whose folder of
conditions held only the tables of 873, 875 and 1216, so the file left the
export without a voltage for any block. On 2026-12-07 the log was added to the
file with MEA X 95b6fde, the version of the export:
`python -m meax.export <file>.nwb --conditions <voltage log>`. Only the column
`voltage` and the description of the blocks changed; every other dataset of the
file is the same. MEA X took channel 2, which names RecID 1018 and 1019 and
headstage 259 of this recording, and found one switch in the dark pause before
each of the 96 blocks. The voltages in the file are those of channel 2, in the
order of the blocks: 32 blocks per voltage, 16 per voltage and coverage, as in
873 and 875, which ran the same protocol.

The switch comes 95.0 to 97.3 s before the light, not about 80 s as in 875
(80.4 to 81.5 s, from its voltage log). The difference is the same for every
block, so most likely the clocks of the computer of the power supply and of
the recorder differed by about 16 s that day; the offset was not fitted. It
does not change which block a voltage belongs to: every switch lies at least
95 s before its block and 183 s after the end of the block before. Fig. S8B
does not use the voltage, and its numbers did not change.
