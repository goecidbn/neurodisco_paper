"""A small recording as NWB file, written with h5py the way MEA X lays it out.

The tests that need no real recording run on it. It has stimulation blocks
of sparse random pictures, a few frames the LED log lost, and units of which
some answer the light of a patch of LEDs.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

FRAME_S = 0.0625
RECID = 9001
NAME = f"2025-11-27T17-19-41_RecID-{RECID}_45350_Typ5-18h_pois008-025_5p2V-6V_DIV28_HS259"

#: (frames, share of lit LEDs, voltage, pattern name in the table of conditions)
BLOCKS = ((1600, 0.08, 5.2, "0"), (1600, 0.25, 6.0, "0"), (1600, 0.08, 6.0, "1"))
#: unit -> centre (row, column) of the patch it answers, or None
FIELDS = {"Channel_12_1": (4, 5), "Channel_13_1": (10, 11), "Channel_22_1": None}
#: frames the LED log lost, counted within their block
LOST = {1: (7, 120), 3: (40,)}
WEIGHTS = np.array([[0.35, 0.6, 0.35], [0.6, 1.0, 0.6], [0.35, 0.6, 0.35]])
PAUSE_S = 20.0
FIRST_BLOCK_S = 100.0


def write_recording(folder: str | Path, seed: int = 0, voltage: bool = True) -> Path:
    """Writes the recording into a folder and returns the path of its NWB file."""
    rng = np.random.default_rng(seed)
    frames, seconds, valid, rows = [], [], [], []
    cursor, first = FIRST_BLOCK_S, 0
    for number, (count, coverage, volts, label) in enumerate(BLOCKS, start=1):
        shown = (rng.random((count, 16, 16)) < coverage).astype(np.uint8)
        logged = np.ones(count, dtype=bool)
        for frame in LOST.get(number, ()):
            shown[frame] = shown[frame - 1]         # a lost frame repeats the one before
            logged[frame] = False
        start = cursor + FRAME_S * np.arange(count)
        frames.append(shown), seconds.append(start), valid.append(logged)
        rows.append({
            "start_time": start[0], "stop_time": start[-1] + FRAME_S, "block": number,
            "first_frame": first, "n_frames": count, "n_filled": int((~logged).sum()),
            "kind": "poisson", "coverage": float(shown.mean()), "coverage_nominal": coverage,
            "frame_ms": 1000 * FRAME_S, "sequence": number,
            "voltage": volts if voltage else np.nan, "pattern_label": label,
        })
        cursor, first = start[-1] + FRAME_S + PAUSE_S, first + count
    frames, seconds, valid = np.concatenate(frames), np.concatenate(seconds), np.concatenate(valid)
    end = cursor + 30.0

    trains = {}
    for unit, centre in FIELDS.items():
        times = [rng.uniform(1.0, end - 1.0, size=int(0.8 * end))]          # 0.8 Hz of background
        if centre is not None:
            row, column = centre
            drive = (frames[:, row - 1:row + 2, column - 1:column + 2] * WEIGHTS).sum(axis=(1, 2))
            answers = rng.random(len(frames)) < np.clip(0.5 * drive, 0.0, 1.0)
            onset = seconds[answers]
            times.append(onset + 0.020 + rng.uniform(0.0, 0.008, size=onset.size))
        trains[unit] = np.sort(np.concatenate(times))

    path = Path(folder) / f"{NAME}.nwb"
    text = h5py.string_dtype()
    with h5py.File(path, "w") as handle:
        handle.create_dataset("general/session_id", data=NAME, dtype=text)
        units = handle.create_group("units")
        spikes = units.create_dataset("spike_times", data=np.concatenate(list(trains.values())))
        spikes.attrs["resolution"] = 1 / 50_000
        units.create_dataset("spike_times_index", data=np.cumsum([len(t) for t in trains.values()]))
        units.create_dataset("unit_name", data=list(trains), dtype=text)
        units.create_dataset("id", data=np.arange(len(trains)))
        units.create_dataset("obs_intervals", data=np.tile([[0.0, end]], (len(trains), 1)))
        units.create_dataset("obs_intervals_index", data=np.arange(1, len(trains) + 1))

        series = handle.create_group("stimulus/presentation/StimulusPatterns")
        series.create_dataset("data", data=frames, compression="gzip")
        series.create_dataset("timestamps", data=seconds)
        handle.create_dataset("stimulus/presentation/StimulusFrameValid/data", data=valid.astype(np.uint8))

        table = handle.create_group("intervals/stimulus_blocks")
        table.create_dataset("id", data=np.arange(len(rows)))
        for column in rows[0]:
            values = [row[column] for row in rows]
            if isinstance(values[0], str):
                table.create_dataset(column, data=values, dtype=text)
            else:
                table.create_dataset(column, data=np.asarray(values))
    return path
