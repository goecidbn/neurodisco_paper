"""Reading a recording from the NWB file of MEA X, in the shape of an export.

MEA X writes the sorted units of a recording as NWB file and, once pyrave has
synced the recording, the stimulus into the same file (python -m meax.export).
That file then holds what an analysis reads from an export: the frames on the
MCS clock, the patterns, which frames the LED log lost, the blocks and the
spikes. read_nwb_export hands it over in the shape of an export, so that
everything that takes one runs on the NWB file as well:

    from pyrave.syncing import read_export

    export = read_export("2025-11-27T17-19-41_RecID-1114_..._HS259.nwb")
    export["time_mcs"][:]                # the same arrays as from the zarr
    export.attrs["units"]

Where the arrays come from:

    time_mcs        stimulus/presentation/StimulusPatterns/timestamps, in
                    seconds there, turned back into whole microseconds
    patterns        stimulus/presentation/StimulusPatterns/data, (F, 16, 16)
                    there, packed back into the 32 bytes of a frame
    valid           stimulus/presentation/StimulusFrameValid/data
    blocks, block, block_end_us
                    intervals/stimulus_blocks: first_frame, n_frames, stop_time
    spike_times, spike_offsets
                    units, read the way the sync reads them (load_spikes), so
                    the units stand in the same order

What the file does not hold is the record of the sync itself: the arduino
clock, the anomalies, the drift. Asking for one of those says so. The file is
read with h5py alone and is never written to.
"""

import logging
import os

import h5py
import numpy as np

from ..utils.filename_parsing import merge_metadata, parse_recid
from .export import build_spike_arrays
from .spikes import _text, load_spikes

log = logging.getLogger(__name__)

STIMULUS = "stimulus/presentation/StimulusPatterns"
VALID = "stimulus/presentation/StimulusFrameValid"
BLOCKS = "intervals/stimulus_blocks"

PATTERN_BYTES = 32
US_PER_S = 1e6
# The frames are decoded in pieces: (F, 16, 16) is eight times what the
# packed patterns take, and an 18 h recording has a million frames.
READ_FRAMES = 1 << 16

# What only the sync knows. An export holds it, an NWB file does not.
SYNC_ONLY = ("time_arduino", "anomalies/block", "anomalies/frame",
             "anomalies/n_frames", "anomalies/time_us", "anomalies/de_index",
             "anomalies/arduino_index")


class NWBExport:
    """A recording read from an NWB file, in the shape of an export.

    It answers what an analysis asks of the zarr group read_export returns:
    export["time_mcs"], "valid" in export, export.attrs["units"]. The arrays
    are numpy arrays held in memory and cannot be written to.
    """

    def __init__(self, path: str, arrays: dict, attrs: dict):
        self.path = path
        self.attrs = attrs
        self._arrays = arrays
        for array in arrays.values():
            array.setflags(write=False)

    def __getitem__(self, name):
        key = str(name).strip("/")
        if key in self._arrays:
            return self._arrays[key]
        if key in SYNC_ONLY:
            raise KeyError(
                f"{key} belongs to the record of the sync, which an NWB file "
                f"does not hold. Read the export pyrave wrote for it "
                f"(RecID-{self.attrs.get('recid', '<n>')}.zarr).")
        raise KeyError(f"{key} is not in {self.path}, which holds "
                       f"{sorted(self._arrays)}")

    def __contains__(self, name) -> bool:
        return str(name).strip("/") in self._arrays

    def keys(self):
        return self._arrays.keys()

    def require_group(self, name):
        raise TypeError(
            f"{os.path.basename(self.path)} is an NWB file and is only read "
            f"here, so nothing can be stored in it ({name}). Use the export "
            f"pyrave wrote (.zarr) for that.")

    def __repr__(self) -> str:
        return (f"<NWBExport RecID {self.attrs.get('recid', '?')}: "
                f"{self.attrs.get('n_frames', 0)} frames in "
                f"{self.attrs.get('n_blocks', 0)} block(s), "
                f"{self.attrs.get('n_units', 0)} unit(s), "
                f"{os.path.basename(self.path)}>")


def _frames(handle, path: str) -> tuple[np.ndarray, np.ndarray]:
    """time_mcs (F,) and patterns (F, 32) of the stimulus in the file."""
    series = handle[STIMULUS]
    data = series["data"]
    if data.ndim != 3 or data.shape[1] * data.shape[2] != PATTERN_BYTES * 8:
        raise ValueError(
            f"{path}: the stimulus has the shape {data.shape}, expected "
            f"(frames, 16, 16), one value per LED.")
    if "timestamps" not in series:
        raise ValueError(
            f"{path}: the stimulus carries no time per frame "
            f"({STIMULUS}/timestamps), so its frames cannot be placed on the "
            f"MCS clock.")
    seconds = np.asarray(series["timestamps"][()], dtype=np.float64)
    if seconds.shape != (data.shape[0],):
        raise ValueError(f"{path}: {data.shape[0]} frames but "
                         f"{seconds.size} frame times")

    # The inverse of pyrave.stim.panel.decode: within a byte the first LED is
    # the lowest bit.
    patterns = np.empty((data.shape[0], PATTERN_BYTES), dtype=np.uint8)
    for first in range(0, data.shape[0], READ_FRAMES):
        lit = np.asarray(data[first:first + READ_FRAMES]) != 0
        patterns[first:first + len(lit)] = np.packbits(
            lit.reshape(len(lit), -1), axis=1, bitorder="little")

    # MEA X divided whole microseconds by a million. A double carries that
    # back without loss for any recording shorter than a few years.
    return np.rint(seconds * US_PER_S).astype(np.int64), patterns


def _valid(handle, n_frames: int, path: str) -> np.ndarray:
    """(F,) False where the LED log lost the frame."""
    if VALID not in handle:
        log.warning(f"{os.path.basename(path)} does not say which frames the "
                    f"LED log lost (no {VALID}); every frame is taken as "
                    f"written. An export of a current MEA X says it.")
        return np.ones(n_frames, dtype=bool)
    valid = np.asarray(handle[VALID]["data"][()]) != 0
    if valid.shape != (n_frames,):
        raise ValueError(f"{path}: {n_frames} frames but {valid.size} "
                         f"entries in {VALID}")
    return valid


def _blocks(handle, n_frames: int, path: str) -> dict:
    """blocks (B, 2), block (F,), block_end_us (B,) and what the table adds."""
    if BLOCKS not in handle:
        raise ValueError(
            f"{path} holds the stimulus but not its blocks ({BLOCKS}). Export "
            f"the recording again from its store with a current MEA X and "
            f"give it the synced stimulus:\n"
            f"  python -m meax.export <store.zarr> --stimulus <RecID-n.npz>")
    table = handle[BLOCKS]
    first = np.asarray(table["first_frame"][()], dtype=np.int64)
    count = np.asarray(table["n_frames"][()], dtype=np.int64)
    order = np.argsort(first, kind="stable")
    bounds = np.stack([first, first + count], axis=1)[order].reshape(-1, 2)

    inside = len(bounds) == 0 or (
        bounds[0, 0] >= 0 and bounds[-1, 1] <= n_frames
        and (bounds[:, 1] > bounds[:, 0]).all()
        and (bounds[1:, 0] >= bounds[:-1, 1]).all())
    if not inside:
        raise ValueError(f"{path}: the blocks in {BLOCKS} do not fit the "
                         f"{n_frames} frames of the stimulus")

    # Counted from 1 in the order of time, as in an export, so that the
    # number of a frame's block is its row in `blocks` plus one.
    block = np.zeros(n_frames, dtype=np.int16)
    for number, (start, stop) in enumerate(bounds, start=1):
        block[start:stop] = number

    return {
        "blocks": bounds.astype(np.int64),
        "block": block,
        "block_end_us": np.rint(np.asarray(table["stop_time"][()],
                                           dtype=np.float64)[order]
                                * US_PER_S).astype(np.int64),
        "numbers": (np.asarray(table["block"][()], dtype=np.int64)[order]
                    if "block" in table else np.arange(1, len(bounds) + 1)),
        "voltage": (np.asarray(table["voltage"][()], dtype=np.float64)[order]
                    if "voltage" in table else np.full(len(bounds), np.nan)),
    }


def _session_id(handle) -> str:
    """The name of the recording, which MEA X writes as the session id."""
    session = handle.get("general/session_id")
    return _text(session[()]) if session is not None else ""


def read_nwb_export(path: str) -> NWBExport:
    """Reads the NWB file of a recording as an export.

    The file has to hold the stimulus, which MEA X writes into it once pyrave
    has synced the recording. A file without units is read as well; like an
    export that was synced without a spike file it then carries no spikes.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No NWB file at {path}")
    name = os.path.basename(path)

    with h5py.File(path, "r") as handle:
        if STIMULUS not in handle:
            raise ValueError(
                f"{path} holds no stimulus. MEA X adds it once pyrave has "
                f"synced the recording:\n"
                f"  python -m meax.export {name} --stimulus <RecID-n.npz>")
        times, patterns = _frames(handle, path)
        valid = _valid(handle, len(times), path)
        blocks = _blocks(handle, len(times), path)
        session_id = _session_id(handle)
        has_units = "units" in handle and "spike_times" in handle["units"]

    recid = parse_recid(name)
    if recid is None:
        recid = parse_recid(session_id)
    if recid is None:
        raise ValueError(f"No RecID in the file name or the session id of "
                         f"{name}")

    arrays = {"time_mcs": times, "patterns": patterns, "valid": valid,
              "blocks": blocks["blocks"], "block": blocks["block"],
              "block_end_us": blocks["block_end_us"]}
    bounds = blocks["blocks"]
    attrs = {
        # What this recording is. MEA X names the session after the
        # recording, so that name is asked before the one of the file.
        **{key: value for key, value
           in merge_metadata(session_id, name).items() if value is not None},
        "recid": int(recid),
        "n_frames": int(len(times)),
        "n_blocks": int(len(bounds)),
        "n_valid_frames": int(valid.sum()),
        "n_filled_frames": int(valid.size - valid.sum()),
        "block_frames": [int(stop - start) for start, stop in bounds],
        # The number each block carries in the file, which differs from its
        # row when only some blocks of a recording were written.
        "block_numbers": [int(number) for number in blocks["numbers"]],
        # At which voltage of the LED driver each block ran. Only the NWB
        # file knows it per block; None where it does not.
        "block_voltage_v": [None if np.isnan(value) else float(value)
                            for value in blocks["voltage"]],
        "source_nwb": name,
        "source_nwb_path": os.path.abspath(path),
    }

    if has_units:
        spikes = load_spikes(path)
        arrays.update(build_spike_arrays(spikes))
        attrs.update({
            "units": list(spikes.units),
            "n_units": int(spikes.n_units),
            "n_spikes": int(spikes.n_spikes),
            "sample_rate": float(spikes.sample_rate),
            "counter_overflows": int(spikes.n_overflows),
            "source_spikes": name,
            "source_spikes_path": os.path.abspath(path),
        })
    else:
        log.warning(f"{name} holds no units, so the recording is read "
                    f"without spikes")

    export = NWBExport(path, arrays, attrs)
    log.info(f"Read {export!r}")
    return export
