"""Writing a synced recording to a zarr and reading it back.

This creates one group per recording carrying everything later steps need:
- Frames on both clocks
- Stimulus patterns 
- Spikes
- Sync record 
The input files are not needed again.

Layout:

    /                        attrs: what the recording is (recid, mea_id,
                                    headstage, coverage, correlation,
                                    voltage_v, div, protocol, blocked, date),
                                    how the sync went (handshake_version,
                                    drift_ppm, block_drift_ms, block_lost_ms,
                                    handshake variants, problems,
                                    tolerance_us, override), what the arduino
                                    wrote (line_counts, n_unparsable,
                                    n_malformed_multiplex), the spikes (units,
                                    sample_rate) and the source_* filenames
    /time_mcs      (F,)     int64   frame start on the MCS clock [us]
    /time_arduino  (F,)     int64   frame start on the arduino clock [us],
                                    unwrapped; -1 where the LED log lost a frame
    /patterns      (F, 32)  uint8   32 bytes = 256 LED bits of that frame
    /valid         (F,)     bool    False where the pattern was carried forward
    /block         (F,)     int16   which stimulation block a frame belongs to,
                                    counted from 1
    /blocks        (B, 2)   int64   [first, last) frame index per block
    /block_end_us  (B,)     int64   when the last frame of a block ends [us]
    /anomalies/block        (A,)  int64  which block, counted from 1
    /anomalies/frame        (A,)  int64  index into the arrays above
    /anomalies/n_frames     (A,)  int64  how many frames are missing there
    /anomalies/time_us      (A,)  int64  when, on the MCS clock
    /anomalies/de_index     (A,)  int64  index into the raw digital events
    /anomalies/arduino_index (A,) int64  index into the raw LED log
    /spike_times   (S,)    float64  spike times on the MCS clock [s]
    /spike_offsets (U+1,)   int64   unit u is spike_times[off[u]:off[u + 1]];
                                    the unit names are in the attrs

The MCS clock is the reference. The arduino clock is only kept for comparison.
"""

import logging
import os
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import zarr

from ..utils.filename_parsing import merge_metadata
from .led_log import LineType
from .spikes import NWB_SUFFIX

log = logging.getLogger(__name__)

PATTERN_BYTES = 32
NO_ARDUINO_FRAME = -1


def _version() -> str:
    try:
        return version("pyrave")
    except PackageNotFoundError:
        return "unknown"


def _block_bounds(alignment) -> np.ndarray:
    """[first, last) frame index of every block in the concatenated arrays."""
    bounds, offset = [], 0
    for block in alignment.blocks:
        bounds.append((offset, offset + block.n_de))
        offset += block.n_de
    return np.asarray(bounds, dtype=np.int64).reshape(-1, 2)


def _frames_of_block(block, ard_block, de_block, de_times):
    """Lays out the frames of one block on the MCS clock.

    Every digital event opens a frame. An arduino line that falls into the same
    interval as the one before it is an extra pattern change: it was shown, so
    it becomes a frame of its own, starting where the arduino switched.

    Returns, per emitted frame: its start on the MCS clock, the arduino line it
    came from (-1 when the arduino logged none), and the index of the first
    emitted frame of every digital event.
    """
    n_de = de_block.stop - de_block.start
    de = np.asarray(de_times[de_block.start:de_block.stop], dtype=np.int64)
    partner = np.asarray(block.partner, dtype=np.int64)
    mapped = np.asarray(block.mapped, dtype=np.int64)

    # The lines of one digital event have to sit together for the grouping
    # below; they do unless the mapping ran backwards somewhere.
    if partner.size and not np.all(np.diff(partner) >= 0):
        order = np.argsort(partner, kind="stable")
        partner, mapped = partner[order], mapped[order]

    counts = np.bincount(partner, minlength=n_de)[:n_de] if partner.size \
        else np.zeros(n_de, dtype=np.int64)
    first_line = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)

    emitted = np.maximum(counts, 1)                 # a frame even with no line
    offsets = np.concatenate([[0], np.cumsum(emitted)]).astype(np.int64)

    event = np.repeat(np.arange(n_de), emitted)    # which event a frame is in
    slot = np.arange(offsets[-1]) - offsets[event]  # 0 for the event itself
    source = np.where(counts[event] > 0, first_line[event] + slot, -1)

    times = np.where(slot == 0, de[event],
                     mapped[np.clip(source, 0, max(len(mapped) - 1, 0))])
    return times.astype(np.int64), source, offsets[:n_de]


def build_frames(led, events, arduino_search, de_search, alignment,
                 arduino_times=None):
    """Assembles the per-frame arrays of one recording on the MCS time base.

    Returns the dict of arrays that write_export puts into an export.
    """
    arduino_times = (led.timestamps if arduino_times is None else arduino_times)

    time_mcs, time_arduino, patterns, valid, block_ids = [], [], [], [], []
    bounds, event_offsets, block_ends, written = [], [], [], 0

    for index, block in enumerate(alignment.blocks):
        de_block = de_search.stimulus_frames(index)
        ard_block = arduino_search.stimulus_frames(index)
        times, source, offsets = _frames_of_block(block, ard_block, de_block,
                                                  events.de)
        missing = source < 0
        lines = ard_block.start + np.clip(source, 0, None)

        time_mcs.append(times)
        arduino_slice = np.asarray(arduino_times, dtype=np.int64)[lines]
        arduino_slice[missing] = NO_ARDUINO_FRAME
        time_arduino.append(arduino_slice)

        # A frame the LED log never wrote is not a dark frame: the arduino
        # simply did not switch, so the previous pattern was still on. Carry it
        # forward. Only a hole in the very first frame of a block stays zero,
        # because there is nothing earlier to carry.
        block_patterns = led.patterns[lines].copy()
        if missing.any():
            last_written = np.maximum.accumulate(
                np.where(~missing, np.arange(len(missing)), 0))
            block_patterns[missing] = block_patterns[last_written[missing]]
            if missing[0]:
                block_patterns[0] = 0
        patterns.append(block_patterns)
        valid.append(~missing)
        block_ids.append(np.full(len(times), index + 1, dtype=np.int16))

        # The last frame of a block ends where the stop handshake begins, and
        # that edge is not a frame itself, so its time has to be kept too.
        block_ends.append(int(events.de[min(de_block.stop,
                                            len(events.de) - 1)]))
        bounds.append((written, written + len(times)))
        event_offsets.append(written + offsets)
        written += len(times)

    blocks = _block_bounds(alignment)

    # An anomaly carries indices into the raw files, which are of no use to
    # anyone reading only the export. Its position among the exportd frames is
    # added here, so that the export can be looked at on its own.
    frames, fields = [], {name: [] for name in
                          ("block", "n_frames", "time_us", "de_index",
                           "arduino_index")}
    for index, block in enumerate(alignment.blocks):
        offset = blocks[index][0] - de_search.stimulus_frames(index).start
        for anomaly in block.anomalies:
            frames.append(anomaly.de_index + offset)
            fields["block"].append(anomaly.block)
            fields["n_frames"].append(anomaly.n_frames)
            fields["time_us"].append(round(anomaly.time_s * 1e6))
            fields["de_index"].append(anomaly.de_index)
            fields["arduino_index"].append(anomaly.arduino_index)

    def join(pieces, dtype, columns=()):
        if pieces:
            return np.concatenate(pieces).astype(dtype)
        return np.empty((0,) + columns, dtype=dtype)

    arrays = {
        "time_mcs": join(time_mcs, np.int64),
        "time_arduino": join(time_arduino, np.int64),
        "patterns": join(patterns, np.uint8, (PATTERN_BYTES,)),
        "valid": join(valid, bool),
        "block": join(block_ids, np.int16),
        "blocks": blocks,
        "anomalies/frame": np.asarray(frames, dtype=np.int64),
    }
    arrays["block_end_us"] = np.asarray(block_ends, dtype=np.int64)
    arrays.update({f"anomalies/{name}": np.asarray(values, dtype=np.int64)
                   for name, values in fields.items()})
    return arrays


def build_spike_arrays(spikes) -> dict:
    """Flattens the spike trains into one array plus per-unit offsets.

    The train of unit u is spike_times[spike_offsets[u]:spike_offsets[u + 1]].
    """
    lengths = [train.size for train in spikes.times]
    return {
        "spike_times": (np.concatenate(spikes.times) if lengths
                        else np.empty(0, dtype=np.float64)).astype(np.float64),
        "spike_offsets": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
    }


def write_export(path, led, events, arduino_search, de_search, alignment,
               arduino_times=None, spikes=None, override=None, tolerance_us=1000,
               chunk=1 << 18):
    """Writes one synced recording to a export at path."""
    arrays = build_frames(led, events, arduino_search, de_search, alignment,
                          arduino_times)
    if spikes is not None:
        if spikes.recid != events.recid:
            log.warning(f"RecID in the file names differs: spikes {spikes.recid}, "
                        f"digital events {events.recid}, writing it anyway")
        arrays.update(build_spike_arrays(spikes))
    n_frames = len(arrays["time_mcs"])

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    root = zarr.open_group(path, mode="w")
    sources = [getattr(led, "path", ""), getattr(events, "path", "")]
    if spikes is not None:
        sources.append(spikes.path)

    root.attrs.update({
        # What this recording is, as far as the file names say.
        **{key: value for key, value in merge_metadata(*sources).items()
           if value is not None},
        # What the arduino wrote: the census of its log, so that a recording
        # can be judged without the 17 GB file it came from.
        "line_counts": {str(key): int(value)
                        for key, value in getattr(led, "line_counts", {}).items()},
        "n_unparsable": int(getattr(led, "n_unparsable", 0)),
        "n_malformed_multiplex": int(getattr(led, "n_malformed_multiplex", 0)),
        "n_led_lines": int(sum(getattr(led, "line_counts", {}).values())),
        "recid": int(events.recid),
        "handshake_version": de_search.handshake_version,
        "n_frames": int(n_frames),
        "n_blocks": int(len(alignment.blocks)),
        "n_anomalies": int(len(alignment.anomalies)),
        "n_valid_frames": int(arrays["valid"].sum()),
        "n_filled_frames": int(arrays["valid"].size - arrays["valid"].sum()),
        # Per block, in the order of /blocks.
        "block_frames": [int(b.n_de) for b in alignment.blocks],
        "block_anomalies": [int(len(b.anomalies)) for b in alignment.blocks],
        "block_lost_frames": [int(sum(a.n_frames for a in b.anomalies))
                              for b in alignment.blocks],
        "drift_ppm": [float(b.drift_ppm) for b in alignment.blocks],
        # The same drift as a stretch of time, and what the lost frames cost.
        # Both are kept so that a recording can be judged in milliseconds
        # without knowing how long its blocks were.
        "block_drift_ms": [float(b.drift_ms) for b in alignment.blocks],
        "block_lost_ms": [float(b.lost_ms) for b in alignment.blocks],
        "block_frame_us": [float(b.frame_us) for b in alignment.blocks],
        "block_seconds": [float(b.duration_s) for b in alignment.blocks],
        "max_residual_us": [float(b.max_residual_us) for b in alignment.blocks],
        "handshake_starts": [m.variant for m in de_search.starts],
        "handshake_stops": [m.variant for m in de_search.stops],
        "tolerance_us": int(tolerance_us),
        # The names for reading, the full paths for finding the files again.
        "source_led": os.path.basename(led.path),
        "source_de": os.path.basename(events.path),
        "source_led_path": os.path.abspath(led.path) if led.path else "",
        "source_de_path": os.path.abspath(events.path) if events.path else "",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pyrave_version": _version(),
        # Everything that went wrong, from both clocks and from their
        # comparison. A recording with no usable block has nothing in the
        # alignment, so the searches have to be asked as well.
        "problems": (alignment.problems()
                     + [f'MCS: {problem}' for problem in de_search.problems()]
                     + [f'arduino: {problem}' for problem in arduino_search.problems()]),
        "override": override.summary() if override is not None else "",
    })
    if spikes is not None:
        root.attrs.update({
            "units": list(spikes.units),
            "n_units": int(spikes.n_units),
            "n_spikes": int(spikes.n_spikes),
            "sample_rate": float(spikes.sample_rate),
            "counter_overflows": int(spikes.n_overflows),
            "source_spikes": os.path.basename(spikes.path),
            "source_spikes_path": os.path.abspath(spikes.path),
        })

    for name, array in arrays.items():
        chunks = (min(chunk, max(len(array), 1)),) + array.shape[1:]
        if array.size == 0:
            chunks = (1,) + array.shape[1:]
        root.create_array(name, shape=array.shape, dtype=array.dtype, chunks=chunks,
                          overwrite=True)[...] = array

    if n_frames == 0:
        log.error(f"RecID {events.recid}: no usable block, the export at {path} holds "
                  f"only the record of what went wrong. See its 'problems' attribute.")
    else:
        log.info(f"Wrote {n_frames} frames to {path} "
                 f"({arrays['valid'].size - int(arrays['valid'].sum())} filled in)")
    return root


def describe(export, max_problems: int = 6) -> str:
    """A readable summary of one export, for the log and the terminal."""
    attrs = dict(export.attrs)
    line_counts = attrs.get("line_counts", {})
    known = {str(int(t)): t.name for t in LineType}

    def value(key, unit="", missing="?"):
        found = attrs.get(key)
        return missing if found is None else f"{found}{unit}"

    lines = [
        f"RecID {attrs.get('recid', '?')}   "
        f"MEA {value('mea_id')}   HS {value('headstage')}   "
        f"DIV {value('div')}   {value('date')}",
        f"  protocol    {value('protocol')}"
        + ("   BLOCKED" if attrs.get("blocked") else ""),
        f"  stimulus    coverage {value('coverage')}   "
        f"correlation {value('correlation')}   {value('voltage_v', ' V')}",
        f"  sync        {value('handshake_version')}, {value('n_blocks')} block(s), "
        f"{value('n_frames')} frames, {value('n_anomalies')} anomalies",
    ]
    if attrs.get("drift_ppm"):
        milliseconds = attrs.get("block_drift_ms") or []
        frames = attrs.get("block_frame_us") or []
        lost = attrs.get("block_lost_ms") or []
        lines.append(f"  drift       {'block':<7}{'ppm':>9}{'drift':>12}"
                     f"{'patterns':>11}{'anomalies':>12}")
        for index, drift in enumerate(attrs["drift_ppm"]):
            drifted = milliseconds[index] if index < len(milliseconds) else None
            frame_ms = (frames[index] / 1000.0
                        if index < len(frames) and frames[index] else None)
            lines.append(
                f"              {index + 1:<7}{drift:>+9.3f}"
                + (f"{drifted:>+9.1f} ms" if drifted is not None else f"{'?':>12}")
                + (f"{drifted / frame_ms:>+11.2f}"
                   if drifted is not None and frame_ms else f"{'?':>11}")
                + (f"{lost[index]:>9.1f} ms" if index < len(lost)
                   else f"{'?':>12}"))
    if attrs.get("n_units") is not None:
        lines.append(f"  spikes      {attrs['n_units']} units, "
                     f"{attrs['n_spikes']} spikes")
    if line_counts:
        census = "  ".join(f"{known.get(key, '?')}({key})={count}"
                           for key, count in sorted(line_counts.items(),
                                                    key=lambda item: int(item[0])))
        lines.append(f"  LED log     {attrs.get('n_led_lines', 0)} lines   {census}")
        if attrs.get("n_unparsable") or attrs.get("n_malformed_multiplex"):
            lines.append(f"              {attrs.get('n_unparsable', 0)} unparsable, "
                         f"{attrs.get('n_malformed_multiplex', 0)} malformed multiplex")
    if attrs.get("override"):
        lines.append(f"  override    {attrs['override']}")
    problems = list(attrs.get("problems", []))
    for problem in problems[:max_problems]:
        lines.append(f"  PROBLEM     {problem}")
    if len(problems) > max_problems:
        lines.append(f"              ... and {len(problems) - max_problems} more, "
                     f"in the figure and in the 'problems' attribute")
    return "\n".join(lines)


def read_export(path):
    """Opens an export written by write_export. Returns the zarr group.

    The NWB file MEA X exports (.nwb) is read as well, once it holds the
    stimulus. It comes back in the same shape, so whatever takes an export
    takes it too; see pyrave.syncing.nwb for what it carries and what not.
    """
    if str(path).lower().endswith(NWB_SUFFIX):
        from .nwb import read_nwb_export      # nwb builds on this module
        return read_nwb_export(str(path))
    if not os.path.exists(path):
        raise FileNotFoundError(f"No export at {path}")
    root = zarr.open_group(path, mode="r")
    missing = [name for name in ("time_mcs", "anomalies/de_index")
               if name not in root]
    if missing:
        raise ValueError(
            f"{path} is missing {missing}, so it was written by an older "
            f"pyrave: the clock is now named after the Multi Channel Systems "
            f"recorder that keeps it (time_mcs) and the event stream after "
            f"the digital events (anomalies/de_index). Sync the recording "
            f"again.")
    return root


def unit_spikes(export, unit) -> np.ndarray:
    """Spike times of one unit, given by name or by index."""
    units = list(export.attrs["units"])
    index = units.index(unit) if isinstance(unit, str) else int(unit)
    offsets = export["spike_offsets"]
    return export["spike_times"][int(offsets[index]):int(offsets[index + 1])]


def recorded_span(export):
    """(first, last) spike time of the whole recording, in seconds.

    The recorder runs before the stimulation starts and after it ends, so
    this reaches further than the frames do. None when the export carries no
    spikes.
    """
    if "spike_times" not in export or "spike_offsets" not in export:
        return None
    offsets = np.asarray(export["spike_offsets"][:], dtype=np.int64)
    times = export["spike_times"]
    # Each unit's train is sorted, so only its two ends have to be read.
    ends = [(float(times[int(first)]), float(times[int(last) - 1]))
            for first, last in zip(offsets[:-1], offsets[1:]) if last > first]
    if not ends:
        return None
    return min(a for a, _ in ends), max(b for _, b in ends)


def counts_between(export, start_s: float, end_s: float) -> np.ndarray:
    """(U,) how many spikes each unit fired in [start_s, end_s).

    Works anywhere in the recording, with frames or without, which is what
    the time before and after the stimulation needs.
    """
    offsets = np.asarray(export["spike_offsets"][:], dtype=np.int64)
    times = export["spike_times"]
    found = np.zeros(max(len(offsets) - 1, 0), dtype=np.int64)
    for row, (first, last) in enumerate(zip(offsets[:-1], offsets[1:])):
        if last <= first:
            continue
        train = np.asarray(times[int(first):int(last)], dtype=np.float64)
        found[row] = int(np.searchsorted(train, end_s)
                         - np.searchsorted(train, start_s))
    return found
