"""Convert stimulation-event CSV files into the stimulus-interval table format.

The analysis expects one row per interval (``start``, ``end``, ``pattern``,
``voltage``) covering the whole recording. Some recordings were exported as
a list of stimulation events instead; this module converts them and fills
the gaps between stimulations with spontaneous intervals.

Example:
    from burstcorr.csv_converter import convert_recording_csv

    intervals = convert_recording_csv(
        "new_events.csv",
        "converted_intervals.csv",
        recording_filename="recording.h5",
        recording_end_s=64_800,
        compose_pattern=False,
    )

Set compose_pattern=True for labels such as '0.08_p0'. Original columns are
retained; columns whose names collide with generated fields are renamed to
source_<name> (with a numeric suffix if necessary). source_row is the zero-based
source row position; generated spontaneous rows have missing source metadata.
Intervals use seconds and the [start, end) convention. No timing offsets are
applied. The 18-hour default is an assumption, not inferred recording metadata.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _read_events(path):
    """Read CSV fields, including unquoted bracketed tuples and vectors.

    Args:
        path: Path to a UTF-8 comma-separated event file.

    Returns:
        A DataFrame retaining source field text and logical column names.

    Raises:
        ValueError: If brackets, headers, or row lengths are inconsistent.
    """
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for line_number, pieces in enumerate(csv.reader(stream), start=1):
            if not pieces or all(not piece.strip() for piece in pieces):
                continue
            fields, pending, stack = [], [], []
            for piece in pieces:
                pending.append(piece)
                for char in piece:
                    if char in "([{" :
                        stack.append(char)
                    elif char in ")]}":
                        if not stack or stack.pop() != {")": "(", "]": "[", "}": "{"}[char]:
                            raise ValueError(f"Mismatched brackets at CSV row {line_number}.")
                if not stack:
                    fields.append(",".join(pending))
                    pending = []
            if pending or stack:
                raise ValueError(f"Unclosed bracket at CSV row {line_number}.")
            rows.append(fields)
    if not rows:
        raise ValueError("CSV has no header.")
    headers = rows[0]
    if len(set(headers)) != len(headers) or any(not h.strip() for h in headers):
        raise ValueError("CSV headers must be nonempty and unique.")
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(headers):
            raise ValueError(f"CSV row {number} has {len(row)} fields; expected {len(headers)}.")
    return pd.DataFrame(rows[1:], columns=headers)


def _normalized(name):
    """Normalize a header for matching.

    Args:
        name: Source column name.

    Returns:
        Lowercase name with punctuation and whitespace removed.
    """
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _light_times(events):
    """Extract light boundaries from separate columns or a tuple column.

    Args:
        events: Source event DataFrame.

    Returns:
        A pair of numeric arrays containing light start and end times.

    Raises:
        ValueError: If light columns are absent, ambiguous, or nonnumeric.
    """
    names = {}
    for column in events:
        key = _normalized(column)
        if key in names:
            raise ValueError(f"Ambiguous normalized header: {column!r}.")
        names[key] = column
    if "lightstarttime" in names and "lightendtime" in names:
        start = events[names["lightstarttime"]]
        end = events[names["lightendtime"]]
    elif "lightstarttimelightendtime" in names:
        values = events[names["lightstarttimelightendtime"]]
        pairs = []
        for value in values:
            if isinstance(value, (tuple, list, np.ndarray)):
                pair = list(value)
            else:
                pair = str(value).strip().strip("()[]").split(",")
            if len(pair) != 2:
                raise ValueError(f"Expected two light boundary values: {value!r}.")
            pairs.append(pair)
        start = [pair[0] for pair in pairs]
        end = [pair[1] for pair in pairs]
    else:
        raise ValueError("Expected light_start_time and light_end_time, or their tuple column.")
    return (np.asarray(pd.to_numeric(start, errors="raise"), dtype=float),
            np.asarray(pd.to_numeric(end, errors="raise"), dtype=float))


def convert_recording_csv(
    source,
    output_csv=None,
    *,
    compose_pattern=False,
    recording_start_s=0.0,
    recording_end_s=64_800.0,
    recording_filename=None,
):
    """Convert stimulation events into chronological pipeline intervals.

    Stimulation boundaries come exclusively from light start/end times.
    Spontaneous rows fill every positive gap within recording bounds. Adjacent
    stimulation events remain separate. Overlapping events are rejected rather
    than silently merged. All source metadata is retained on stimulation rows.

    Args:
        source: Event CSV path or pandas DataFrame. Required fields are pattern,
            percentage, voltage, and light boundaries (separate columns or a
            '(light-start_time,light-end_time)' tuple column). Percentage values
            are percentage points: '8%' or 8 means 0.08; 0.08 means 0.0008.
        output_csv: Optional destination CSV path. Existing files are overwritten.
        compose_pattern: Whether to combine percentage fraction and integer
            pattern ID, e.g. '0.08_p0'. Defaults to False, pooling pattern IDs
            under the same percentage and voltage in downstream selection.
        recording_start_s: Recording start in seconds. Defaults to 0.
        recording_end_s: Recording end in seconds. Defaults to 64800 (18 hours).
            Must be supplied explicitly for other recording lengths; this
            function does not infer recording duration from stimulation times.
        recording_filename: Optional spike-recording filename for every output
            row. If omitted, one unique nonempty source filename is used when
            available; otherwise filename is missing. Whether downstream code
            requires a filename depends on that pipeline's loading interface.

    Returns:
        A DataFrame with filename, stim_phases, start, end, voltage, pattern,
        pattern_val, is_spont, wid, percentage_fraction, pattern_id, source_row,
        and all remaining original metadata. wid starts at zero. pattern_val is
        the fraction without composition and NaN with composition or for spont.
        Source pattern is preserved as source_pattern as well as pattern_id.
        Spontaneous rows have pattern='spont' and voltage=NaN. Rename mappings
        are recorded in the DataFrame attrs['source_column_mapping'].

    Raises:
        TypeError: If compose_pattern is not boolean.
        ValueError: If required fields are missing, metadata is invalid, events
            overlap, or light intervals fall outside the recording bounds.
    """
    if not isinstance(compose_pattern, (bool, np.bool_)):
        raise TypeError("compose_pattern must be True or False.")
    lower, upper = float(recording_start_s), float(recording_end_s)
    if not np.isfinite([lower, upper]).all() or lower < 0 or upper <= lower:
        raise ValueError("Recording bounds must be finite with 0 <= start < end.")
    events = source.copy(deep=True) if isinstance(source, pd.DataFrame) else _read_events(source)
    if not events.columns.is_unique:
        raise ValueError("Source columns must be unique.")
    lookup = {_normalized(c): c for c in events}
    for required in ("pattern", "percentage", "voltage"):
        if required not in lookup:
            raise ValueError(f"Missing required column: {required}.")
    starts, ends = _light_times(events)
    if (not np.isfinite(starts).all() or not np.isfinite(ends).all()
            or np.any(ends <= starts) or np.any(starts < lower) or np.any(ends > upper)):
        raise ValueError("Light intervals must be finite, positive, and within recording bounds.")
    fractions = pd.to_numeric(
        events[lookup["percentage"]].astype(str).str.strip().str.removesuffix("%").str.strip(),
        errors="raise",
    ).to_numpy(dtype=float) / 100.0
    ids = pd.to_numeric(events[lookup["pattern"]], errors="raise").to_numpy(dtype=float)
    voltages = pd.to_numeric(events[lookup["voltage"]], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(fractions).all() or np.any((fractions < 0) | (fractions > 1)):
        raise ValueError("Percentage must be finite and between 0 and 100 percent.")
    if not np.isfinite(ids).all() or np.any(ids < 0) or np.any(ids != np.floor(ids)):
        raise ValueError("Pattern IDs must be finite nonnegative integers.")
    if not np.isfinite(voltages).all():
        raise ValueError("Voltages must be finite.")
    if recording_filename is None and "filename" in lookup:
        candidates = events[lookup["filename"]].dropna().astype(str)
        candidates = candidates[candidates.str.strip().ne("")].unique()
        if len(candidates) > 1:
            raise ValueError("Multiple source filenames: supply recording_filename explicitly.")
        if len(candidates) == 1:
            recording_filename = candidates[0]
    target = ["filename", "stim_phases", "start", "end", "voltage", "pattern",
              "pattern_val", "is_spont", "wid", "percentage_fraction", "pattern_id", "source_row"]
    occupied = set(events.columns) | set(target)
    mapping = {}
    for column in events:
        renamed = column
        if column in target:
            base = f"source_{column}"
            renamed = base
            suffix = 2
            while renamed in occupied:
                renamed = f"{base}_{suffix}"
                suffix += 1
        mapping[column] = renamed
        occupied.add(renamed)
    metadata = events.rename(columns=mapping).to_dict("records")
    rows = []
    cursor = lower
    for index in np.argsort(starts, kind="stable"):
        start, end = float(starts[index]), float(ends[index])
        if start < cursor:
            raise ValueError(f"Overlapping light intervals at source row {index}.")
        if start > cursor:
            rows.append({"start": cursor, "end": start, "is_spont": True, "pattern": "spont"})
        label = format(float(fractions[index]), ".15g")
        if compose_pattern:
            label += f"_p{int(ids[index])}"
        rows.append({**metadata[index], "start": start, "end": end,
                     "is_spont": False, "pattern": label, "voltage": voltages[index],
                     "pattern_val": np.nan if compose_pattern else fractions[index],
                     "percentage_fraction": fractions[index], "pattern_id": int(ids[index]),
                     "source_row": int(index)})
        cursor = end
    if cursor < upper:
        rows.append({"start": cursor, "end": upper, "is_spont": True, "pattern": "spont"})
    converted = pd.DataFrame(rows)
    converted["filename"] = recording_filename
    converted["stim_phases"] = list(zip(converted["start"], converted["end"]))
    converted["wid"] = np.arange(len(converted))
    converted = converted.reindex(columns=target + list(mapping.values()))
    converted["pattern_id"] = converted["pattern_id"].astype("Int64")
    converted["source_row"] = converted["source_row"].astype("Int64")
    converted.attrs["source_column_mapping"] = mapping
    if output_csv is not None:
        destination = Path(output_csv)
        destination.parent.mkdir(parents=True, exist_ok=True)
        converted.to_csv(destination, index=False)
    return converted
