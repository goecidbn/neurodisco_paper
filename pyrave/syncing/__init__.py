"""Turning the three files of a recording into one synced export.

    from pyrave.syncing import sync_recording

    export = sync_recording(led="...txt", de="..._only-de.h5",
                            spikes="..._spikesonly.h5", out="synced")

The single steps are importable on their own; see the README.

Copy in neurodisco_paper: only what reads an export or an NWB file (export,
nwb, spikes, led_log). The sync itself (sync_recording and the modules it is
made of) is not here; the NWB files of the figures are synced already.
"""

from .export import build_frames, describe, read_export, write_export
from .led_log import LEDLog, LineType, load_led_log, unwrap_clock
from .nwb import NWBExport, read_nwb_export
from .spikes import Spikes, load_spikes

__all__ = [
    "LEDLog", "LineType", "NWBExport",
    "Spikes",
    "build_frames",
    "describe",
    "load_led_log",
    "load_spikes", "read_export",
    "read_nwb_export",
    "unwrap_clock",
    "write_export",
]
