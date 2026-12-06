"""Where the recordings are and where the figures go.

The figures read one NWB file per recording. The files are not part of the
repository; data/README.md says where they come from. A file is found by the
number of its recording (RecID), which is part of every file name, in the
folder itself or in one below it (a download from DANDI has one per culture):

    from ndpaper.data import nwb_of, output_dir

    nwb_of(875)             # data/2025-06-30T16-24-58_RecID-875_..._DIV25_2.nwb
    output_dir("fig5")      # outputs/fig5, made if it is not there

Both folders sit in the clone of the repository. Two environment variables
point somewhere else:

    NEURODISCO_DATA       folder that holds the NWB files
    NEURODISCO_OUTPUTS    folder the figures are written to

``python -m ndpaper.data`` lists the recordings of data/recordings.toml and
says which of them it finds.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tomllib
from pathlib import Path

#: The clone of the repository (the package is installed with ``pip install -e .``).
REPOSITORY = Path(__file__).resolve().parents[1]
RECORDINGS = REPOSITORY / "data" / "recordings.toml"
NWB_SUFFIX = ".nwb"


def data_dir() -> Path:
    """Folder that holds the NWB files."""
    return Path(os.environ.get("NEURODISCO_DATA") or REPOSITORY / "data")


def output_dir(*parts: str) -> Path:
    """Folder the figures of one figure folder are written to; made if missing."""
    folder = Path(os.environ.get("NEURODISCO_OUTPUTS") or REPOSITORY / "outputs").joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def recordings() -> list[dict]:
    """The recordings behind the figures, as data/recordings.toml lists them."""
    with open(RECORDINGS, "rb") as handle:
        return tomllib.load(handle)["recording"]


def nwb_of(recid: int, folder: str | Path | None = None) -> Path:
    """The NWB file of a recording.

    Args:
        recid: Number of the recording, e.g. 875 for ``..._RecID-875_...``
            and 1 for ``..._RecID-001_...``.
        folder: Where to look, with the folders in it; by default
            :func:`data_dir`.

    Raises:
        FileNotFoundError: If the folder holds no NWB file of this recording.
        ValueError: If it holds more than one.
    """
    folder = Path(folder) if folder is not None else data_dir()
    named = re.compile(rf"RecID[-_]?0*{int(recid)}(?!\d)")
    found = sorted(
        path for path in folder.rglob(f"*{NWB_SUFFIX}") if named.search(path.name)
    ) if folder.is_dir() else []
    if not found:
        raise FileNotFoundError(
            f"No NWB file of RecID-{recid} in {folder}. data/README.md says "
            "where the recordings come from; NEURODISCO_DATA names another folder."
        )
    if len(found) > 1:
        raise ValueError(
            f"{len(found)} NWB files of RecID-{recid} in {folder}: "
            + ", ".join(str(path.relative_to(folder)) for path in found)
        )
    return found[0]


def sha256_of(path: str | Path) -> str:
    """Checksum of a file, as data/recordings.toml states it."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    """List the recordings and say which are there. Returns the number missing or wrong."""
    print(f"NWB files are looked for in {data_dir()}\n")
    problems = 0
    for entry in recordings():
        recid, figures = entry["recid"], ", ".join(entry["figures"])
        try:
            path = nwb_of(recid)
        except (FileNotFoundError, ValueError) as problem:
            problems += 1
            state = "missing" if isinstance(problem, FileNotFoundError) else "several files"
            print(f"RecID-{recid:<5} {state:<14} {figures}")
            continue
        state = "found"
        if entry.get("sha256"):
            same = sha256_of(path) == entry["sha256"]
            state = "found, checked" if same else "CHECKSUM DIFFERS"
            problems += not same
        print(f"RecID-{recid:<5} {state:<14} {figures}\n            {path.name}")
    return problems


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
