"""Shared by the tests: a small synthetic recording, and the folders of the figure scripts."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent
for folder in (HERE, REPOSITORY / "fig4_receptive_fields", REPOSITORY / "fig5_frozen_noise"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import synthetic  # noqa: E402


@pytest.fixture
def recording(tmp_path, monkeypatch):
    """The NWB file of the synthetic recording, in a folder ndpaper.data looks in."""
    path = synthetic.write_recording(tmp_path)
    monkeypatch.setenv("NEURODISCO_DATA", str(tmp_path))
    monkeypatch.setenv("NEURODISCO_OUTPUTS", str(tmp_path / "outputs"))
    return path
