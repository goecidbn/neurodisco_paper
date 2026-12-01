"""Fig. 5: the panels on their recordings, and the reader of the panel scripts.

The panel tests need the NWB files of RecID 1216 and 875 in data/ and are
skipped without them. Each runs the script of a panel as it stands, checks
that the figure is written, and holds the numbers the panel shows against
reference/fig5/numbers.npz (see fig5_numbers.py). They take a few minutes.
"""

import numpy as np
import pytest

import fig5_numbers
import synthetic
from ndpaper.data import nwb_of
from nwb_io import load_nwb_stimulus, load_nwb_to_dict


def _has(recid):
    try:
        nwb_of(recid)
    except FileNotFoundError:
        return False
    return True


# ---------------------------------------------------------- the reader, no data

def test_units_are_read_as_the_panel_scripts_expect(recording):
    units = load_nwb_to_dict(str(recording))
    assert list(units) == list(synthetic.FIELDS)
    assert all(train.ndim == 1 and train.dtype == float for train in units.values())


def test_stimulus_is_read_without_the_frames_the_led_log_lost(recording):
    led, blocks, index_offset = load_nwb_stimulus(str(recording), load_patterns=True)
    lost = sum(len(frames) for frames in synthetic.LOST.values())
    kept = sum(block[0] for block in synthetic.BLOCKS) - lost
    assert len(led["timestamps"]) == len(index_offset) == kept
    assert led["timestamps"].dtype == np.int64 and led["patterns"].shape == (kept, 32)

    # block 1 lost frames 7 and 120: every later frame of the block is counted
    # one, then two, earlier; the next block starts from zero again
    assert list(blocks["first_pattern_index"]) == [0, 1598, 3198]
    assert index_offset[6] == 0 and index_offset[7] == -1 and index_offset[119] == -2
    assert index_offset[1598] == 0 and index_offset.min() == -2

    assert list(blocks["voltage"]) == [5.2, 6.0, 6.0]
    assert list(blocks["percentage"]) == ["8%", "25%", "8%"]
    assert list(blocks["pattern"]) == [0, 0, 1]
    assert list(blocks["handshake_num"]) == [0, 1, 2]
    np.testing.assert_allclose(led["timestamps"][0] / 1e6, synthetic.FIRST_BLOCK_S)


def test_blocks_without_voltage_are_refused(tmp_path):
    path = synthetic.write_recording(tmp_path, voltage=False)
    with pytest.raises(ValueError, match="does not know the voltage of 3 of 3"):
        load_nwb_stimulus(str(path))


# ------------------------------------------------------- the panels, with data

@pytest.mark.parametrize("panel", list(fig5_numbers.PANELS))
def test_panel_gives_its_reference_numbers(panel, tmp_path, monkeypatch):
    script, recid = fig5_numbers.PANELS[panel]
    if not _has(recid):
        pytest.skip(f"the NWB file of RecID {recid} is not in data/")
    if panel == "5F":
        pytest.importorskip("pyrave", reason="pyrave is not installed (see environment.yml)")
    monkeypatch.setenv("NEURODISCO_OUTPUTS", str(tmp_path))

    found = fig5_numbers.numbers_of(panel, fig5_numbers.run_panel(panel))

    written = list((tmp_path / "fig5").glob("*.svg"))
    assert len(written) == 1 and written[0].stat().st_size > 10_000
    reference = np.load(fig5_numbers.REFERENCE)
    expected = {name.split("/", 1)[1] for name in reference.files if name.startswith(f"{panel}/")}
    assert set(found) == expected
    for name, values in found.items():
        stored = reference[f"{panel}/{name}"]
        if values.dtype.kind in "US":
            assert values.tolist() == stored.tolist(), name
        else:
            np.testing.assert_allclose(values, stored, rtol=1e-9, atol=1e-9, err_msg=name)


def test_panel_5f_matches_the_stored_maps(tmp_path, monkeypatch):
    """The maps computed from the NWB file are the maps stored when the panel was made."""
    if not _has(875):
        pytest.skip("the NWB file of RecID 875 is not in data/")
    pytest.importorskip("pyrave", reason="pyrave is not installed (see environment.yml)")
    monkeypatch.setenv("NEURODISCO_OUTPUTS", str(tmp_path))
    maps = fig5_numbers.run_panel("5F")["maps"]
    stored = np.load(fig5_numbers.REPOSITORY / "reference" / "fig5"
                     / "sta_recid_875_dt0.01s_first60mins_fano.npz", allow_pickle=True)
    assert np.asarray(maps["Channel"]).tolist() == stored["Channel"].tolist()
    np.testing.assert_array_equal(maps["Lag"], stored["Lag"])
    np.testing.assert_array_equal(maps["Spike_count"], stored["Spike_count"])
    np.testing.assert_allclose(maps["STA"], stored["STA"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(maps["N_effective"], stored["N_effective"], rtol=1e-9)
