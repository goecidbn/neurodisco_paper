"""ndpaper: finding the NWB file of a recording and reading it."""

import h5py
import numpy as np
import pytest

import synthetic
from ndpaper import data, nwb


# ------------------------------------------------------------------ ndpaper.data

def test_nwb_file_is_found_by_its_recid(recording, tmp_path):
    assert data.nwb_of(synthetic.RECID) == recording
    assert data.nwb_of(synthetic.RECID, folder=tmp_path) == recording
    assert data.data_dir() == tmp_path


def test_a_recid_is_not_found_inside_a_longer_one(tmp_path):
    (tmp_path / "2025_RecID-8750_x.nwb").touch()
    with pytest.raises(FileNotFoundError, match="RecID-875 "):
        data.nwb_of(875, folder=tmp_path)
    (tmp_path / "2025_RecID-875_x.nwb").touch()
    assert data.nwb_of(875, folder=tmp_path).name == "2025_RecID-875_x.nwb"
    (tmp_path / "2025_RecID-875_y.nwb").touch()
    with pytest.raises(ValueError, match="2 NWB files of RecID-875"):
        data.nwb_of(875, folder=tmp_path)


def test_a_file_is_found_in_the_folders_dandi_makes(tmp_path):
    culture = tmp_path / "001234" / "sub-MEA45580-prep20250605"
    culture.mkdir(parents=True)
    path = culture / f"{culture.name}_ses-2025-06-30T16-24-58-RecID-875-45580-DIV25_image.nwb"
    path.touch()
    assert data.nwb_of(875, folder=tmp_path) == path
    (tmp_path / "2025_RecID-875_x.nwb").touch()
    with pytest.raises(ValueError, match="2 NWB files of RecID-875.*sub-MEA45580"):
        data.nwb_of(875, folder=tmp_path)


def test_a_recid_may_be_padded_with_zeros_in_the_name(tmp_path):
    for digits in ("001", "010", "1001"):
        (tmp_path / f"2026_RecID-{digits}_x.nwb").touch()
    for recid, digits in ((1, "001"), (10, "010"), (1001, "1001")):
        assert data.nwb_of(recid, folder=tmp_path).name == f"2026_RecID-{digits}_x.nwb"
    with pytest.raises(FileNotFoundError, match="RecID-100 "):
        data.nwb_of(100, folder=tmp_path)


def test_outputs_go_to_a_folder_that_is_made(recording, tmp_path):
    folder = data.output_dir("fig5", "numbers")
    assert folder == tmp_path / "outputs" / "fig5" / "numbers" and folder.is_dir()


def test_every_listed_recording_names_its_figures():
    listed = data.recordings()
    assert len({entry["recid"] for entry in listed}) == len(listed) >= 9
    for entry in listed:
        assert entry["figures"], entry
        assert set(entry) <= {"recid", "figures", "name", "sha256", "note"}


def test_the_listing_says_what_is_missing(recording, capsys):
    missing = data.main()
    printed = capsys.readouterr().out
    assert missing == len(data.recordings()) and "missing" in printed


def test_checksum_of_a_file(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(b"abc")
    assert data.sha256_of(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


# ------------------------------------------------------------------- ndpaper.nwb

def test_units_come_with_their_names_in_the_order_stored(recording):
    units = nwb.read_units(recording)
    assert list(units) == list(synthetic.FIELDS)
    for train in units.values():
        assert train.dtype == float and np.all(np.diff(train) >= 0) and len(train) > 100
    assert nwb.recording_end(recording) > max(train.max() for train in units.values())


def test_units_without_names_are_named_by_channel_or_id(tmp_path):
    path = tmp_path / "unnamed.nwb"
    with h5py.File(path, "w") as handle:
        units = handle.create_group("units")
        units.create_dataset("spike_times", data=[1.0, 2.0, 3.0])
        units.create_dataset("spike_times_index", data=[1, 3])
        units.create_dataset("id", data=[0, 1])
    assert list(nwb.read_units(path)) == ["unit_0", "unit_1"]
    assert nwb.recording_end(path) is None
    with h5py.File(path, "a") as handle:
        handle["units"].create_dataset("channel", data=[12, 12])
        handle["units"].create_dataset("cluster", data=[1, 2])
    units = nwb.read_units(path)
    assert list(units) == ["Channel_12_1", "Channel_12_2"]
    np.testing.assert_array_equal(units["Channel_12_2"], [2.0, 3.0])
    with h5py.File(path, "a") as handle:
        handle["units"].create_dataset("unit_name", data=["a", "a"], dtype=h5py.string_dtype())
    with pytest.raises(ValueError, match="not unique"):
        nwb.read_units(path)


def test_blocks_are_one_row_each_with_text_as_text(recording):
    blocks = nwb.read_blocks(recording)
    assert len(blocks) == len(synthetic.BLOCKS)
    assert list(blocks.columns[:2]) == ["start_time", "stop_time"] and "id" not in blocks
    assert list(blocks["kind"]) == ["poisson"] * 3
    assert list(blocks["pattern_label"]) == ["0", "0", "1"]
    assert list(blocks["voltage"]) == [5.2, 6.0, 6.0]
    assert list(blocks["n_frames"]) == [1600, 1600, 1600]
    np.testing.assert_allclose(blocks["stop_time"] - blocks["start_time"], 1600 * synthetic.FRAME_S)


def test_columns_a_file_lacks_are_filled(tmp_path):
    path = tmp_path / "bare.nwb"
    with h5py.File(path, "w") as handle:
        table = handle.create_group("intervals/stimulus_blocks")
        table.create_dataset("start_time", data=[1.0, 5.0])
        table.create_dataset("stop_time", data=[2.0, 6.0])
    blocks = nwb.read_blocks(path)
    assert blocks["voltage"].isna().all() and list(blocks["kind"]) == ["", ""]
    assert list(blocks["block"]) == [-1, -1] and list(blocks["n_frames"]) == [0, 0]


def test_frames_say_which_the_led_log_lost(recording):
    frames = nwb.read_frames(recording)
    assert frames["patterns"] is None
    assert len(frames["seconds"]) == len(frames["valid"]) == 4800
    assert np.flatnonzero(~frames["valid"]).tolist() == [7, 120, 3240]

    packed = nwb.read_frames(recording, patterns=True)["patterns"]
    assert packed.shape == (4800, 32) and packed.dtype == np.uint8
    with h5py.File(recording, "r") as handle:
        first = handle[nwb.FRAMES]["data"][0]
    # LED 0 is the lowest bit of byte 0
    np.testing.assert_array_equal(np.unpackbits(packed[0], bitorder="little").reshape(16, 16), first)


def test_a_file_without_stimulus_or_units_says_so(tmp_path):
    path = tmp_path / "empty.nwb"
    with h5py.File(path, "w"):
        pass
    with pytest.raises(ValueError, match="no units table"):
        nwb.read_units(path)
    with pytest.raises(ValueError, match="no stimulation blocks"):
        nwb.read_blocks(path)
    with pytest.raises(ValueError, match="no synced stimulus"):
        nwb.read_frames(path)
    assert nwb.session_id(path) == ""


def test_session_id_is_the_name_of_the_recording(recording):
    assert nwb.session_id(recording) == synthetic.NAME
