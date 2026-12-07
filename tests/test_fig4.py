"""Fig. 4 and S8: the receptive field code on a recording whose fields are known.

The recordings of the paper are not needed here. The synthetic recording has
two units that answer the light of a patch of LEDs and one that does not; the
numbers and the panels have to say so.
"""

import numpy as np
import pytest

import synthetic

import paper_figures
import paper_numbers

PLANTED = {unit: centre for unit, centre in synthetic.FIELDS.items() if centre is not None}


def test_the_recording_is_read_from_its_nwb_file(recording):
    export = paper_numbers.export_of(synthetic.RECID)
    assert list(export.attrs["units"]) == sorted(synthetic.FIELDS)
    assert export.attrs["n_blocks"] == len(synthetic.BLOCKS)
    assert export.attrs["n_filled_frames"] == 3
    assert paper_numbers.export_of(synthetic.RECID) is export       # read once


def test_fields_are_found_where_they_were_planted(recording):
    found = paper_numbers.fields_and_clusters(synthetic.RECID)
    table = found["table"].set_index("unit")
    sta = found["sta"]
    for unit, centre in PLANTED.items():
        assert table.loc[unit, "field_threshold"] and table.loc[unit, "extent"] == 9
        assert table.loc[unit, "n_clusters"] == 1
        z = sta.z[sta.unit(unit), :, :, sta.lag_index(-1)]
        assert np.unravel_index(np.argmax(z), z.shape) == centre
        assert z[centre] > 8
    silent = next(unit for unit, centre in synthetic.FIELDS.items() if centre is None)
    assert not table.loc[silent, "field_threshold"] and table.loc[silent, "extent"] == 0


def test_the_setting_takes_the_first_poisson_block(recording):
    setting = paper_numbers.normalised(dict(paper_numbers.SETTING))
    assert setting["which"] == "first" and setting["lags"] == (-10, 5)
    export = paper_numbers.export_of(synthetic.RECID)
    selection = paper_numbers.select(export, "poisson", "first")
    assert selection.n_frames == synthetic.BLOCKS[0][0]
    everything = paper_numbers.select(export, "all")
    assert everything.n_frames == sum(block[0] for block in synthetic.BLOCKS)
    with pytest.raises(ValueError, match="Nothing is left"):
        paper_numbers.select(export, "poisson", "first", skip_s=1e6)
    assert paper_numbers.normalised({"which": "1,3"})["which"] == [1, 3]
    assert paper_numbers.normalised({"which": ""})["which"] is None


def test_the_maps_are_calibrated(recording):
    """Where there is no field, z values have to scatter with a standard deviation of 1."""
    calibration = paper_numbers.calibration(synthetic.RECID, n_units=3)
    assert 0.9 < calibration["sd"] < 1.1


def test_panel_4a_draws_the_two_strongest_fields(recording):
    figure, rows = paper_figures.panel_4a(synthetic.RECID)
    assert {row["unit"] for row in rows} == set(PLANTED)
    for row in rows:
        assert row["peak_z"] > 8 and -30 < row["peak_ms"] <= 0
    assert len(figure.axes) >= 10          # two units, five lags


def test_s8a_and_s8b_share_one_colour_scale():
    """The tiles of both panels take the scale of the strongest, and the bar follows."""
    import matplotlib.pyplot as plt

    weak, achse = plt.subplots()
    achse.imshow(np.array([[0.5, 0.0], [0.0, -0.2]]), vmin=-0.5, vmax=0.5)
    strong, axes = plt.subplots(1, 2)
    for nummer, achse in enumerate(axes):
        picture = achse.imshow(np.array([[-3.0, 0.0], [0.0, 1.0 + nummer]]),
                               vmin=-2, vmax=2)
    bar = strong.colorbar(picture, ax=list(axes))

    assert paper_figures.share_scale(weak, strong) == 3
    tiles = [image for figure in (weak, strong) for achse in figure.axes
             for image in achse.images]
    assert len(tiles) == 3
    assert all(image.get_clim() == (-3, 3) for image in tiles)
    assert (bar.norm.vmin, bar.norm.vmax) == (-3, 3)
    plt.close(weak)
    plt.close(strong)
