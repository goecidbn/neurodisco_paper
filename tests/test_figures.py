"""Saving a panel in every format: ndpaper.figures."""

import matplotlib.image
import matplotlib.pyplot as plt

from ndpaper.figures import save_figure


def _figure():
    figure, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1], [0, 1])
    return figure


def test_every_format_is_written_next_to_the_others(tmp_path):
    figure = _figure()
    written = save_figure(figure, tmp_path / "fig5" / "STTC_dt0p02.svg", bbox_inches="tight")
    assert [path.name for path in written] == ["STTC_dt0p02.svg", "STTC_dt0p02.pdf",
                                               "STTC_dt0p02.png"]
    assert all(path.stat().st_size > 0 for path in written)
    plt.close(figure)


def test_a_name_without_suffix_keeps_its_dots(tmp_path):
    figure = _figure()
    written = save_figure(figure, tmp_path / "sta_dt0.01s", formats=("svg",))
    assert [path.name for path in written] == ["sta_dt0.01s.svg"]
    plt.close(figure)


def test_the_png_has_300_dpi_unless_a_resolution_is_given(tmp_path):
    figure = _figure()
    png, = save_figure(figure, tmp_path / "a.png", formats=("png",))
    assert matplotlib.image.imread(png).shape[:2] == (300, 600)
    png, = save_figure(figure, tmp_path / "b", formats=("png",), dpi=100)
    assert matplotlib.image.imread(png).shape[:2] == (100, 200)
    plt.close(figure)
