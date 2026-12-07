"""The composer places the panels of a figure into one SVG."""

import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ndpaper.compose import LAYOUTS, compose_svg  # noqa: E402

SVG = "{http://www.w3.org/2000/svg}"


def test_panels_nested_with_unique_ids_and_letters(tmp_path):
    folder = tmp_path / "fig4"
    folder.mkdir()
    for name in ("FigS8A", "FigS8B"):
        figure, ax = plt.subplots(figsize=(3, 2))
        ax.plot([0, 1], [0, 1])
        figure.suptitle(name)
        figure.savefig(folder / f"{name}.svg")
        plt.close(figure)

    root = ET.fromstring(compose_svg("FigS8", tmp_path))

    nested = root.findall(f"{SVG}svg")
    assert len(nested) == len(LAYOUTS["FigS8"]["parts"])
    ids = [element.get("id") for element in root.iter() if element.get("id")]
    assert len(ids) == len(set(ids))
    assert [text.text for text in root.findall(f"{SVG}text")] == ["a", "b"]
