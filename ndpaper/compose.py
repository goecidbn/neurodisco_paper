"""Put the panels of a figure and its drawings together, as in the paper.

    python -m ndpaper.compose            every figure whose panels are in outputs/
    python -m ndpaper.compose Fig4 Fig5

The data panels are the SVG files make_figures.py writes. The drawings
(schemes, the HD-ND panels of Fig. 4) are images in figure_assets/, cut from
the figures of preprint version 2. Every part goes into a box of the figure;
a panel can be cropped first, for example to leave out its title. The figure
is written to outputs/figures/ as SVG and, with cairosvg installed, as PDF and
PNG.

Fig. 2 and 3 are drawn as one figure by their notebooks and are not composed
here.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.util
import re
import sys
from pathlib import Path

from ndpaper.data import REPOSITORY, output_dir
from ndpaper.figures import FORMATS, PNG_DPI

ASSETS = REPOSITORY / "figure_assets"
PT_PER_MM = 72 / 25.4
LETTER_PT = 9

#: Boxes are pixels of the figure in preprint version 2, scaled to the width
#: in ``reference``: (x0, y0, x1, y1) from the top left. A panel is cropped to
#: ``crop`` (fractions of its own width and height) and keeps its aspect
#: ratio inside its box, at the top left.
LAYOUTS: dict[str, dict] = {
    "Fig4": {
        "width_mm": 180, "reference": (1500, 1010),
        "parts": [
            {"panel": "fig4/Fig4A.svg", "crop": (0, 0.065, 1, 1),
             "box": (22, 8, 878, 418), "letter": ("a", 8, 22)},
            {"panel": "fig4/Fig4E.svg", "crop": (0, 0.055, 1, 1),
             "box": (982, 8, 1500, 410), "letter": ("e", 968, 22)},
            {"image": "fig4_b.png", "box": (0, 425, 413, 1010)},
            {"image": "fig4_cd.png", "box": (415, 425, 958, 1010)},
            {"image": "fig4_fg.png", "box": (960, 420, 1500, 1010)},
        ],
    },
    "Fig5": {
        "width_mm": 180, "reference": (1500, 1200),
        "parts": [
            {"image": "fig5_a.png", "box": (0, 0, 738, 592)},
            {"panel": "fig5/Colored_Rasterplot_*.svg",
             "box": (768, 14, 1168, 612), "letter": ("b", 752, 22)},
            {"panel": "fig5/STTC-Boxplot-*.svg",
             "box": (1196, 14, 1500, 612), "letter": ("c", 1180, 22)},
            {"panel": "fig5/STTC-Heatmap-*.svg",
             "box": (22, 632, 548, 1200), "letter": ("d", 8, 640)},
            {"panel": "fig5/Rasterplot_RecID-*.svg",
             "box": (578, 632, 1250, 1200), "letter": ("e", 562, 640)},
            {"panel": "fig5/STA-*.svg",
             "box": (1276, 632, 1500, 1200), "letter": ("f", 1260, 640)},
        ],
    },
    # a: both neurons in one row; b: two rows, with the colour bar of both
    "FigS8": {
        "width_mm": 180, "reference": (1500, 740),
        "parts": [
            {"panel": "fig4/FigS8A.svg", "crop": (0, 0.12, 1, 1),
             "box": (22, 10, 1500, 285), "letter": ("a", 8, 24)},
            {"panel": "fig4/FigS8B.svg", "crop": (0, 0.085, 1, 1),
             "box": (22, 300, 1500, 740), "letter": ("b", 8, 314)},
        ],
    },
}


def _inner(svg_text: str, prefix: str) -> tuple[list[float], str]:
    """viewBox and content of an SVG file, its ids made unique with ``prefix``."""
    head = re.search(r"<svg\b[^>]*>", svg_text)
    view = [float(v) for v in re.search(r'viewBox="([^"]+)"', head.group(0)).group(1).split()]
    body = svg_text[head.end():svg_text.rindex("</svg>")]
    body = re.sub(r"<metadata>.*?</metadata>", "", body, flags=re.S)
    ids = set(re.findall(r'\bid="([^"]+)"', body))
    body = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{prefix}{m.group(1)}"', body)
    body = re.sub(r"url\(#([^)]+)\)",
                  lambda m: f"url(#{prefix}{m.group(1)})" if m.group(1) in ids else m.group(0),
                  body)
    body = re.sub(r'((?:xlink:)?href)="#([^"]+)"',
                  lambda m: f'{m.group(1)}="#{prefix}{m.group(2)}"' if m.group(2) in ids
                  else m.group(0), body)
    return view, body


def _one(folder: Path, pattern: str) -> Path:
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"{len(found)} files match {folder / pattern}")
    return found[0]


def compose_svg(name: str, panels: Path | None = None) -> str:
    """The SVG text of figure ``name``, from the panels in ``panels``."""
    layout = LAYOUTS[name]
    panels = Path(panels) if panels is not None else output_dir()
    ref_w, ref_h = layout["reference"]
    width = layout["width_mm"] * PT_PER_MM
    height = width * ref_h / ref_w
    scale = width / ref_w

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           f'version="1.1" width="{width:.3f}pt" height="{height:.3f}pt" '
           f'viewBox="0 0 {width:.3f} {height:.3f}">',
           f'<rect width="{width:.3f}" height="{height:.3f}" fill="white"/>']
    for number, part in enumerate(layout["parts"]):
        x0, y0, x1, y1 = (v * scale for v in part["box"])
        frame = (f'x="{x0:.3f}" y="{y0:.3f}" width="{x1 - x0:.3f}" height="{y1 - y0:.3f}" '
                 f'preserveAspectRatio="xMinYMin meet"')
        if "image" in part:
            data = base64.b64encode((ASSETS / part["image"]).read_bytes()).decode("ascii")
            out.append(f'<image {frame} xlink:href="data:image/png;base64,{data}"/>')
        else:
            view, body = _inner(_one(panels, part["panel"]).read_text(encoding="utf-8"),
                                f"p{number}_")
            cx0, cy0, cx1, cy1 = part.get("crop", (0, 0, 1, 1))
            vx, vy, vw, vh = view
            box = (vx + cx0 * vw, vy + cy0 * vh, (cx1 - cx0) * vw, (cy1 - cy0) * vh)
            out.append(f'<svg {frame} viewBox="{" ".join(f"{v:.3f}" for v in box)}" '
                       f'overflow="hidden">{body}</svg>')
        if "letter" in part:
            letter, lx, ly = part["letter"]
            out.append(f'<text x="{lx * scale:.3f}" y="{ly * scale:.3f}" '
                       f'font-family="Arial, Helvetica, sans-serif" font-weight="bold" '
                       f'font-size="{LETTER_PT}">{letter}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _cairosvg():
    """cairosvg, with the cairo library of Homebrew found on macOS.

    cairocffi asks ctypes.util.find_library for cairo, which does not look in
    /opt/homebrew/lib; for the import it is told where Homebrew keeps it.
    """
    if sys.platform != "darwin":
        import cairosvg
        return cairosvg
    original = ctypes.util.find_library

    def find_library(name):
        found = original(name)
        if found is None and name in ("cairo", "cairo-2"):
            for folder in ("/opt/homebrew/lib", "/usr/local/lib"):
                library = Path(folder) / "libcairo.2.dylib"
                if library.exists():
                    return str(library)
        return found

    ctypes.util.find_library = find_library
    try:
        import cairosvg
    finally:
        ctypes.util.find_library = original
    return cairosvg


def compose(name: str, panels: Path | None = None, folder: Path | None = None,
            formats=FORMATS, dpi: int = PNG_DPI) -> list[Path]:
    """Write figure ``name`` as SVG and, with cairosvg, as PDF and PNG."""
    folder = Path(folder) if folder is not None else output_dir("figures")
    folder.mkdir(parents=True, exist_ok=True)
    svg = folder / f"{name}.svg"
    svg.write_text(compose_svg(name, panels), encoding="utf-8")
    written = [svg]
    others = [f for f in formats if f != "svg"]
    if not others:
        return written
    try:
        cairosvg = _cairosvg()
    except (ImportError, OSError) as error:
        print(f"{name}: SVG only, PDF and PNG need cairosvg ({error})")
        return written
    width_in = LAYOUTS[name]["width_mm"] / 25.4
    if "pdf" in others:
        cairosvg.svg2pdf(url=str(svg), write_to=str(folder / f"{name}.pdf"))
        written.append(folder / f"{name}.pdf")
    if "png" in others:
        cairosvg.svg2png(url=str(svg), write_to=str(folder / f"{name}.png"),
                         output_width=round(width_in * dpi), background_color="white")
        written.append(folder / f"{name}.png")
    return written


def main(argv=None) -> int:
    names = list(argv if argv is not None else sys.argv[1:]) or list(LAYOUTS)
    for name in names:
        try:
            for path in compose(name):
                print(path)
        except FileNotFoundError as error:
            print(f"{name} left out: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
