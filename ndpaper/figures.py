"""Saving a panel: SVG and PDF for the layout of the paper, PNG to look at.

    from ndpaper.figures import save_figure

    save_figure(figure, output_dir("fig5") / "STA-875_fano.svg")

writes ``STA-875_fano.svg``, ``.pdf`` and ``.png`` next to each other.
"""

from pathlib import Path

FORMATS = ("svg", "pdf", "png")
#: resolution of the PNG when the caller gives none
PNG_DPI = 300


def save_figure(figure, path, formats=FORMATS, dpi=None, **kwargs) -> list[Path]:
    """Save one figure in every format of ``formats``.

    Args:
        figure: the matplotlib figure.
        path: file name, with or without one of the suffixes of ``formats``;
            the suffix is replaced by each format in turn.
        formats: suffixes to write.
        dpi: resolution of the PNG and of rasterised parts of SVG and PDF.
            None leaves SVG and PDF as matplotlib makes them and gives the
            PNG ``PNG_DPI``.
        kwargs: passed on to ``Figure.savefig``, e.g. ``bbox_inches="tight"``.

    Returns:
        The files written.
    """
    path = Path(path)
    stem = path.with_suffix("") if path.suffix.lstrip(".").lower() in formats else path
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in formats:
        target = stem.with_name(f"{stem.name}.{suffix}")
        resolution = dpi if dpi is not None else (PNG_DPI if suffix == "png" else None)
        options = {**kwargs, **({"dpi": resolution} if resolution is not None else {})}
        figure.savefig(target, **options)
        written.append(target)
    return written
