"""Make the figures: run the scripts and notebooks of the figure folders.

    python make_figures.py                 every figure whose recordings are in data/
    python make_figures.py fig5            only Fig. 5
    python make_figures.py fig2_fig3 fig4

Figures and tables go to outputs/<figure>/ (NEURODISCO_OUTPUTS names another
folder), every panel as SVG and PDF for the layout and as PNG (ndpaper.figures).
A notebook is run as it stands and its copy with the results is written there
as well; the notebooks of the repository are not changed.
A figure whose recordings are missing is left out and named at the end.
At the end the panels of Fig. 4, 5 and S8 are put together with their
drawings, as in the paper (ndpaper.compose), in outputs/figures/; Fig. 2 and 3
are already one figure each.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from ndpaper.data import REPOSITORY, nwb_of, output_dir

#: figure -> (script or notebook, recordings it reads)
STEPS = {
    "fig2_fig3": [
        ("fig2_fig3_bursts/firing_rate_overview.ipynb", (873,)),
        ("fig2_fig3_bursts/burst_correlation_pipeline.ipynb", (873,)),
    ],
    "fig4": [
        ("fig4_receptive_fields/Methods_Paper.ipynb", (1108, 1112, 1113, 1114, 1033, 1019)),
    ],
    "fig5": [
        ("fig5_frozen_noise/voltage_rasterplot_panel5B.py", (1216,)),
        ("fig5_frozen_noise/voltage_boxplot_panel5C.py", (1216,)),
        ("fig5_frozen_noise/sttc_heatmap_panel5D.py", (1216,)),
        ("fig5_frozen_noise/rasterplots_firingrate_panel5E.py", (875,)),
        ("fig5_frozen_noise/sta_panel5F.py", (875,)),
    ],
}


def missing(recids) -> list[int]:
    absent = []
    for recid in recids:
        try:
            nwb_of(recid)
        except FileNotFoundError:
            absent.append(recid)
    return absent


def run_notebook(path: Path, folder: Path) -> None:
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    client.execute()
    nbformat.write(notebook, folder / path.name)


def run_script(path: Path) -> None:
    subprocess.run([sys.executable, str(path)], check=True, cwd=path.parent,
                   env={**os.environ, "MPLBACKEND": "Agg"})


def main(chosen) -> int:
    unknown = [name for name in chosen if name not in STEPS]
    if unknown:
        print(f"Unknown: {', '.join(unknown)}. There are: {', '.join(STEPS)}")
        return 2
    skipped = []
    for figure in chosen or STEPS:
        folder = output_dir(figure)
        for relative, recids in STEPS[figure]:
            absent = missing(recids)
            if absent:
                skipped.append((relative, absent))
                continue
            path, start = REPOSITORY / relative, time.time()
            print(f"{relative} ...", flush=True)
            if path.suffix == ".ipynb":
                run_notebook(path, folder)
            else:
                run_script(path)
            print(f"    done in {time.time() - start:.0f} s, see {folder}", flush=True)
    for relative, absent in skipped:
        print(f"left out: {relative} (no NWB file of "
              f"{', '.join(f'RecID-{recid}' for recid in absent)} in data/)")

    from ndpaper.compose import LAYOUTS, compose
    ran = set(chosen or STEPS)
    for name, layout in LAYOUTS.items():
        folders = {part["panel"].split("/")[0] for part in layout["parts"] if "panel" in part}
        if folders <= ran:
            try:
                written = compose(name)
                print(f"{name}: {', '.join(path.name for path in written)} in {written[0].parent}")
            except FileNotFoundError as error:
                print(f"left out: {name} ({error})")
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
