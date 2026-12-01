"""The numbers behind the panels of Fig. 5, taken from a panel script after it ran.

The panel scripts are scripts, not functions: they run from top to bottom and
leave their variables behind. ``run_panel`` runs one and ``numbers_of`` picks
what its panel shows. test_fig5.py holds these numbers against
reference/fig5/numbers.npz.

    python tests/fig5_numbers.py     writes that reference anew from the NWB files in data/

Write it anew only when a panel is meant to change, and say so in the commit.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
FOLDER = REPOSITORY / "fig5_frozen_noise"
REFERENCE = REPOSITORY / "reference" / "fig5" / "numbers.npz"

#: panel -> (script, RecID of its recording)
PANELS = {
    "5B": ("voltage_rasterplot_panel5B.py", 1216),
    "5C": ("voltage_boxplot_panel5C.py", 1216),
    "5D": ("sttc_heatmap_panel5D.py", 1216),
    "5E": ("rasterplots_firingrate_panel5E.py", 875),
    "5F": ("sta_panel5F.py", 875),
}


def run_panel(panel: str) -> dict:
    """Runs the script of a panel and returns the variables it leaves behind."""
    import matplotlib.pyplot as plt

    if str(FOLDER) not in sys.path:
        sys.path.insert(0, str(FOLDER))
    shown = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        return runpy.run_path(str(FOLDER / PANELS[panel][0]), run_name="__main__")
    finally:
        plt.show = shown
        plt.close("all")


def _spikes_per_period(spikes: np.ndarray, periods) -> np.ndarray:
    return np.array([int(((spikes >= start) & (spikes < end)).sum()) for start, end in periods])


def numbers_of(panel: str, left: dict) -> dict[str, np.ndarray]:
    """What a panel shows, as arrays, from the variables its script left."""
    spikes = left.get("all_spike_times_shifted")
    if panel == "5B":
        # the trials of every light power, and how many spikes of the unit fall into each
        unit = left["channel_selection"]
        found = {}
        for label, periods in left["time_periods_per_condition"].items():
            found[f"periods_{label}"] = np.asarray(periods, dtype=float)
            found[f"spikes_{label}"] = _spikes_per_period(spikes[unit], periods)
        return found
    if panel == "5C":
        # average STTC of every unit at every voltage (the dots of the box plot)
        dt = left["dt_values"][0]
        voltages, units = left["voltages_ordered"], left["all_channels"]
        values = np.full((len(units), len(voltages)), np.nan)
        for row, unit in enumerate(units):
            for column, voltage in enumerate(voltages):
                per_pattern = list(left["results_per_unit"][dt][unit][voltage].values())
                if per_pattern:
                    values[row, column] = np.nanmean(per_pattern) if not np.all(np.isnan(per_pattern)) else np.nan
        return {"voltages": np.asarray(voltages, dtype=float), "units": np.asarray(units),
                "average_sttc": values}
    if panel == "5D":
        # the matrix of the heat map
        return {"sttc_matrix": np.asarray(left["sttc_matrix_bypattern"], dtype=float)}
    if panel == "5E":
        # the trials shown, and how many spikes of every unit fall into each
        found = {"periods": np.asarray(left["time_periods"], dtype=float)}
        for unit in left["selected_channels"]:
            found[f"spikes_{unit}"] = _spikes_per_period(spikes[unit], left["time_periods"])
        return found
    if panel == "5F":
        # the z maps of the three units at the lag shown
        maps = left["maps"]
        channels, lags = np.asarray(maps["Channel"], dtype=str), np.asarray(maps["Lag"]).astype(int)
        found = {}
        for unit in left["selected_channels"]:
            index = np.flatnonzero((channels == unit) & (lags == -1))[0]
            found[f"z_{unit}"] = np.asarray(maps["STA"][index], dtype=float)
            found[f"n_{unit}"] = np.array([maps["Spike_count"][index], maps["N_effective"][index]], dtype=float)
        return found
    raise KeyError(panel)


def write_reference() -> None:
    import matplotlib

    matplotlib.use("Agg")
    stored = {}
    for panel in PANELS:
        for name, values in numbers_of(panel, run_panel(panel)).items():
            stored[f"{panel}/{name}"] = values
        print("panel", panel, "done")
    np.savez_compressed(REFERENCE, **stored)
    print("wrote", REFERENCE, f"({REFERENCE.stat().st_size / 1e3:.0f} kB, {len(stored)} arrays)")


if __name__ == "__main__":
    write_reference()
