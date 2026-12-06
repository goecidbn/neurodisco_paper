"""Tests of the burstcorr package.

Fast tests use small synthetic data. Tests of the recording of the paper
(RecID 873, about 30 s) are skipped when its NWB file is not in ``data/``.
The complete latency-rank analysis takes several minutes and runs only when
the environment variable ``RUN_SLOW_TESTS=1`` is set.

Run from the root of the repository with ``python -m pytest``.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau, spearmanr

from ndpaper.data import REPOSITORY, nwb_of

from burstcorr.burst_stats import summarize_pop_mfr_by_condition
from burstcorr.config import CONDITION_ORDER, AnalysisConfig
from burstcorr.detection import (
    merge_bursts_by_quiet_gap,
    run_burst_detection_over_intervals,
)
from burstcorr.io import (
    load_spike_times,
    load_stimulus_table,
    stimulus_table_from_blocks,
)
from burstcorr.rates import relative_firing_rate_matrix
from burstcorr.similarity import rank_similarity
from burstcorr.stimuli import (
    ExampleEvent,
    first_stimulation_onset,
    prepare_stimulus_table,
    select_windows,
    spontaneous_example,
    stimulation_example,
)

#: The interval table the analysis of the paper was run with. It is kept as a
#: reference: the stimulation blocks of the NWB file have to give the same.
EXAMPLE_CSV = REPOSITORY / "reference" / "fig2_fig3" / "RecID-873_stimulus_intervals.csv"
try:
    EXAMPLE_NWB = nwb_of(873)
except FileNotFoundError:
    EXAMPLE_NWB = None
needs_example = pytest.mark.skipif(
    EXAMPLE_NWB is None, reason="the NWB file of RecID 873 is not in data/"
)


def _stimulus_table() -> pd.DataFrame:
    """Two 100 s spontaneous intervals, one stimulation, one spontaneous."""
    return pd.DataFrame(
        {
            "start": [0.0, 100.0, 200.0, 300.0],
            "end": [100.0, 200.0, 300.0, 400.0],
            "pattern": ["spont", "spont", "0.08", "spont"],
            "voltage": [np.nan, np.nan, 6.0, np.nan],
        }
    )


def _regular_spikes(rate_hz: float, start: float, end: float) -> np.ndarray:
    """Evenly spaced spikes at ``rate_hz`` in ``[start, end)``."""
    return np.arange(start, end, 1.0 / rate_hz) + 0.5 / rate_hz


# --------------------------------------------------------------- config / io
def test_merge_gap_is_converted_to_bins():
    assert AnalysisConfig().min_quiet_bins == 100
    assert AnalysisConfig(min_quiet_gap_s=0.3).min_quiet_bins == 30
    with pytest.raises(ValueError, match="multiple"):
        AnalysisConfig(min_quiet_gap_s=0.305)


def test_load_spike_times_rejects_negative_times(tmp_path):
    good, bad = tmp_path / "good.h5", tmp_path / "bad.h5"
    with h5py.File(good, "w") as handle:
        handle["unit_a"] = np.array([0.5, 1.0])
    with h5py.File(bad, "w") as handle:
        handle["unit_a"] = np.array([0.5, -1.0])
    np.testing.assert_array_equal(load_spike_times(good)["unit_a"], [0.5, 1.0])
    with pytest.raises(ValueError, match="negative"):
        load_spike_times(bad)


def _write_nwb_units(path, trains, names=True):
    """Write the units table of an NWB file the way pynwb lays it out: all
    spike times in one array and the end of each unit's train."""
    with h5py.File(path, "w") as handle:
        units = handle.create_group("units")
        units["spike_times"] = np.concatenate(list(trains.values()))
        units["spike_times_index"] = np.cumsum(
            [len(times) for times in trains.values()]
        ).astype(np.uint16)
        units["id"] = np.arange(len(trains))
        if names:
            units.create_dataset(
                "unit_name", data=list(trains), dtype=h5py.string_dtype()
            )


def test_load_spike_times_reads_nwb_like_the_spike_h5(tmp_path):
    trains = {
        "Channel_12_2": np.array([0.5, 1.0, 64796.8]),
        "Channel_14_1": np.array([2.25]),
        "Channel_22_1": np.array([0.1, 0.2]),
    }
    spike_h5, nwb = tmp_path / "rec_spikesonly.h5", tmp_path / "rec.nwb"
    with h5py.File(spike_h5, "w") as handle:
        for unit, times in trains.items():
            handle[unit] = times
    _write_nwb_units(nwb, trains)

    from_h5, from_nwb = load_spike_times(spike_h5), load_spike_times(nwb)
    assert list(from_nwb) == list(from_h5) == list(trains)
    for unit in trains:
        np.testing.assert_array_equal(from_nwb[unit], from_h5[unit])
        assert from_nwb[unit].dtype == float


def test_load_spike_times_nwb_without_names_and_with_negative_times(tmp_path):
    unnamed = tmp_path / "unnamed.nwb"
    _write_nwb_units(unnamed, {"a": np.array([1.0]), "b": np.array([2.0, 3.0])}, names=False)
    assert list(load_spike_times(unnamed)) == ["unit_0", "unit_1"]

    wrapped = tmp_path / "wrapped.nwb"
    _write_nwb_units(wrapped, {"Channel_12_2": np.array([0.5, -1.0])})
    with pytest.raises(ValueError, match="negative"):
        load_spike_times(wrapped)

    empty = tmp_path / "empty.nwb"
    with h5py.File(empty, "w") as handle:
        handle.create_group("general")
    with pytest.raises(ValueError, match="no units table"):
        load_spike_times(empty)


# --------------------------------------------------------------- detection
def test_quiet_gap_merge_threshold():
    mask = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], dtype=bool)
    # Gap of 3 bins is filled with min_quiet_bins=4, gap of 4 bins is kept.
    merged = merge_bursts_by_quiet_gap(mask, min_quiet_bins=4)
    np.testing.assert_array_equal(
        merged, [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    )
    # Leading/trailing quiet runs are never filled; 0 or 1 disables merging.
    np.testing.assert_array_equal(merge_bursts_by_quiet_gap(mask, min_quiet_bins=1), mask)


def test_detection_applies_the_configured_merge_gap():
    # Two population bursts (5 synchronous units) separated by 0.5 s.
    rng = np.random.default_rng(1)
    spikes = {}
    for unit in range(5):
        burst_1 = 10.0 + np.arange(6) * 0.005
        burst_2 = 10.6 + np.arange(6) * 0.005
        background = np.sort(rng.uniform(0, 20, 20))
        spikes[f"u{unit}"] = np.sort(np.r_[burst_1, burst_2, background])
    intervals = pd.DataFrame({"start": [0.0], "end": [20.0], "wid": [0]})

    def n_bursts(gap_s: float) -> int:
        config = AnalysisConfig(min_quiet_gap_s=gap_s)
        result = run_burst_detection_over_intervals(
            intervals, spikes, config.burst_detect_bin_s,
            min_quiet_bins=config.min_quiet_bins,
        )[0]
        mask = result["burst_mask"].astype(int)
        return int(np.sum(np.diff(np.r_[0, mask]) == 1))

    assert n_bursts(1.0) == 1
    assert n_bursts(0.3) == 2


# --------------------------------------------------------------- reference
def test_reference_uses_first_spontaneous_interval():
    from burstcorr.pipeline import select_reference_intervals
    from burstcorr.stimuli import select_spontaneous_windows

    spontaneous = select_spontaneous_windows(_stimulus_table())
    first = select_reference_intervals(spontaneous, 1)
    assert list(first["original_start"]) == [0.0]
    assert list(select_reference_intervals(spontaneous, 2)["original_start"]) == [0.0, 100.0]
    # The third spontaneous interval follows the stimulation and is rejected.
    with pytest.raises(ValueError, match="before the first stimulation"):
        select_reference_intervals(spontaneous, 3)


# --------------------------------------------------------------- similarity
def test_rank_similarity_matches_scipy_on_overlap():
    rng = np.random.default_rng(0)
    x = rng.permutation(20).astype(float)
    y = rng.permutation(20).astype(float)
    x[[1, 5]] = np.nan
    y[[5, 9]] = np.nan
    shared = np.isfinite(x) & np.isfinite(y)
    assert rank_similarity(x, y, min_overlap=10, metric="kendall") == pytest.approx(
        kendalltau(x[shared], y[shared]).statistic
    )
    assert rank_similarity(x, y, min_overlap=10, metric="spearman") == pytest.approx(
        spearmanr(x[shared], y[shared]).statistic
    )
    assert np.isnan(rank_similarity(x, y, min_overlap=18, metric="kendall"))


def test_latency_order_puts_silent_units_last():
    from burstcorr.ranks import first_spike_latencies, latency_order

    spikes = [np.array([1.05, 1.2]), np.array([0.5]), np.array([1.01]), np.array([1.03])]
    latencies = first_spike_latencies(spikes, 1.0, 1.1)
    np.testing.assert_allclose(latencies[[0, 2, 3]], [0.05, 0.01, 0.03])
    assert np.isinf(latencies[1])
    assert list(latency_order(latencies)) == [2, 3, 0, 1]


# --------------------------------------------------------------- stimuli / rates
def test_first_stimulation_onset():
    assert first_stimulation_onset(_stimulus_table()) == 200.0


def test_relative_rates_use_pre_stimulation_baseline():
    # Unit a: 2 Hz before stimulation, 4 Hz afterwards -> relative rate 2.
    spikes = {
        "a": np.r_[_regular_spikes(2, 0, 200), _regular_spikes(4, 200, 400)],
        "b": _regular_spikes(1, 0, 400),
    }
    matrix, info = relative_firing_rate_matrix(
        spikes, _stimulus_table(), n_splits=2, row_order_seed=None
    )
    assert list(matrix.index) == ["a", "b"]
    assert matrix.shape == (2, 8)
    np.testing.assert_allclose(matrix.loc["a"].to_numpy(), [1, 1, 1, 1, 2, 2, 2, 2])
    np.testing.assert_allclose(matrix.loc["b"].to_numpy(), 1.0)
    assert info.set_index("unit").loc["a", "n_baseline_windows"] == 4


def test_relative_rates_exclusions_are_reported():
    spikes = {
        "active": _regular_spikes(2, 0, 400),
        "silent_baseline": _regular_spikes(2, 250, 400),
        "removed": _regular_spikes(2, 0, 400),
    }
    matrix, info = relative_firing_rate_matrix(
        spikes, _stimulus_table(), exclude_units=["removed"], row_order_seed=None
    )
    assert list(matrix.index) == ["active"]
    reasons = info.set_index("unit")["exclusion_reason"]
    assert reasons["silent_baseline"] == "no baseline spikes"
    assert reasons["removed"] == "excluded by user"
    with pytest.raises(ValueError, match="unknown units"):
        relative_firing_rate_matrix(spikes, _stimulus_table(), exclude_units=["typo"])


def test_stimulation_example_selects_presentation():
    table = pd.DataFrame(
        {
            "start": [0.0, 10.0, 20.0, 30.0],
            "end": [10.0, 20.0, 30.0, 40.0],
            "pattern": ["0.08", "spont", "0.08", "0.25"],
            "voltage": [6.0, np.nan, 6.0, 6.0],
        }
    )
    assert stimulation_example(table, "0.08", 6.0, 1) == ExampleEvent(
        "0.08_6.0", 20.0, (20.0, 30.0)
    )
    with pytest.raises(IndexError):
        stimulation_example(table, "0.25", 6.0, 1)


def test_pop_mfr_summary_order_and_values():
    table = pd.DataFrame(
        {"condition": ["b", "a", "a", "c"], "pop_mfr": [3.0, 1.0, 2.0, 5.0]}
    )
    summary = summarize_pop_mfr_by_condition(table, condition_order=["a", "b"])
    assert list(summary["condition"]) == ["a", "b", "c"]
    np.testing.assert_allclose(summary["mean"], [1.5, 3.0, 5.0])
    np.testing.assert_allclose(summary.loc[0, "std"], np.std([1.0, 2.0], ddof=1))
    assert list(summary["count"]) == [2, 1, 1]


def test_overview_figure_builds_from_synthetic_data():
    from burstcorr.plot_firing_rate import plot_firing_rate_overview

    rng = np.random.default_rng(0)
    spikes = {f"u{i}": np.sort(rng.uniform(0, 400, 400)) for i in range(5)}
    matrix, _ = relative_firing_rate_matrix(spikes, _stimulus_table())
    burst_statistics = pd.DataFrame(
        {
            "condition": ["spont_nan", "0.08_6.0", "spont_nan"],
            "time_h": [0.01, 0.07, 0.1],
            "pop_mfr": [1.0, 2.0, 1.5],
            "n_bursts_per_min": [3.0, 4.0, 3.5],
            "avg_units_participating": [4.0, 3.0, 4.0],
            "frac_spikes_in_bursts": [0.9, 0.5, 0.8],
        }
    )
    time_h = np.arange(0, 400) / 3600
    stimulation = stimulation_example(_stimulus_table(), "0.08", 6.0, 0)
    figure, axes = plot_firing_rate_overview(
        relative_rates=matrix,
        burst_statistics=burst_statistics,
        pop_rate_time_h=time_h,
        pop_rate_hz=rng.uniform(0, 5, time_h.size),
        spikes_by_unit=spikes,
        examples=[spontaneous_example(50.0), stimulation, stimulation],
        recording_duration_h=400 / 3600,
        rate_window_s=100,
        rate_pre_s=20,
    )
    assert len(axes["rate"]) == len(axes["raster_s"]) == len(axes["raster_ms"]) == 3
    plt.close(figure)


# --------------------------------------------------------------- example data
@needs_example
def test_example_data_burst_statistics():
    from burstcorr.pipeline import compute_burst_statistics

    stim_times = load_stimulus_table(EXAMPLE_NWB)
    spikes = load_spike_times(EXAMPLE_NWB)
    statistics = compute_burst_statistics(stim_times, spikes)
    assert len(statistics) == 236
    assert int(statistics["n_bursts"].sum()) == 3326

    table = summarize_pop_mfr_by_condition(statistics, condition_order=CONDITION_ORDER)
    assert list(table["condition"]) == list(CONDITION_ORDER)
    assert list(table["count"]) == [140, 16, 16, 16, 16, 16, 16]
    np.testing.assert_allclose(
        table["mean"],
        [1.3231221911899518, 1.306953125, 1.3646354166666668,
         1.5755468750000001, 1.1849218750000001, 1.1332638888888888,
         1.2527256944444445],
        rtol=0, atol=1e-12,
    )


@needs_example
@pytest.mark.skipif(
    os.environ.get("RUN_SLOW_TESTS") != "1",
    reason="set RUN_SLOW_TESTS=1 to run the full analysis (several minutes)",
)
def test_example_data_full_analysis():
    from burstcorr.pipeline import analyze_recording, compute_burst_statistics

    stim_times = load_stimulus_table(EXAMPLE_NWB)
    spikes = load_spike_times(EXAMPLE_NWB)
    result = analyze_recording(stim_times, spikes)
    assert len(result["burst_table"]) == 3326
    assert int(result["burst_table"]["is_reference"].sum()) == 18
    # with min_overlap = 5, the default of AnalysisConfig and the value the
    # legend of Fig. 3h states; min_overlap = 10 gives 1_951_978 pairs
    assert len(result["pairwise_table"]) == 1_969_730
    assert len(result["first_burst_table"]) == 91
    pd.testing.assert_frame_equal(
        compute_burst_statistics(stim_times, spikes),
        result["burst_statistics_table"],
        check_exact=True,
    )


def _write_nwb_stimulus_blocks(path, blocks, recording_end_s=None):
    """Write the stimulation blocks of an NWB file the way the MEA X export
    lays them out: one dataset per column, text as variable-length strings."""
    with h5py.File(path, "a") as handle:
        group = handle.create_group("intervals/stimulus_blocks")
        for name, values in blocks.items():
            if isinstance(values[0], str):
                group.create_dataset(name, data=list(values), dtype=h5py.string_dtype())
            else:
                group[name] = np.asarray(values)
        if recording_end_s is not None:
            handle.require_group("units")["obs_intervals"] = np.array([[0.0, recording_end_s]])


NWB_BLOCKS = {
    "start_time": [1000.0, 1500.0, 2000.0],
    "stop_time": [1260.0, 1760.0, 2260.0],
    "voltage": [5.2, 6.0, 5.5],
    "coverage": [0.0797, 0.2445, 0.0803],
    "coverage_nominal": [0.08, 0.25, 0.08],
    "block": [1, 2, 3],
    "sequence": [1, 2, 1],
    "kind": ["poisson", "poisson", "poisson"],
}


def test_stimulus_table_from_nwb_fills_the_time_between_blocks(tmp_path):
    nwb = tmp_path / "rec.nwb"
    _write_nwb_stimulus_blocks(nwb, NWB_BLOCKS, recording_end_s=3000.0)

    table = prepare_stimulus_table(load_stimulus_table(nwb))
    stimulation = table.loc[~table["is_spont"]]
    np.testing.assert_array_equal(stimulation["start"], [1000.0, 1500.0, 2000.0])
    np.testing.assert_array_equal(stimulation["end"], [1260.0, 1760.0, 2260.0])
    np.testing.assert_array_equal(stimulation["voltage"], [5.2, 6.0, 5.5])
    # the pattern is the fraction stated in the recording name
    assert stimulation["pattern"].tolist() == ["0.08", "0.25", "0.08"]
    np.testing.assert_array_equal(stimulation["pattern_val"], [0.08, 0.25, 0.08])
    assert stimulation["sequence"].tolist() == [1, 2, 1]
    assert (table["filename"] == "rec.nwb").all()

    # the intervals cover the recording without gap or overlap
    assert table["start"].iloc[0] == 0.0 and table["end"].iloc[-1] == 3000.0
    np.testing.assert_array_equal(table["start"].to_numpy()[1:], table["end"].to_numpy()[:-1])
    np.testing.assert_array_equal(table["wid"], np.arange(len(table)))

    # 1000 s before the first block: four equal parts of 250 s, none longer
    # than the 300 s limit; 240 s between two blocks stay one interval
    spontaneous = table.loc[table["is_spont"]]
    np.testing.assert_allclose(
        (spontaneous["end"] - spontaneous["start"]).to_numpy(),
        [250.0] * 4 + [240.0, 240.0] + [740.0 / 3] * 3,
    )
    assert spontaneous["voltage"].isna().all()

    whole = load_stimulus_table(nwb, spont_max_s=None)
    assert int(whole["is_spont"].sum()) == 4
    selected = select_windows(whole, pattern="0.08", voltage=5.5)
    assert selected[["start", "end"]].to_numpy().tolist() == [[2000.0, 2260.0]]


def test_stimulus_table_from_nwb_needs_voltage_blocks_and_recording_end(tmp_path):
    without_voltage = tmp_path / "without_voltage.nwb"
    _write_nwb_stimulus_blocks(
        without_voltage, {**NWB_BLOCKS, "voltage": [5.2, np.nan, np.nan]}, recording_end_s=3000.0
    )
    with pytest.raises(ValueError, match="voltage of 2 of 3 stimulation blocks"):
        load_stimulus_table(without_voltage)

    without_end = tmp_path / "without_end.nwb"
    _write_nwb_stimulus_blocks(without_end, NWB_BLOCKS)
    with pytest.raises(ValueError, match="end of the recording"):
        load_stimulus_table(without_end)
    assert load_stimulus_table(without_end, recording_end_s=2500.0)["end"].iloc[-1] == 2500.0
    with pytest.raises(ValueError, match="after the end of the recording"):
        load_stimulus_table(without_end, recording_end_s=2200.0)

    units_only = tmp_path / "units_only.nwb"
    _write_nwb_units(units_only, {"Channel_12_2": np.array([0.5])})
    with pytest.raises(ValueError, match="no stimulation blocks"):
        load_stimulus_table(units_only)

    # where the recording name states no coverage, the measured one is used
    unnamed = tmp_path / "unnamed.nwb"
    _write_nwb_stimulus_blocks(
        unnamed, {**NWB_BLOCKS, "coverage_nominal": [np.nan] * 3}, recording_end_s=3000.0
    )
    table = load_stimulus_table(unnamed)
    assert table.loc[~table["is_spont"], "pattern"].tolist() == ["0.08", "0.24", "0.08"]


def test_stimulus_table_csv_is_returned_as_stored(tmp_path):
    csv = tmp_path / "intervals.csv"
    stored = pd.DataFrame(
        {"start": [0.0, 10.0], "end": [10.0, 20.0], "pattern": ["spont", "0.08"], "voltage": [np.nan, 5.2]}
    )
    stored.to_csv(csv, index=False)
    pd.testing.assert_frame_equal(load_stimulus_table(csv), stored)


def test_blocks_of_the_example_recording_give_its_interval_table():
    """The interval table of the example follows from its stimulation
    blocks alone, which is what an NWB file holds."""
    stored = pd.read_csv(EXAMPLE_CSV)
    stimulation = stored.loc[~stored["is_spont"]]
    blocks = pd.DataFrame({
        "start": stimulation["start"], "end": stimulation["end"],
        "voltage": stimulation["voltage"],
        "coverage": stimulation["pattern"].astype(float),
        "coverage_nominal": stimulation["pattern"].astype(float),
    })

    rebuilt = prepare_stimulus_table(
        stimulus_table_from_blocks(blocks, float(stored["end"].max()))
    )
    expected = prepare_stimulus_table(stored)
    assert len(rebuilt) == len(expected) == 236
    for column in ("start", "end", "voltage", "pattern", "is_spont", "pattern_val", "wid"):
        pd.testing.assert_series_equal(rebuilt[column], expected[column], check_dtype=False)


@needs_example
def test_nwb_file_of_the_example_recording_gives_its_interval_table():
    """The NWB file of the recording gives the interval table the analysis
    of the paper was run with."""
    expected = prepare_stimulus_table(pd.read_csv(EXAMPLE_CSV))
    from_nwb = prepare_stimulus_table(load_stimulus_table(EXAMPLE_NWB))
    assert len(from_nwb) == len(expected) == 236
    for column in ("voltage", "pattern", "is_spont", "pattern_val", "wid"):
        pd.testing.assert_series_equal(from_nwb[column], expected[column], check_dtype=False)
    for column in ("start", "end"):
        np.testing.assert_allclose(from_nwb[column], expected[column], rtol=0, atol=1e-3)
