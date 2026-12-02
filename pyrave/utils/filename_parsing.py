"""Reading what a recording is from its file name.

    2025-11-27T17-19-41_RecID-1114_45350_Typ5-18h-18I_pois008_corr075_square
                        _5p8V_DIV28_HS259_3_only-de.h5
    date                RecID   MEA   protocol  coverage corr  shape
                                                              voltage DIV HS

The MCS file names separate fields with "_", the arduino log names with "-",
so both are accepted. A field that is not in the name comes back as None.
"""

import os
import re


def _search(pattern: str, name: str, group: int = 1):
    found = re.search(pattern, name, flags=re.IGNORECASE)
    return found.group(group) if found else None


def parse_recid(filename: str) -> int | None:
    """1114 from ..._RecID-1114_..."""
    recid = _search(r"RecID[-_]?(\d+)", filename)
    return int(recid) if recid else None


def parse_voltages(name: str) -> list[float]:
    """Every driver voltage the name lists, in the order it lists them.

        _5p8V_              ->  [5.8]
        _5p2V-5p5V-6V_      ->  [5.2, 5.5, 6.0]
        _5p8V.h5            ->  [5.8]

    A recording that cycled through several voltages names all of them, and
    which block ran at which is not in the name. Taking the first would say
    5.2 V about a recording that also ran at 6 V.

    A voltage ends at a separator, at the end of the name or at the dot of
    the file extension: it may be the last field of a file name.
    """
    found = re.findall(r"(?:(?<=[-_])|^)(\d+(?:[pP]\d+)?)V(?=[-_.]|$)",
                       os.path.basename(str(name)))
    return [float(value.replace("p", ".").replace("P", ".")) for value in found]


def parse_coverages(name: str) -> list[float]:
    """Every coverage the name lists, as a fraction.

        pois008             ->  [0.08]
        pois008-025         ->  [0.08, 0.25]
    """
    field = _search(r"(?:poisson|pois)[-_]?(\d+(?:-\d+)*)",
                    os.path.basename(str(name)))
    if not field:
        return []
    return [int(part) / 100 for part in field.split("-")]


def parse_metadata(filename: str) -> dict:
    """Everything the file name says about one recording.

        recid        1114
        date         "2025-11-27T17-19"
        mea_id       "45350"      the chip the culture grew on
        headstage    259
        led_driver   4            which arduino drove the panel (LED_LOG_LD4),
                                  only in the arduino log name
        protocol     "Typ5-18h-18I"
        coverage     0.08         the one coverage, None if the name lists
                                  several (pois008-025)
        coverages    [0.08]       every coverage the name lists
        correlation  0.75         (corr075)
        voltage_v    5.8          the one voltage, None if the name lists
                                  several (5p2V-5p5V-6V)
        voltages_v   [5.8]        every voltage the name lists
        div          28           days in vitro
        blocked      False        "blocked" anywhere in the name

    A name that lists several voltages or coverages leaves the single field
    empty rather than picking one, because the name does not say which block
    ran at which. The schedule is in the recording's grouped-handshake csv.
    """
    name = os.path.basename(str(filename))
    correlation = _search(r"corr[-_]?(\d+)", name)
    div = _search(r"DIV[-_]?(\d+)", name)
    headstage = _search(r"HS[-_]?(\d+)", name)
    driver = _search(r"LED[-_]LOG[-_]LD[-_]?(\d+)", name)
    voltages = parse_voltages(name)
    coverages = parse_coverages(name)

    return {
        "recid": parse_recid(name),
        "date": _search(r"(\d{4}-\d{2}-\d{2}T\d{2}-\d{2})", name),
        "mea_id": _search(r"RecID[-_]?\d+[-_]([A-Za-z0-9]+)[-_]", name),
        "headstage": int(headstage) if headstage else None,
        "led_driver": int(driver) if driver else None,
        "protocol": _search(r"[-_](Typ\d+[^_]*)[-_]", name),
        "coverage": coverages[0] if len(coverages) == 1 else None,
        "coverages": coverages,
        "correlation": int(correlation) / 100 if correlation else None,
        "voltage_v": voltages[0] if len(voltages) == 1 else None,
        "voltages_v": voltages,
        "div": int(div) if div else None,
        "blocked": bool(re.search(r"blocked", name, flags=re.IGNORECASE)),
    }


def merge_metadata(*filenames) -> dict:
    """Metadata of one recording, taken from several of its file names.

    The names carry different parts: a DIV may only be in the MCS file name, a
    coverage only in the arduino one. The first name that has a field wins, so
    pass them in the order they should be trusted.
    """
    merged = dict.fromkeys(parse_metadata("").keys())

    def missing(value) -> bool:
        """A field no name has filled yet. An empty list counts as missing."""
        return value is None or value is False or value == []

    for filename in filenames:
        if not filename:
            continue
        for key, value in parse_metadata(filename).items():
            if missing(merged.get(key)) and not missing(value):
                merged[key] = value
    merged["blocked"] = any(parse_metadata(name)["blocked"]
                            for name in filenames if name)
    return merged
