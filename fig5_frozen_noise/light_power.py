"""Total light power of the flexND at the LED driver voltages of Fig. 5.

The panels name the light power, as the text and the scheme of Fig. 5a do; the
recordings store the LED driver voltage. The values are those of Fig. 5 in
preprint version 2 (8 % coverage), from the calibration of Supplementary
Fig. 1a. Replace them by the measured values of that calibration when they
are at hand.
"""

#: LED driver voltage (V) -> total light power (µW)
LIGHT_POWER_UW = {5.4: 21, 5.6: 28, 5.8: 35, 6.0: 42}


def light_power(voltage: float) -> int:
    """Total light power (µW) at an LED driver voltage (V)."""
    return LIGHT_POWER_UW[round(float(voltage), 1)]
