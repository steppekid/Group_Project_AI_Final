"""US EPA AQI for PM2.5 (breakpoints as revised by EPA in 2024).

Shared module: the ML forecaster, Kairat's health advisor and Aidar's dashboard
should all import categories from here so the whole app uses one definition.
Source: US EPA, Final Updates to the AQI for PM2.5 (Feb 2024).
"""
import math

# (C_low, C_high, I_low, I_high, category)
PM25_BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "Good"),
    (9.1, 35.4, 51, 100, "Moderate"),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups"),
    (55.5, 125.4, 151, 200, "Unhealthy"),
    (125.5, 225.4, 201, 300, "Very Unhealthy"),
    (225.5, 325.4, 301, 500, "Hazardous"),
]

CATEGORIES = [b[4] for b in PM25_BREAKPOINTS]

COLORS = {  # official EPA AQI colours, used only for the AQI gauge/legend
    "Good": "#00E400",
    "Moderate": "#FFFF00",
    "Unhealthy for Sensitive Groups": "#FF7E00",
    "Unhealthy": "#FF0000",
    "Very Unhealthy": "#8F3F97",
    "Hazardous": "#7E0023",
}


def pm25_to_aqi(conc: float) -> int:
    """Convert a PM2.5 concentration (µg/m³) to the US AQI value."""
    if conc is None or (isinstance(conc, float) and math.isnan(conc)):
        return None
    c = math.floor(max(conc, 0.0) * 10) / 10  # EPA truncates to 0.1
    for c_lo, c_hi, i_lo, i_hi, _ in PM25_BREAKPOINTS:
        if c <= c_hi:
            return round((i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo) + i_lo)
    return 500


def pm25_to_category(conc: float) -> str:
    """Category name for a PM2.5 concentration."""
    if conc is None or (isinstance(conc, float) and math.isnan(conc)):
        return None
    c = math.floor(max(conc, 0.0) * 10) / 10
    for c_lo, c_hi, *_rest, cat in PM25_BREAKPOINTS:
        if c <= c_hi:
            return cat
    return "Hazardous"


def category_index(conc: float) -> int:
    """0 = Good ... 5 = Hazardous. Handy for category accuracy."""
    cat = pm25_to_category(conc)
    return CATEGORIES.index(cat) if cat else None
