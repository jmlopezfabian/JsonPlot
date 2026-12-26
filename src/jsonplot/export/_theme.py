"""The matplotlib themes and ramps, restated as Vega-Lite configuration."""

from __future__ import annotations

from matplotlib import colormaps
from matplotlib.colors import to_hex

from ..theme import palettes, themes

#: Vega-Lite pixels per inch of `style.figsize`; also px² per point² for marks.
PX_PER_INCH = 72


def inks(theme: str) -> dict:
    """The theme's colors by use."""
    params = themes.THEMES.get(theme, themes.CLEAN)
    return {
        "title": params["axes.titlecolor"],
        "label": params["axes.labelcolor"],
        "grid": params["grid.color"],
        "edge": params["axes.edgecolor"],
        "surface": params["figure.facecolor"],
    }


def config(theme: str, transparent: bool) -> dict:
    ink = inks(theme)
    return {
        "background": "transparent" if transparent else ink["surface"],
        "view": {"stroke": None},
        "axis": {
            "labelColor": ink["label"], "titleColor": ink["label"],
            "domainColor": ink["edge"], "gridColor": ink["grid"],
            "ticks": False, "labelPadding": 6, "titleFontWeight": "normal",
            "labelFontSize": 12, "titleFontSize": 13,
        },
        "legend": {
            "labelColor": ink["label"], "titleColor": ink["label"],
            "labelFontSize": 12, "titleFontSize": 12,
        },
        "title": {
            "color": ink["title"], "subtitleColor": themes.INK_SOFT,
            "anchor": "start", "fontSize": 17, "subtitleFontSize": 13,
        },
    }


def ramp(scheme: str | None) -> list[str]:
    """The colors of a continuous `color.scheme`, sampled from the same ramp
    the matplotlib renderers use."""
    cmap = palettes.sequential_cmap(scheme or "blue")
    if isinstance(cmap, str):
        cmap = colormaps[cmap]
    return [to_hex(cmap(i / 15)) for i in range(16)]
