"""Helpers shared by the matplotlib renderers."""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Total width a bar group occupies, in category units.
GROUP_WIDTH = 0.8
#: Air between adjacent bars, as a fraction of bar width.
BAR_GAP = 0.08

_TIME_FMT = {
    "year": "%Y",
    "quarter": "%Y-Q%q",
    "month": "%Y-%m",
    "week": "%d %b %Y",
    "day": "%d %b %Y",
}


def categories(pf: pd.DataFrame, role: str) -> list:
    """Categories in the order the plot frame delivers them."""
    if role not in pf.columns:
        return []
    return list(pd.Index(pf[role].drop_duplicates()))


def positions(cats: list) -> dict:
    return {c: i for i, c in enumerate(cats)}


def tick_labels(values, channel) -> list[str]:
    """Readable labels for the discrete axis."""
    if channel is not None and channel.type == "temporal":
        fmt = _TIME_FMT.get(channel.time_unit or "day", "%Y-%m-%d")
        stamps = [pd.Timestamp(v) for v in values]
        out = []
        for ts in stamps:
            if "%q" in fmt:
                out.append(ts.strftime("%Y") + f"-Q{ts.quarter}")
            else:
                out.append(ts.strftime(fmt))
        if len(set(out)) < len(set(stamps)):
            # several times on one day: they are different categories
            return [ts.isoformat(sep=" ") for ts in stamps]
        return out
    if channel is not None and channel.bin is not None:
        return spaced_numbers(values)
    return [_short(v) for v in values]


def spaced_numbers(values, sep: str = "") -> list[str]:
    """Numbers along a scale, with the decimals their spacing calls for: enough
    to tell neighbours apart, whatever their size, and no float noise."""
    known = np.unique([float(v) for v in values if np.isfinite(v)])
    gaps = np.diff(known)
    if not len(gaps):
        return [f"{v:.6g}" for v in values]
    digits = 2 - int(np.floor(np.log10(gaps.min())))
    if digits > 12:
        return [f"{v:.6g}" for v in values]
    out = []
    for v in values:
        text = f"{v:{sep}.{max(digits, 0)}f}"
        out.append(text.rstrip("0").rstrip(".") if "." in text else text)
    return out


def _short(v) -> str:
    s = str(v)
    return s if len(s) <= 28 else s[:27] + "…"


def bar_slots(n_series: int) -> list[tuple[float, float]]:
    """(offset, width) for each series within a group.

    The gap between adjacent bars is surface air, not a border: it separates
    the marks without adding a line that competes with the data.
    """
    if n_series <= 1:
        return [(0.0, GROUP_WIDTH)]
    slot = GROUP_WIDTH / n_series
    width = slot * (1 - BAR_GAP)
    start = -GROUP_WIDTH / 2 + slot / 2
    return [(start + i * slot, width) for i in range(n_series)]


def annotate_bars(ax, xs, ys, horizontal: bool, color: str) -> None:
    """Write each bar's value beside it, in ink — never in the series color."""
    for x, y in zip(xs, ys):
        if pd.isna(y):
            continue
        if horizontal:
            ax.annotate(fmt_number(y), (y, x), xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=9, color=color)
        else:
            ax.annotate(fmt_number(y), (x, y), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color=color)


def annotate_points(ax, xs, ys, color: str) -> None:
    """Write each point's value above it."""
    for x, y in zip(xs, ys):
        if pd.isna(y):
            continue
        ax.annotate(fmt_number(y), (x, y), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=color)


def annotate_segments(ax, xs, ys, base, horizontal: bool, color: str,
                      surface) -> None:
    """Each stacked part's own value, centered in it, on a chip of surface so
    the ink stays legible over any hue."""
    chip = {"boxstyle": "round,pad=0.15", "facecolor": surface,
            "edgecolor": "none", "alpha": 0.85}
    for x, y, b in zip(xs, ys, base):
        if pd.isna(y) or y == 0:
            continue
        at = (b + y / 2, x) if horizontal else (x, b + y / 2)
        ax.annotate(fmt_number(y), at, ha="center", va="center", fontsize=8,
                    color=color, bbox=chip, zorder=4)


class Stack:
    """Running baselines for stacked parts. Negative values pile downwards, or
    they would be painted over the positive ones and hide them."""

    def __init__(self, n: int):
        self._up, self._down = np.zeros(n), np.zeros(n)

    def push(self, ys: np.ndarray) -> np.ndarray:
        """The baseline each of `ys` starts from."""
        base = np.where(ys >= 0, self._up, self._down)
        self._up = self._up + np.clip(ys, 0, None)
        self._down = self._down + np.clip(ys, None, 0)
        return base


def fmt_number(v: float) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    a = abs(v)
    if a >= 1_000_000_000:
        return f"{v / 1_000_000_000:.1f}B"
    if a >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if a >= 10_000:
        return f"{v / 1_000:.0f}k"
    if a >= 100 or float(v).is_integer():
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def as_numeric_x(pf: pd.DataFrame, cats: list) -> np.ndarray:
    pos = positions(cats)
    return pf["x"].map(pos).to_numpy(dtype=float)


def rotate_if_crowded(ax, labels) -> None:
    """Rotate the x tick labels only when they genuinely do not fit."""
    if len(labels) > 8 or max((len(s) for s in labels), default=0) > 8:
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(30)
            lbl.set_ha("right")
            lbl.set_rotation_mode("anchor")
