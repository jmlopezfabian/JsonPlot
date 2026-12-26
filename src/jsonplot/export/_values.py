"""Plot-frame values as JSON a Vega runtime reads the same way everywhere.

Dates travel as milliseconds since 1970 on a UTC scale, never as strings: Vega
reads "2024-01-01" as UTC and "2024-01-01T00:00:00" as local time, and a host
that hands the rows to a running view (Streamlit does) may not parse strings at
all. A number needs no parsing and has no timezone, so a naive date is drawn at
the wall-clock time it names, and an aware one in UTC, as matplotlib does.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..render.mpl import _shared as sh
from ..transform import ops

MS_PER_DAY = 86_400_000


def clean(value: Any) -> Any:
    """A plain JSON scalar: NumPy types unwrapped; NaN, NaT and Inf as null."""
    if isinstance(value, np.generic) and not isinstance(value, (np.datetime64,
                                                                np.timedelta64)):
        value = value.item()
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (bool, int, str)):
        return value
    return str(value)


def millis(values: pd.Series) -> list:
    """A date column as epoch milliseconds (null where there is no date)."""
    days = ops.axis_numbers(pd.to_datetime(values))
    return [clean(float(np.round(d * MS_PER_DAY))) for d in days]


def number_millis(value) -> float:
    """One `domain` bound or reference value on a date axis."""
    return float(np.round(ops.axis_number(value) * MS_PER_DAY))


def date_labels(values: pd.Series) -> list:
    """Dates as text for tooltips, with the time only when there is one."""
    stamps = pd.to_datetime(values)
    if stamps.dt.tz is not None:
        stamps = stamps.dt.tz_convert("UTC").dt.tz_localize(None)
    has_time = bool((stamps.dropna() != stamps.dropna().dt.normalize()).any())
    fmt = "%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d"
    return [None if pd.isna(t) else t.strftime(fmt) for t in stamps]


def labels_for(values: list, channel) -> dict:
    """{category: the string that stands for it}, one per distinct category.

    The same text the matplotlib ticks carry, except that nothing is truncated
    (two long names must not merge into one category) and two categories that
    would read alike are kept apart.
    """
    temporal = channel is not None and channel.type == "temporal"
    if temporal or (channel is not None and channel.bin is not None):
        texts = sh.tick_labels(values, channel)
        if temporal and len(set(texts)) < len(texts):
            texts = [pd.Timestamp(v).isoformat(sep=" ") for v in values]
    else:
        texts = [str(v) for v in values]
    seen: set[str] = set()
    out = {}
    for value, text in zip(values, texts):
        while text in seen:
            text += " ·"
        seen.add(text)
        out[value] = text
    return out
