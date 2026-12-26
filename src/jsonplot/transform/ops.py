"""Data operations. Each one is a pure DataFrame-to-DataFrame (or
Series-to-Series) function with no knowledge of matplotlib."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from ..spec.models import Bin, Filter

_PERIOD = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}

_AGG_FUNCS = {
    "sum": "sum", "mean": "mean", "median": "median",
    "min": "min", "max": "max", "std": "std", "nunique": "nunique",
}


# --------------------------------------------------------------------------
# Filters
# --------------------------------------------------------------------------


def apply_filters(df: pd.DataFrame, filters: list[Filter]) -> pd.DataFrame:
    if not filters:
        return df
    mask = pd.Series(True, index=df.index)
    for f in filters:
        mask &= filter_mask(df, f)
    return df[mask]


def filter_mask(df: pd.DataFrame, f: Filter) -> pd.Series:
    s = df[f.field]
    v = f.value
    match f.op:
        case "eq":      return s == _coerce(s, v)
        case "ne":      return s != _coerce(s, v)
        case "gt":      return s > _coerce(s, v)
        case "gte":     return s >= _coerce(s, v)
        case "lt":      return s < _coerce(s, v)
        case "lte":     return s <= _coerce(s, v)
        case "in":      return s.isin([_coerce(s, item) for item in v])
        case "not_in":  return ~s.isin([_coerce(s, item) for item in v])
        case "between": return s.between(_coerce(s, v[0]), _coerce(s, v[1]))
        case "contains":return _dates(s).astype("string").str.contains(
            str(v), case=False, na=False, regex=False)
        case "isnull":  return s.isna()
        case "notnull": return s.notna()
    raise ValueError(f"filter operator not implemented: {f.op}")


def _coerce(s: pd.Series, v):
    """Lets a date column be compared against the string '2024-01-01', and a
    column of periods against any date: the period it falls in."""
    if isinstance(s.dtype, pd.PeriodDtype) and isinstance(v, (str, dt.date, np.datetime64)):
        return pd.Period(v, freq=s.dtype.freq)
    if pd.api.types.is_datetime64_any_dtype(s) and isinstance(v, str):
        stamp = pd.Timestamp(v)
        zone = s.dt.tz
        if zone is not None:  # a date with no zone is a date where the data is
            # midnight may not exist, or happen twice, the day clocks change
            return (stamp.tz_localize(zone, ambiguous=True, nonexistent="shift_forward")
                    if stamp.tzinfo is None else stamp)
        return stamp if stamp.tzinfo is None else stamp.tz_convert("UTC").tz_localize(None)
    return v


def _dates(s: pd.Series) -> pd.Series:
    return s.dt.to_timestamp() if isinstance(s.dtype, pd.PeriodDtype) else s


def periods_to_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Period columns as the date each period starts on, which is how they are
    drawn; pandas will not compare or bucket them as they come."""
    periods = [i for i, dtype in enumerate(df.dtypes) if isinstance(dtype, pd.PeriodDtype)]
    if not periods:
        return df
    df = df.copy()
    for i in periods:
        df.isetitem(i, _dates(df.iloc[:, i]))
    return df


def plain_numbers(pf: pd.DataFrame) -> pd.DataFrame:
    """Nullable numeric columns as numpy ones: matplotlib has no `pd.NA`."""
    for col in pf.columns:
        s = pf[col]
        if (pd.api.types.is_extension_array_dtype(s.dtype)
                and pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)):
            pf = pf.assign(**{col: s.to_numpy(float, na_value=np.nan) if s.isna().any()
                              else s.to_numpy()})
    return pf


def rows_removed(df: pd.DataFrame, f: Filter) -> int:
    """How many rows a filter drops on its own. For the EMPTY_RESULT hint."""
    return int((~filter_mask(df, f)).sum())


# --------------------------------------------------------------------------
# Positions on an axis
# --------------------------------------------------------------------------


def axis_number(value) -> float:
    """A `domain` bound, reference value or date as a number to compare: itself,
    or days since 1970 (what a date axis counts in). Raises `ValueError`."""
    if isinstance(value, (str, pd.Timestamp, np.datetime64)):
        stamp = (pd.to_datetime(value, format="ISO8601") if isinstance(value, str)
                 else pd.Timestamp(value))
        if pd.isna(stamp):
            raise ValueError(f"not a date: {value!r}")
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert("UTC").tz_localize(None)
        return (stamp - pd.Timestamp("1970-01-01")) / pd.Timedelta("1D")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"not a finite number: {value!r}")
    return number


def axis_numbers(s: pd.Series) -> np.ndarray:
    """`axis_number` over a whole column."""
    if pd.api.types.is_datetime64_any_dtype(s):
        if s.dt.tz is not None:
            s = s.dt.tz_convert("UTC").dt.tz_localize(None)
        return ((s - pd.Timestamp("1970-01-01")) / pd.Timedelta("1D")).to_numpy(float)
    return s.to_numpy(dtype=float, na_value=np.nan)


# --------------------------------------------------------------------------
# Derivation
# --------------------------------------------------------------------------


def apply_time_unit(s: pd.Series, unit: str) -> pd.Series:
    """Truncate a temporal series to the start of its period."""
    s = pd.to_datetime(s)
    if unit == "day":
        return s.dt.normalize()
    return s.dt.to_period(_PERIOD[unit]).dt.to_timestamp()


def bin_edges(s: pd.Series, spec: Bin) -> np.ndarray:
    """The interval boundaries `bin` asks for: every `step`, aligned to its
    multiples, or else `maxbins` equal parts of the range."""
    values = s.dropna()
    if not spec.step:
        return np.histogram_bin_edges(values, bins=spec.maxbins)
    lo = np.floor(values.min() / spec.step) * spec.step
    # the tolerance keeps float noise (0.3 / 0.1) from adding an empty bin
    count = max(int(np.ceil((values.max() - lo) / spec.step - 1e-9)), 1)
    edges = lo + spec.step * np.arange(count + 1)
    # and may leave either end just inside the data
    edges[0], edges[-1] = min(edges[0], values.min()), max(edges[-1], values.max())
    return edges


def apply_bin(s: pd.Series, spec: Bin) -> pd.Series:
    """Discretize into intervals and return each interval's midpoint.

    Returning the center (rather than the interval label) keeps the axis
    quantitative, which is what every renderer expects.
    """
    if s.dropna().empty:
        return s.astype(float)
    edges = bin_edges(s, spec)
    # from the edges themselves: the intervals `cut` returns are rounded
    middles = pd.Series((edges[:-1] + edges[1:]) / 2)
    return pd.cut(s, bins=edges, include_lowest=True, labels=False).map(middles).astype(float)


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def aggregate(
    df: pd.DataFrame,
    group_cols: list[str],
    measures: dict[str, str],
) -> pd.DataFrame:
    """Group by `group_cols` and apply `{column: aggregation}`.

    `count` resolves to the group size, so it works even when the channel
    declares no field.
    """
    if not group_cols:
        row = {col: _apply_one(df, col, agg) for col, agg in measures.items()}
        return pd.DataFrame([row])

    grouped = df.groupby(group_cols, dropna=False, observed=True, sort=False)
    parts = []
    for col, agg in measures.items():
        if agg == "count":
            part = grouped.size().rename(col)
        else:
            part = grouped[col].agg(_AGG_FUNCS[agg]).rename(col)
        parts.append(part)
    return pd.concat(parts, axis=1).reset_index()


def _apply_one(df: pd.DataFrame, col: str, agg: str):
    if agg == "count":
        return len(df)
    return getattr(df[col], _AGG_FUNCS[agg])()


# --------------------------------------------------------------------------
# Ordering and trimming
# --------------------------------------------------------------------------


def sort_frame(df: pd.DataFrame, by: str, order: str) -> pd.DataFrame:
    if by not in df.columns:
        return df
    ascending = order == "asc"
    try:
        return df.sort_values(by, ascending=ascending, kind="stable")
    except TypeError:
        # a column mixing text and numbers has no order of its own
        return df.sort_values(by, ascending=ascending, kind="stable",
                              key=lambda s: s.astype(str))


def limit_categories(df: pd.DataFrame, key: str, n: int) -> pd.DataFrame:
    """Keep the first N categories of `key` in their current order.

    It runs after sorting, so `sort: "-y"` + `limit: 10` gives the top 10 by
    value and `sort: "x"` + `limit: 10` gives the first ten alphabetically.
    It picks categories rather than rows: trimming rows would split groups when
    a category carries several series.
    """
    if key not in df.columns:
        return df.head(n)
    keep = pd.Index(df[key].drop_duplicates())[:n]
    return df[df[key].isin(keep)]
