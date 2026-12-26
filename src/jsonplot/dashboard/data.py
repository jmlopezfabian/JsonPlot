"""The computation: control options, filtering, KPI values and table frames.

Plain pandas and no Streamlit, so what a dashboard will show can be asserted on
without running an app.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from ..binding.errors import Code, SpecError, SpecErrorGroup, close_matches
from ..transform import ops
from .models import Control, Kpi, Table

#: Integers past this cannot travel to the browser exactly.
_JS_SAFE = 2**53


@dataclass
class Domain:
    """What a control offers, read from the whole (unfiltered) column."""

    options: list | None = None  # multiselect, select
    low: Any = None              # date_range (dates), number_range (numbers)
    high: Any = None
    integer: bool = False


# --------------------------------------------------------------------------
# What each control offers
# --------------------------------------------------------------------------


def dates_of(series: pd.Series) -> pd.Series:
    """A datetime column as wall-clock timestamps in its own time zone."""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        series = series.dt.tz_localize(None)
    return series


def numbers_of(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float64")


def control_domain(control: Control, df: pd.DataFrame) -> Domain:
    """Assumes the control already passed `validate_dashboard`."""
    series = df[control.field]
    if control.type in ("multiselect", "select"):
        return Domain(options=options_of(series))
    if control.type == "date_range":
        dates = dates_of(series).dropna()
        return Domain(low=dates.min().date(), high=dates.max().date())
    if control.type == "number_range":
        finite = series[np.isfinite(numbers_of(series))]
        integer = pdt.is_integer_dtype(series)
        cast = int if integer else float
        return Domain(low=cast(finite.min()), high=cast(finite.max()), integer=integer)
    return Domain()


def options_of(series: pd.Series) -> list:
    """The distinct non-null values, ordered: category order for an ordered
    categorical, otherwise sorted."""
    values = series.dropna()
    if isinstance(series.dtype, pd.CategoricalDtype):
        present = set(values)
        return [_scalar(v) for v in series.cat.categories if v in present]
    unique = [_scalar(v) for v in values.unique()]
    try:
        return sorted(unique)
    except TypeError:
        return sorted(unique, key=str)


def _scalar(v):
    return v.item() if isinstance(v, np.generic) else v


def match_option(value: Any, options: list) -> tuple[bool, Any]:
    """The option a contract value names; `True` is not 1."""
    for option in options:
        if option == value and isinstance(option, bool) == isinstance(value, bool):
            return True, option
    return False, None


# --------------------------------------------------------------------------
# Control values
# --------------------------------------------------------------------------


def normalize_value(control: Control, domain: Domain, value: Any,
                    path: str) -> tuple[Any, list[SpecError]]:
    """A default, or a value handed to `apply_controls`, in canonical form:
    a list, an option or None, a tuple of 0-2 dates, a (low, high) pair, a str.
    `None` means "not set"."""

    def bad(message: str, code: str = Code.INVALID_VALUE, **extra):
        return None, [SpecError(code, path, message, **extra)]

    kind = control.type
    if kind == "multiselect":
        if value is None:
            return [], []
        if not isinstance(value, (list, tuple)):
            return bad("a multiselect takes a list of values", hint="for example ['a', 'b']")
        out, errors = [], []
        for i, item in enumerate(value):
            found, option = match_option(item, domain.options)
            if found:
                out.append(option)
            else:
                errors.append(_not_in_data(control, domain, item, f"{path}[{i}]"))
        return (None, errors) if errors else (out, [])
    if kind == "select":
        if value is None:
            return None, []
        found, option = match_option(value, domain.options)
        return (option, []) if found else (None, [_not_in_data(control, domain, value, path)])
    if kind == "search":
        if value is None:
            return "", []
        return (value, []) if isinstance(value, str) else bad("a search takes text")

    if kind == "date_range":
        if value is None:
            return (), []
        if isinstance(value, (str, dt.date)):
            value = (value,)
        try:
            days = tuple(_day(v) for v in value)
        except (TypeError, ValueError):
            return bad("a date range takes ISO dates", hint="for example "
                       f"['{domain.low}', '{domain.high}']")
        if len(days) > 2 or (len(days) == 2 and days[0] > days[1]):
            return bad("a date range is [start, end] with start <= end")
        return days, []

    if value is None:
        return (domain.low, domain.high), []
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       and math.isfinite(v) for v in value)
            or value[0] > value[1]):
        return bad("a number range is [low, high] with low <= high",
                   hint=f"the column spans {domain.low} to {domain.high}")
    return (value[0], value[1]), []


def _day(value: Any) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(value)


def _not_in_data(control: Control, domain: Domain, value: Any, path: str) -> SpecError:
    names = [str(o) for o in domain.options]
    return SpecError(
        Code.INVALID_VALUE, path,
        f"{value!r} is not a value of '{control.field}'",
        hint="values are matched exactly; some of them: " + ", ".join(names[:8]),
        did_you_mean=close_matches(str(value), names))


def control_mask(control: Control, domain: Domain, series: pd.Series,
                 value: Any) -> pd.Series | None:
    """The rows a normalized value keeps, or None when it excludes nothing.

    None matters: a control that is not narrowing anything must not drop the
    rows whose value is missing.
    """
    kind = control.type
    if kind == "multiselect":
        if not value or all(match_option(o, value)[0] for o in domain.options):
            return None
        return series.isin(value)
    if kind == "select":
        return None if value is None else series.isin([value])
    if kind == "search":
        if not value:
            return None
        found = series.astype(str).str.contains(value, case=False, regex=False)
        return found & series.notna()
    if kind == "date_range":
        if len(value) < 2:  # nothing picked, or only one end so far
            return None
        start, end = value
        if start <= domain.low and end >= domain.high:
            return None
        dates = dates_of(series)
        return ((dates >= pd.Timestamp(start))
                & (dates < pd.Timestamp(end) + pd.Timedelta(days=1)))
    low, high = value
    open_low, open_high = low <= domain.low, high >= domain.high
    if open_low and open_high:
        return None
    mask = series.notna()
    if not open_low:
        mask &= numbers_of(series) >= low
    if not open_high:
        mask &= numbers_of(series) <= high
    return mask


def filter_frame(df: pd.DataFrame, controls: list[Control], domains: list[Domain],
                 values: Mapping[str, Any], ignores: list[str]) -> pd.DataFrame:
    """`df` narrowed by every control not in `ignores`."""
    mask = None
    for control, domain in zip(controls, domains):
        if control.field in ignores:
            continue
        kept = control_mask(control, domain, df[control.field], values[control.field])
        if kept is not None:
            kept = kept.fillna(False).astype(bool)
            mask = kept if mask is None else mask & kept
    return df if mask is None else df[mask.to_numpy()]


def resolve_values(controls: list[Control], domains: list[Domain],
                   values: Mapping[str, Any] | None) -> dict[str, Any]:
    """Every control's current value: the one passed, else its default.
    Raises `SpecErrorGroup` on a value no control can take."""
    values = dict(values or {})
    out, errors = {}, []
    fields = [c.field for c in controls]
    for name in values:
        if name not in fields:
            errors.append(SpecError(
                Code.INVALID_VALUE, f"values.{name}", f"there is no control on {name!r}",
                did_you_mean=close_matches(str(name), fields)))
    for control, domain in zip(controls, domains):
        given = control.field in values
        raw = values[control.field] if given else control.default
        out[control.field], found = normalize_value(
            control, domain, raw, f"values.{control.field}")
        errors += found
    if errors:
        raise SpecErrorGroup(errors)
    return out


# --------------------------------------------------------------------------
# KPI and table
# --------------------------------------------------------------------------


def compute_kpi(kpi: Kpi, frame: pd.DataFrame) -> Any:
    """The KPI's value over `frame` (its own `filters` applied), or None when
    there is nothing to compute it from."""
    if kpi.filters:
        frame = ops.apply_filters(frame, kpi.filters)
    if kpi.field is None:
        return int(len(frame)) if len(frame) else None
    series = frame[kpi.field].dropna()
    if not len(frame):
        return None
    if kpi.agg in ("count", "nunique"):
        return int(series.count() if kpi.agg == "count" else series.nunique())
    if not len(series):
        return None
    value = getattr(series, kpi.agg)()
    if pd.isna(value):  # std of a single row
        return None
    return _scalar(value)


def format_value(kpi: Kpi, value: Any) -> str:
    """The text a KPI shows. `None` is a dash."""
    if value is None:
        return "—"
    if not _is_number(value):
        if isinstance(value, pd.Timestamp) and value == value.normalize():
            value = value.date()
        return f"{kpi.prefix}{value}{kpi.suffix}"
    d = kpi.decimals
    size = abs(value)
    if kpi.format == "percent":
        body = f"{size * 100:,.{1 if d is None else d}f}%"
    elif kpi.format == "compact" and size >= 999.5:
        for scale, unit in ((1e3, "k"), (1e6, "M"), (1e9, "B"), (1e12, "T")):
            places = 1 if d is None else d
            # as it will be written: 999,960 is 1.0M with one decimal
            if round(size / scale, places) < 1000 or unit == "T":
                break
        body = f"{size / scale:,.{places}f}{unit}"
    else:
        if d is None:
            d = 0 if float(value).is_integer() else 2
        body = f"{int(size):,}" if isinstance(value, int) and d == 0 else f"{size:,.{d}f}"
    negative = value < 0 and any(c in "123456789" for c in body)
    return f"{'-' if negative else ''}{kpi.prefix}{body}{kpi.suffix}"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def sort_spec(table: Table, columns: list) -> tuple[str, bool] | None:
    """`sort` as (column, ascending)."""
    if table.sort is None:
        return None
    if table.sort in columns or not table.sort.startswith("-"):
        return table.sort, True
    return table.sort[1:], False


def compute_table(table: Table, frame: pd.DataFrame) -> pd.DataFrame:
    """The rows a table shows: sorted (missing values last), limited, and only
    the requested columns."""
    order = sort_spec(table, list(frame.columns))
    # an index sharing a column's name would make the sort ambiguous
    frame = frame.reset_index(drop=True)
    if order:
        frame = frame.sort_values(order[0], ascending=order[1], kind="stable")
    frame = frame.head(table.limit)
    if table.columns:
        frame = frame[table.columns]
    return frame.reset_index(drop=True)
