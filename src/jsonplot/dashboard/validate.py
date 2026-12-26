"""A dashboard contract against the data, and the per-item computation."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd
from pandas.api import types as pdt
from pydantic import ValidationError

from ..binding import dtypes
from ..binding.errors import Code, SpecError, SpecErrorGroup, close_matches
from ..transform import ops
from . import data
from .models import MAX_OPTIONS, Control, Dashboard, Kpi, Table
from .parse import chart_errors, load, parse_dashboard, shape_errors


def validate_dashboard(spec: Any, df: pd.DataFrame | None = None) -> list[SpecError]:
    """The errors in the contract, without drawing anything.

    One broken tile does not hide the mistakes in the others. Within a
    chart, the shape is checked first and the rest once the shape is right.
    Without `df` only the shape and some chart options are checked. With it,
    columns, control defaults, KPIs, tables and every chart contract are
    checked against the data.
    """
    raw, errors = load(spec)
    if raw is None:
        return errors
    errors = shape_errors(raw)
    charts = [e for _, e in chart_errors(raw, df)]
    if df is None:
        return errors + charts
    return errors + _data_errors(raw, df) + charts


def resolve_dashboard(spec: Any, df: pd.DataFrame) -> Dashboard:
    """Parse and validate against `df`. Raises `SpecErrorGroup`."""
    errors = validate_dashboard(spec, df)
    if errors:
        raise SpecErrorGroup(errors)
    parsed, errors = parse_dashboard(spec)
    if parsed is None:  # pragma: no cover - validate_dashboard covers parsing
        raise SpecErrorGroup(errors)
    return parsed


def apply_controls(spec: Any, df: pd.DataFrame,
                   values: Mapping[str, Any] | None = None) -> list[pd.DataFrame | None]:
    """The frame behind each item, in item order (None for `text`).

    `values` maps a control's `field` to its value; a field left out keeps its
    default. KPI frames include the KPI's own `filters`. A chart's frame is
    what its contract is then run on.
    """
    dashboard = resolve_dashboard(spec, df)
    domains = [data.control_domain(c, df) for c in dashboard.controls]
    current = data.resolve_values(dashboard.controls, domains, values)
    return item_frames(dashboard, df, domains, current)


def item_frames(dashboard: Dashboard, df: pd.DataFrame, domains: list,
                current: Mapping[str, Any]) -> list[pd.DataFrame | None]:
    out: list[pd.DataFrame | None] = []
    for item in dashboard.items:
        if item.kind == "text":
            out.append(None)
            continue
        frame = data.filter_frame(df, dashboard.controls, domains, current, item.ignores)
        if item.kpi is not None and item.kpi.filters:
            frame = ops.apply_filters(frame, item.kpi.filters)
        out.append(frame)
    return out


# --------------------------------------------------------------------------


def _data_errors(raw: dict, df: pd.DataFrame) -> list[SpecError]:
    """The checks that need the columns. Parts that failed the shape check are
    skipped: they are already reported."""
    errors: list[SpecError] = []
    controls = raw.get("controls")
    for i, part in enumerate(controls if isinstance(controls, list) else []):
        control = _model(Control, part)
        if control is not None:
            errors += _control_errors(control, df, f"controls[{i}]")
    items = raw.get("items")
    for i, item in enumerate(items if isinstance(items, list) else []):
        if not isinstance(item, dict):
            continue
        kpi = _model(Kpi, item.get("kpi"))
        if kpi is not None:
            # what was refused is already reported, and its default is not
            # something the author wrote
            refused = {k for k in ("agg", "field")
                       if k in item["kpi"] and k not in kpi.model_fields_set}
            errors += _kpi_errors(kpi, df, f"items[{i}].kpi", refused)
        table = _model(Table, item.get("table"))
        if table is not None:
            errors += _table_errors(table, df, f"items[{i}].table")
    return errors


def _model(model, value):
    """`value` as a `model`, without the keys the shape check already refused, so
    that the rest is still compared with the data. None if nothing usable is left."""
    if not isinstance(value, dict):
        return None
    try:
        return model.model_validate(value)
    except ValidationError as exc:
        refused = {err["loc"][0] for err in exc.errors() if err["loc"]}
    try:
        return model.model_validate({k: v for k, v in value.items() if k not in refused})
    except ValidationError:  # a required key was among them
        return None


def _column(name: str, df: pd.DataFrame, path: str) -> list[SpecError]:
    columns = list(df.columns)
    if name not in columns:
        names = [str(c) for c in columns]
        return [SpecError(Code.COLUMN_NOT_FOUND, path, f"there is no column {name!r}",
                          hint="available columns: " + ", ".join(names),
                          did_you_mean=close_matches(name, names))]
    if columns.count(name) > 1:
        return [SpecError(Code.INVALID_VALUE, path,
                          f"the DataFrame has several columns called {name!r}",
                          hint="rename them before building the dashboard")]
    return []


def _control_errors(control: Control, df: pd.DataFrame, path: str) -> list[SpecError]:
    errors = _column(control.field, df, f"{path}.field")
    if errors:
        return errors
    series, kind = df[control.field], control.type

    def mismatch(needs: str, hint: str) -> list[SpecError]:
        return [SpecError(Code.TYPE_MISMATCH, f"{path}.type",
                          f"a {kind} needs {needs}, and '{control.field}' is {series.dtype}",
                          hint=hint)]

    if kind == "date_range":
        if not pdt.is_datetime64_any_dtype(series):
            return mismatch("a datetime column", "convert it with pd.to_datetime, or use "
                            "multiselect or number_range")
    elif kind == "number_range":
        if (not pdt.is_numeric_dtype(series) or pdt.is_bool_dtype(series)
                or pdt.is_complex_dtype(series)):
            return mismatch("a numeric column", "use multiselect or date_range")
    elif pdt.is_datetime64_any_dtype(series):
        return mismatch("a column that is not a date", "use date_range")
    elif kind == "search" and pdt.is_numeric_dtype(series):
        return mismatch("a text column", "use number_range or multiselect")

    if kind in ("number_range", "date_range"):
        usable = series.dropna()
        if kind == "number_range":
            usable = usable[data.numbers_of(usable).abs() < float("inf")]
        if not len(usable):
            return [SpecError(Code.EMPTY_RESULT, f"{path}.field",
                              f"'{control.field}' has no values to range over")]
        if kind == "number_range" and data.numbers_of(usable).abs().max() > data._JS_SAFE:
            return [SpecError(Code.INVALID_VALUE, f"{path}.field",
                              f"'{control.field}' holds numbers too large for a slider",
                              hint="use search on a text copy of the column")]
    elif kind in ("multiselect", "select"):
        try:
            n = series.nunique(dropna=True)
        except TypeError:
            return mismatch("simple values", "the column holds lists or other containers")
        if not n:
            return [SpecError(Code.EMPTY_RESULT, f"{path}.field",
                              f"'{control.field}' has no values to choose from")]
        if n > MAX_OPTIONS:
            return [SpecError(
                Code.CARDINALITY_TOO_HIGH, f"{path}.field",
                f"'{control.field}' has {n} distinct values, more than the "
                f"{MAX_OPTIONS} a {kind} offers",
                hint="use 'search' for text, or number_range for numbers")]

    if control.default is None:
        return []
    if kind == "search" and not isinstance(control.default, str):
        return [SpecError(Code.INVALID_VALUE, f"{path}.default", "a search takes text")]
    domain = data.control_domain(control, df)
    value, errors = data.normalize_value(control, domain, control.default, f"{path}.default")
    if errors:
        return errors
    if kind in ("date_range", "number_range"):
        if len(value) != 2 or value[0] < domain.low or value[1] > domain.high:
            return [SpecError(
                Code.INVALID_VALUE, f"{path}.default",
                "the default must be two ends inside the data",
                hint=f"'{control.field}' spans {domain.low} to {domain.high}")]
    if kind == "search" and value:
        mask = data.control_mask(control, domain, series, value)
        if not mask.any():
            return [SpecError(Code.INVALID_VALUE, f"{path}.default",
                              f"no value of '{control.field}' contains {value!r}")]
    return []


def _kpi_errors(kpi: Kpi, df: pd.DataFrame, path: str,
                refused: set[str] = frozenset()) -> list[SpecError]:
    errors: list[SpecError] = []
    for i, f in enumerate(kpi.filters):
        errors += _column(f.field, df, f"{path}.filters[{i}].field")
    if kpi.filters and not errors:
        try:
            ops.apply_filters(df, kpi.filters)
        except (TypeError, ValueError) as exc:
            errors.append(SpecError(Code.INVALID_VALUE, f"{path}.filters",
                                    f"could not apply the filter: {exc}"))

    numeric = True
    if refused:
        if kpi.field is not None:
            errors += _column(kpi.field, df, f"{path}.field")
        return errors
    if kpi.field is None:
        if kpi.agg != "count":
            errors.append(SpecError(Code.MISSING_FIELD, f"{path}.field",
                                    f"{kpi.agg!r} needs a 'field'",
                                    hint="only 'count' works without one"))
    elif column := _column(kpi.field, df, f"{path}.field"):
        return errors + column
    else:
        series = df[kpi.field]
        valid = dtypes.aggregate_is_valid(kpi.agg, series)
        if valid and kpi.agg in ("min", "max", "nunique"):
            try:  # not everything can be ordered or hashed
                getattr(series.dropna(), kpi.agg)()
            except TypeError:
                valid = False
        if not valid:
            errors.append(SpecError(
                Code.AGGREGATE_INVALID, f"{path}.agg",
                f"cannot apply {kpi.agg!r} to '{kpi.field}' ({series.dtype})",
                hint="valid aggregates for that column: "
                     + ", ".join(dtypes.valid_aggregates(series))))
        numeric = (kpi.agg in ("count", "nunique")
                   or (pdt.is_numeric_dtype(series) and not pdt.is_bool_dtype(series)))
    if not numeric:
        for key in ("format", "decimals"):
            if key in kpi.model_fields_set and getattr(kpi, key) not in (None, "number"):
                errors.append(SpecError(
                    Code.INVALID_VALUE, f"{path}.{key}",
                    f"'{key}' applies to numbers, and {kpi.agg}({kpi.field}) is not one",
                    hint=f"drop '{key}'"))
    return errors


def _table_errors(table: Table, df: pd.DataFrame, path: str) -> list[SpecError]:
    errors: list[SpecError] = []
    seen: set[str] = set()
    for i, name in enumerate(table.columns or []):
        errors += _column(name, df, f"{path}.columns[{i}]")
        if name in seen:
            errors.append(SpecError(Code.INVALID_VALUE, f"{path}.columns[{i}]",
                                    f"{name!r} is listed twice"))
        seen.add(name)
    if table.columns is None and df.columns.duplicated().any():
        errors.append(SpecError(Code.INVALID_VALUE, f"{path}.columns",
                                "the DataFrame has duplicated column names",
                                hint="name the columns to show, or rename them"))
    order = data.sort_spec(table, list(df.columns))
    if order:
        column = _column(order[0], df, f"{path}.sort")
        if column:
            return errors + column
        try:
            df[order[0]].sort_values()
        except TypeError:
            errors.append(SpecError(Code.TYPE_MISMATCH, f"{path}.sort",
                                    f"'{order[0]}' mixes values that cannot be ordered"))
    return errors
