"""Stage 3: confront the spec with the DataFrame.

This is where the contract meets the real data. Anything that can fail because
of the contract fails here or in schema validation, never inside matplotlib.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ..spec.capabilities import ADDITIVE, CAPABILITIES, Capability
from ..spec.models import Bin, Channel, Spec
from ..theme import palettes
from ..transform import ops
from . import dtypes
from .errors import Code, SpecError, close_matches
from .options import check_options, counts_rows, right_axis, side_by_side

#: Cardinality ceilings. Past these, the chart stops communicating anything.
#: The color one is not cosmetic: hues are assigned in fixed order and never
#: recycled, so the palette is the hard limit on distinguishable series.
MAX_COLOR = palettes.MAX_SERIES
MAX_FACET = 16
MAX_X_DISCRETE = 300
#: Rows or columns a grid of cells can label legibly.
MAX_CELLS_AXIS = 100
#: Distinct dash patterns and marker shapes; past these they repeat.
MAX_STYLE = {"line": 4, "scatter": 6}
#: The most bins `bin.step` may produce, the same ceiling `bin.maxbins` has.
MAX_BINS = 200

#: Aggregations whose result is a number whatever the source column is.
COUNTING = frozenset({"count", "nunique"})


@dataclass
class BoundChannel:
    """A channel already resolved against a concrete column."""

    role: str
    field: str | None
    type: str
    title: str
    aggregate: str | None = None
    bin: Bin | None = None
    time_unit: str | None = None
    scale: str | None = None
    n_unique: int | None = None
    dtype: str | None = None

    @property
    def is_discrete(self) -> bool:
        return self.type in ("nominal", "ordinal")

    @property
    def is_measure(self) -> bool:
        return self.aggregate is not None


@dataclass
class BoundLayer:
    """One entry of `layers`, resolved."""

    viz_type: str
    axis: str
    y: BoundChannel


@dataclass
class BoundSpec:
    """The spec and the data, married and verified."""

    spec: Spec
    frame: pd.DataFrame  # the df with filters already applied
    channels: dict[str, BoundChannel]
    capability: Capability
    needs_aggregation: bool = False
    source_columns: list[str] = field(default_factory=list)
    layers: list[BoundLayer] = field(default_factory=list)

    @property
    def viz_type(self) -> str:
        return self.spec.viz_type

    @property
    def style(self):
        return self.spec.style

    def get(self, role: str) -> BoundChannel | None:
        return self.channels.get(role)

    @property
    def group_roles(self) -> list[str]:
        """Channels that define groups: discrete and without their own aggregate."""
        return [r for r, ch in self.channels.items()
                if not ch.is_measure and r != "size" and ch.field is not None]

    @property
    def measure_roles(self) -> list[str]:
        return [r for r, ch in self.channels.items() if ch.is_measure]


# --------------------------------------------------------------------------


def check_without_data(spec: Spec) -> list[SpecError]:
    """What can be judged from the contract alone."""
    errors = check_options(spec)
    _check_channel_set(spec, CAPABILITIES[spec.viz_type], errors)
    return errors


def bind(spec: Spec, df: pd.DataFrame) -> tuple[BoundSpec | None, list[SpecError]]:
    """Spec × DataFrame -> BoundSpec. Collects every error it finds."""
    errors = check_without_data(spec)
    cap = CAPABILITIES[spec.viz_type]
    columns = list(df.columns)

    # after the filters: a period matches any date inside it, its first day does not
    frame = ops.periods_to_dates(_apply_filters(spec, df, columns, errors))

    channels: dict[str, BoundChannel] = {}
    for role, ch in spec.encoding.items():
        if role == "y" and counts_rows(spec):
            if ch.field is not None and ch.field not in columns:
                errors.append(column_error(ch.field, columns, "encoding.y.field"))
            continue  # the histogram already draws it
        if role not in cap.channels:
            continue  # already reported as CHANNEL_NOT_SUPPORTED
        bound = _bind_channel(role, ch, frame, columns, cap, errors)
        if bound is not None:
            channels[role] = bound
            _check_aggregate_role(spec, cap, bound, errors)
            _check_scale(spec, cap, bound, errors)

    needs_agg = _check_aggregation(spec, cap, channels, frame, errors)
    _check_cardinality(spec, channels, errors)
    _check_limit(spec, cap, channels, errors)
    _check_sort(spec, channels, errors)
    _check_nulls(channels, frame, errors)
    _check_axis_values(spec, cap, channels, errors)
    _check_grid(cap, channels, errors)
    layers = _bind_layers(spec, channels, frame, columns, errors)

    if errors:
        return None, errors
    married = BoundSpec(
        spec=spec, frame=frame, channels=channels, capability=cap,
        needs_aggregation=needs_agg, source_columns=columns, layers=layers,
    )
    errors = _check_drawn(married)
    return (None, errors) if errors else (married, [])


# --------------------------------------------------------------------------


def _check_channel_set(spec: Spec, cap: Capability, errors: list[SpecError]) -> None:
    present = {role for role, _ in spec.encoding.items()}
    if counts_rows(spec):
        present.discard("y")  # the histogram's own bar height
    for role in cap.required:
        if role not in present:
            errors.append(SpecError(
                Code.MISSING_CHANNEL, f"encoding.{role}",
                f"'{spec.viz_type}' needs the '{role}' channel",
                hint=f"'{spec.viz_type}' channels: required {list(cap.required)}, "
                     f"optional {list(cap.optional)}",
            ))
    for role in present - set(cap.channels):
        errors.append(SpecError(
            Code.CHANNEL_NOT_SUPPORTED, f"encoding.{role}",
            f"'{spec.viz_type}' does not support the '{role}' channel",
            hint=f"supported channels: {', '.join(cap.channels)}",
            did_you_mean=close_matches(role, cap.channels),
        ))


def _apply_filters(spec: Spec, df: pd.DataFrame, columns, errors) -> pd.DataFrame:
    """Filters run here rather than later because the duplicate, cardinality
    and empty-result checks have to see the rows that will actually be drawn."""
    usable = []
    for i, f in enumerate(spec.data.filters):
        if f.field not in columns:
            errors.append(column_error(f.field, columns, f"data.filters[{i}].field"))
        elif columns.count(f.field) > 1:
            errors.append(_duplicated(f.field, f"data.filters[{i}].field"))
        else:
            usable.append(f)
    if not usable:
        return df
    try:
        out = ops.apply_filters(df, usable)
    except (TypeError, ValueError) as exc:
        errors.append(SpecError(Code.INVALID_VALUE, "data.filters",
                                f"could not apply the filter: {exc}"))
        return df
    if out.empty and not df.empty:
        worst = max(usable, key=lambda f: ops.rows_removed(df, f))
        errors.append(SpecError(
            Code.EMPTY_RESULT, "data.filters",
            "the filters leave zero rows",
            hint=f"the filter on '{worst.field}' ({worst.op}) removes "
                 f"{ops.rows_removed(df, worst)} of {len(df)} rows",
        ))
    return out


def _bind_channel(role, ch: Channel, frame, columns, cap, errors) -> BoundChannel | None:
    if ch.field is None:  # only valid with aggregate="count"
        for key in ("bin", "time_unit"):
            if getattr(ch, key) is not None:
                errors.append(SpecError(
                    Code.INVALID_VALUE, f"encoding.{role}.{key}",
                    f"'{key}' needs a 'field' to work on", hint=f"drop '{key}'"))
        if not cap.accepts_type(role, "quantitative"):
            errors.append(SpecError(
                Code.TYPE_MISMATCH, f"encoding.{role}",
                f"a count is a number, which '{role}' of '{cap_name(cap)}' "
                f"does not accept",
                hint=f"'{role}' accepts: {', '.join(cap.accepts.get(role, ()))}"))
            return None
        return BoundChannel(role=role, field=None, type="quantitative",
                            title=ch.title or "count", aggregate="count",
                            scale=ch.scale)

    if ch.field not in columns:
        errors.append(column_error(ch.field, columns, f"encoding.{role}.field"))
        return None

    if columns.count(ch.field) > 1:
        errors.append(_duplicated(ch.field, f"encoding.{role}.field"))
        return None
    series = frame[ch.field]
    if ch.aggregate != "count" and not dtypes.is_hashable(series):
        errors.append(SpecError(
            Code.TYPE_MISMATCH, f"encoding.{role}.field",
            f"'{ch.field}' holds lists or objects, which cannot be drawn",
            hint="flatten the column first, or `count` its rows"))
        return None
    inferred = dtypes.infer_type(series)

    # a channel's type describes what gets drawn, not the source column:
    # counting text produces numbers
    if ch.aggregate in COUNTING:
        ctype = "quantitative"
        if ch.type and ch.type != "quantitative":
            errors.append(SpecError(
                Code.TYPE_MISMATCH, f"encoding.{role}.type",
                f"{ch.aggregate!r} produces a number, not a {ch.type!r} channel",
                hint="drop 'type' to let it be inferred, or declare 'quantitative'",
            ))
            return None
    else:
        ctype = ch.type or inferred
        if ch.type and not dtypes.is_compatible(ch.type, series):
            errors.append(SpecError(
                Code.TYPE_MISMATCH, f"encoding.{role}.type",
                f"'{ch.field}' is {series.dtype}, it cannot be treated as {ch.type!r}",
                hint=f"valid types for that column: "
                     f"{', '.join(dtypes.allowed_types(series))}",
            ))
            return None

    if ch.bin is not None:
        if not _check_bin(role, ch, series, inferred, cap, errors):
            return None
        ctype = "temporal" if inferred == "temporal" else "quantitative"
    if ch.time_unit is not None and inferred != "temporal":
        errors.append(SpecError(
            Code.TYPE_MISMATCH, f"encoding.{role}.time_unit",
            f"'{ch.field}' is not a temporal column ({series.dtype})",
            hint="convert it with pd.to_datetime before using time_unit",
        ))
        return None

    if not cap.accepts_type(role, ctype):
        allowed = cap.accepts.get(role, ())
        errors.append(SpecError(
            Code.TYPE_MISMATCH, f"encoding.{role}",
            f"'{cap_name(cap)}' does not accept a {ctype!r} '{role}' channel "
            f"(column '{ch.field}')",
            hint=f"'{role}' accepts: {', '.join(allowed)}",
        ))
        return None

    if ch.aggregate and not dtypes.aggregate_is_valid(ch.aggregate, series):
        errors.append(SpecError(
            Code.AGGREGATE_INVALID, f"encoding.{role}.aggregate",
            f"cannot apply {ch.aggregate!r} to '{ch.field}' ({series.dtype})",
            hint=f"valid aggregates for that column: "
                 f"{', '.join(dtypes.valid_aggregates(series))}",
        ))
        return None

    bound = BoundChannel(
        role=role, field=ch.field, type=ctype,
        title=ch.title or _default_title(ch),
        aggregate=ch.aggregate, bin=ch.bin, time_unit=ch.time_unit, scale=ch.scale,
        dtype=str(series.dtype),
    )
    # counted on what gets drawn: two years of days bucketed by year are two
    # series, not seven hundred. A missing color or facet is one more category.
    if ch.aggregate != "count":  # which needs no comparable values
        bound.n_unique = int(_derived(series, bound, cap).nunique(
            dropna=role not in ("color", "facet", "style")))
    return bound


def _derived(series: pd.Series, ch: BoundChannel, cap: Capability) -> pd.Series:
    """A column as the transform stage will leave it."""
    if ch.time_unit:
        series = ops.apply_time_unit(series, ch.time_unit)
    if ch.bin is not None and not (ch.role == "x" and cap_name(cap) == "hist"):
        series = ops.apply_bin(series, ch.bin)
    return series


def _check_bin(role, ch: Channel, series, inferred, cap, errors) -> bool:
    path = f"encoding.{role}.bin"
    if ch.time_unit is not None:
        errors.append(SpecError(Code.INVALID_VALUE, path,
                                "'bin' and 'time_unit' both bucket the column",
                                hint="keep one of them"))
        return False
    # a histogram bins at drawing time, which dates survive; midpoints they do not
    if (inferred == "temporal" and cap_name(cap) == "hist" and role == "x"
            and ch.bin.step is None):
        return True
    if (not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)):
        errors.append(SpecError(
            Code.TYPE_MISMATCH, path,
            f"'{ch.field}' is {series.dtype}; only numbers can be binned",
            hint="for dates use time_unit" if inferred == "temporal" else "drop 'bin'",
        ))
        return False
    if ch.bin.step is not None and series.notna().any():
        ceiling = ch.bin.maxbins if "maxbins" in ch.bin.model_fields_set else MAX_BINS
        span = float(series.max() - series.min())
        # one more than span/step can be needed to reach the aligned edges
        count = span / ch.bin.step
        if count <= ceiling:
            count = len(ops.bin_edges(series, ch.bin)) - 1
        if count > ceiling:
            errors.append(SpecError(
                Code.INVALID_VALUE, f"{path}.step",
                f"a step of {ch.bin.step:g} cuts '{ch.field}' into about "
                f"{count:,.0f} bins, more than the {ceiling} allowed",
                hint=f"use a step of at least {span / max(ceiling - 1, 1):.3g}",
            ))
            return False
    return True


def _check_aggregate_role(spec, cap, ch: BoundChannel, errors) -> None:
    """Only a measure can be aggregated, and only on a chart that aggregates.

    Anywhere else the aggregate takes a grouping key away, or collapses the
    very distribution the chart is there to show.
    """
    if ch.aggregate is None or (cap.aggregates and ch.role == cap.measure):
        return
    hint = (f"put the aggregate on '{cap.measure}'" if cap.aggregates else
            "drop 'aggregate'; to draw aggregated values use a 'bar' or 'line'")
    errors.append(SpecError(
        Code.AGGREGATE_INVALID, f"encoding.{ch.role}.aggregate",
        f"'{spec.viz_type}' cannot aggregate the '{ch.role}' channel",
        hint=hint,
    ))


def _check_scale(spec, cap, ch: BoundChannel, errors) -> None:
    if ch.scale in (None, "linear"):
        return
    path = f"encoding.{ch.role}.scale"
    if ch.role not in ("x", "y"):
        errors.append(SpecError(Code.INVALID_VALUE, path,
                                f"the '{ch.role}' channel has no axis to scale",
                                hint="drop 'scale'; it applies to x and y"))
    elif side_by_side(cap, ch.role):
        errors.append(SpecError(
            Code.INVALID_VALUE, path,
            f"the {ch.role} axis of a '{spec.viz_type}' places categories side by "
            f"side; there is nothing to scale",
            hint="drop 'scale', or scale 'y'" if ch.role == "x" else "drop 'scale'"))
    elif ch.type != "quantitative":
        errors.append(SpecError(
            Code.TYPE_MISMATCH, path,
            f"a {ch.scale!r} scale needs a quantitative channel, and "
            f"'{ch.role}' is {ch.type}", hint="drop 'scale'"))


def _check_aggregation(spec, cap, channels, frame, errors) -> bool:
    """Does this need aggregating, and can it be done?

    If the chart type aggregates and rows repeat for the same combination of
    categories, drawing without aggregating produces a silently wrong figure
    (overlapping bars). That is an error, not a warning.
    """
    if not cap.aggregates or cap.measure not in channels:
        return any(ch.is_measure for ch in channels.values())

    measure = channels[cap.measure]
    if measure.aggregate:
        return True

    keys = {r: ch for r, ch in channels.items()
            if r != cap.measure and ch.field and r != "size"}
    if not keys or frame.empty:
        return False
    # duplicates are looked for after bucketing: distinct days, repeated months
    drawn = pd.DataFrame({r: _derived(frame[ch.field], ch, cap)
                          for r, ch in keys.items()})
    dups = int(drawn.duplicated().sum())
    if not dups:
        return False

    group_fields = [ch.field for ch in keys.values()]
    series = frame[measure.field] if measure.field in frame else None
    valid = dtypes.valid_aggregates(series) if series is not None else ("sum", "mean", "count")
    errors.append(SpecError(
        Code.AGGREGATE_REQUIRED, f"encoding.{cap.measure}.aggregate",
        f"{dups} rows repeat for the same combination of {group_fields}; "
        f"without 'aggregate' the marks would overlap",
        hint=f"add an aggregate; for that column these work: {', '.join(valid)}",
    ))
    return True


def _check_cardinality(spec: Spec, channels, errors) -> None:
    color = spec.encoding.color
    palette = (color.scheme if color is not None else None) or spec.style.palette
    limits = {
        "color": len(palettes.PALETTES.get(palette, palettes.DEFAULT)),
        "facet": MAX_FACET,
        "style": MAX_STYLE.get(spec.viz_type, MAX_COLOR),
    }
    # `data.limit` is deliberately not suggested: it counts x categories
    fixes = {
        "color": "fold the tail into 'Other', filter with data.filters, or split "
                 "with encoding.facet instead",
        "facet": "fold the tail into 'Other' or filter with data.filters",
        "style": "filter with data.filters, or use color or facet instead",
    }
    for role, ceiling in limits.items():
        ch = channels.get(role)
        # a quantitative color goes to a continuous ramp: it is not series
        if ch and ch.type != "quantitative" and ch.n_unique and ch.n_unique > ceiling:
            errors.append(SpecError(
                Code.CARDINALITY_TOO_HIGH, f"encoding.{role}.field",
                f"'{ch.field}' has {ch.n_unique} categories, more than the "
                f"{ceiling} that '{role}' can tell apart",
                hint=fixes[role],
            ))
    _check_scheme(spec, channels, errors)
    x = channels.get("x")
    cap = CAPABILITIES[spec.viz_type]
    if x and x.is_discrete and x.n_unique and not (cap.positional_x and cap.positional_y):
        # a limit brings it under the ceiling only as a stated top-N: without a
        # sort the survivors are just the first names in the alphabet
        kept = spec.data.limit if spec.data.sort is not None else None
        if min(x.n_unique, kept or x.n_unique) > MAX_X_DISCRETE:
            errors.append(SpecError(
                Code.CARDINALITY_TOO_HIGH, "encoding.x.field",
                f"'{x.field}' has {x.n_unique} categories on the x axis",
                hint="keep a top N with data.sort (\"-y\") plus data.limit, "
                     "filter with data.filters, or group with time_unit/bin",
            ))


def _check_scheme(spec: Spec, channels, errors) -> None:
    """`color.scheme` names a palette for series, a ramp for magnitudes."""
    ch = channels.get("color")
    scheme = spec.encoding.color.scheme if spec.encoding.color else None
    if ch is None or scheme is None:
        return
    continuous = ch.type == "quantitative"
    known = palettes.ramp_names() if continuous else tuple(palettes.PALETTES)
    if scheme not in known:
        kind = "color ramp" if continuous else "palette"
        errors.append(SpecError(
            Code.INVALID_VALUE, "encoding.color.scheme",
            f"unknown {kind}: {scheme!r}",
            hint=("'blue' or any matplotlib colormap" if continuous
                  else f"valid values: {', '.join(sorted(known))}"),
            did_you_mean=close_matches(scheme, known),
        ))


def _check_grid(cap: Capability, channels, errors) -> None:
    """Both axes of a grid of cells are categories, and few enough to read."""
    if not (cap.positional_x and cap.positional_y):
        return
    for role in ("x", "y"):
        ch = channels.get(role)
        if ch is None:
            continue
        if ch.type == "quantitative" and ch.bin is None:
            errors.append(SpecError(
                Code.TYPE_MISMATCH, f"encoding.{role}",
                f"'{ch.field}' is continuous; a grid needs categories on '{role}'",
                hint="add 'bin': true, or declare 'type': 'ordinal' to give each "
                     "value its own cell"))
        elif ch.n_unique and ch.n_unique > MAX_CELLS_AXIS:
            errors.append(SpecError(
                Code.CARDINALITY_TOO_HIGH, f"encoding.{role}.field",
                f"'{ch.field}' has {ch.n_unique} categories, more than the "
                f"{MAX_CELLS_AXIS} a grid can label",
                hint="filter with data.filters, or group with time_unit/bin"))


def _check_axis_values(spec: Spec, cap: Capability, channels, errors) -> None:
    """`domain` and reference values against the type of the axis they are on."""
    wanted = []  # (role, path, values)
    for role in ("x", "y"):
        ch = getattr(spec.encoding, role)
        if ch is not None and ch.domain is not None:
            wanted.append((role, f"encoding.{role}.domain",
                           [v for v in ch.domain if v is not None]))
    for i, line in enumerate(spec.style.reference_lines or []):
        wanted.append((line.axis, f"style.reference_lines[{i}].value", [line.value]))

    for role, path, values in wanted:
        if side_by_side(cap, role) or any(e.path == path for e in errors):
            continue  # already refused
        ch = channels.get(role)
        if ch is None and getattr(spec.encoding, role) is not None:
            if not (role == "y" and counts_rows(spec)):
                continue  # the channel itself is reported
        if ch is None and not (role == "y" and spec.viz_type == "hist"):
            if role in cap.required:
                continue  # MISSING_CHANNEL says it
            errors.append(SpecError(
                Code.INVALID_VALUE, path,
                f"there is no '{role}' channel to place this on",
                hint=f"add 'encoding.{role}', or drop it"))
            continue
        kind = ch.type if ch is not None else "quantitative"
        if ch is not None and ch.is_discrete:
            errors.append(SpecError(
                Code.INVALID_VALUE, path,
                f"the {role} axis is categorical ('{ch.field}'); it has no "
                f"continuous range",
                hint="drop it; choose categories with data.filters"))
        elif kind == "temporal" and not all(isinstance(v, str) for v in values):
            errors.append(SpecError(
                Code.TYPE_MISMATCH, path,
                f"the {role} axis holds dates",
                hint="write dates as ISO strings, for example '2024-06-30'"))
        elif kind == "quantitative" and any(isinstance(v, str) for v in values):
            errors.append(SpecError(
                Code.TYPE_MISMATCH, path,
                f"the {role} axis holds numbers", hint="write numbers, not strings"))


def _bind_layers(spec, channels, frame, columns, errors) -> list[BoundLayer]:
    out = []
    x = channels.get("x")
    for i, layer in enumerate(spec.layers or []):
        if layer.y.bin is not None or layer.y.time_unit is not None:
            continue  # already refused: neither applies to a measure
        cap = CAPABILITIES[layer.viz_type]
        found: list[SpecError] = []
        ch = _bind_channel("y", layer.y, frame, columns, cap, found)
        if ch is not None:
            _check_nulls({"y": ch}, frame, found)
            # a scatter draws rows; the others need one value per x
            if (ch.aggregate is None and layer.viz_type != "scatter"
                    and x is not None and x.field and not frame.empty):
                dups = int(_derived(frame[x.field], x, cap).duplicated().sum())
                if dups:
                    valid = dtypes.valid_aggregates(frame[ch.field])
                    found.append(SpecError(
                        Code.AGGREGATE_REQUIRED, "encoding.y.aggregate",
                        f"{dups} rows repeat for the same '{x.field}'; without "
                        f"'aggregate' the marks would overlap",
                        hint=f"add an aggregate; for that column these work: "
                             f"{', '.join(valid)}"))
            out.append(BoundLayer(layer.viz_type, layer.axis, ch))
        errors += [replace(e, path=e.path.replace("encoding.y", f"layers[{i}].y"))
                   for e in found]
    return out


def sort_role(by: str, channels: dict[str, BoundChannel]) -> str | None:
    """The plot-frame column `sort.by` means: a role, the source column of one,
    or its label ("sum(revenue)", "count"). The transform asks here too."""
    if by in channels:
        return by
    for key in ("field", "title"):
        for role, ch in channels.items():
            if getattr(ch, key) == by:
                return role
    return None


def _check_sort(spec: Spec, channels, errors) -> None:
    sort = spec.data.sort
    if sort is None or sort_role(sort.by, channels) is not None:
        return
    # a channel that failed to bind is already reported; do not blame the sort
    if any(e.path.startswith("encoding") for e in errors):
        return
    names = list(channels) + [c.field for c in channels.values() if c.field]
    errors.append(SpecError(
        Code.INVALID_VALUE, "data.sort.by",
        f"cannot sort by {sort.by!r}: no channel draws it",
        hint=f"sort by one of: {', '.join(names)}",
        did_you_mean=close_matches(sort.by, names),
    ))


def _check_nulls(channels, frame, errors) -> None:
    """A column with no values draws nothing, or a row of zeros from `sum`."""
    for role, ch in channels.items():
        if ch.field is None or ch.aggregate == "count" or frame.empty:
            continue
        if frame[ch.field].isna().all():
            errors.append(SpecError(
                Code.EMPTY_RESULT, f"encoding.{role}.field",
                f"'{ch.field}' has no values in the rows to be drawn",
                hint="pick another column, or check data.filters",
            ))


def _check_drawn(bound: BoundSpec) -> list[SpecError]:
    """The checks that can only be made on the values actually drawn.

    It builds the plot frame, so an aggregate is judged by its result: a `sum`
    of mixed signs can be positive everywhere, and a `count` always is.
    """
    # imported late: the pipeline is built on the types defined here
    from ..transform.pipeline import build_layer_frames, build_plot_frame

    pf = build_plot_frame(bound)
    spec, errors = bound.spec, []
    measure = "x" if spec.viz_type == "hist" else (bound.capability.measure or "y")
    if pf.empty or (measure in pf.columns and pf[measure].isna().all()):
        return [SpecError(
            Code.EMPTY_RESULT, f"encoding.{measure}",
            "there is nothing to draw: no row has a value",
            hint="check for missing values; 'std' needs two rows per group",
        )]

    for role in ("x", "y"):
        ch = getattr(spec.encoding, role)
        if ch is None or ch.scale != "log" or role not in pf.columns:
            continue
        bad = int((pf[role].to_numpy(dtype=float) <= 0).sum())
        if bad:
            errors.append(SpecError(
                Code.INVALID_VALUE, f"encoding.{role}.scale",
                f"a log scale cannot show zero or negative values, and {bad} of "
                f"the values drawn on '{role}' are",
                hint="use 'symlog', or filter those values out",
            ))

    _check_in_view(bound, pf, errors)
    if bound.layers:
        _check_drawn_layers(bound, build_layer_frames(bound, pf), errors)

    y = bound.get("y")
    if (spec.style.stacked and "color" in pf.columns and y is not None
            and y.aggregate is not None and y.aggregate not in ADDITIVE):
        keys = [r for r in ("x", "facet") if r in pf.columns]
        if pf.duplicated(subset=keys).any():  # some bar really has segments
            errors.append(SpecError(
                Code.INVALID_VALUE, "style.stacked",
                f"stacking {y.aggregate!r} values adds up numbers that have no "
                f"total",
                hint="drop 'stacked' to draw them side by side, or aggregate "
                     "with 'sum' or 'count'",
            ))
    return errors


def _in_view(values: pd.Series, domain, from_zero: bool) -> np.ndarray:
    """Which values put something inside `domain`. A mark drawn from zero shows
    as long as any stretch of it does."""
    v = ops.axis_numbers(values)
    lo, hi = (bound if value is None else ops.axis_number(value)
              for value, bound in zip(domain, (-np.inf, np.inf)))
    inside = (v >= lo) & (v <= hi)
    if from_zero:
        inside |= np.maximum(lo, np.minimum(v, 0)) < np.minimum(hi, np.maximum(v, 0))
    return inside


def _check_in_view(bound: BoundSpec, pf: pd.DataFrame, errors) -> None:
    """A domain that leaves every mark outside draws an empty chart."""
    seen, stated = np.ones(len(pf), dtype=bool), []
    for role in ("x", "y"):
        ch = getattr(bound.spec.encoding, role)
        if ch is None or ch.domain is None or role not in pf.columns:
            continue
        seen &= _in_view(pf[role], ch.domain,
                         role == "y" and bound.capability.from_zero)
        stated.append(role)
    if stated and not seen.any():
        errors.append(SpecError(
            Code.EMPTY_RESULT, f"encoding.{stated[-1]}.domain",
            "no value falls inside the domain, so the chart would be empty",
            hint="widen or drop 'domain'"))


def _check_drawn_layers(bound: BoundSpec, frames, errors) -> None:
    right = right_axis(bound.spec)
    base = bound.spec.encoding.y
    for i, (layer, pf) in enumerate(zip(bound.layers, frames)):
        path = f"layers[{i}].y"
        if pf.empty:
            errors.append(SpecError(
                Code.EMPTY_RESULT, path,
                "there is nothing to draw: no x of the base chart has a value",
                hint="check for missing values; 'std' needs two rows per group"))
            continue
        scale, domain = ((right["scale"], right["domain"]) if layer.axis == "right"
                         else (base.scale, base.domain))
        if scale == "log" and (bad := int((pf["y"].to_numpy(float) <= 0).sum())):
            errors.append(SpecError(
                Code.INVALID_VALUE, f"{path}.scale",
                f"a log scale cannot show zero or negative values, and {bad} of "
                f"the values in this layer are",
                hint="use 'symlog', or filter those values out"))
        if domain is not None and not _in_view(
                pf["y"], domain, CAPABILITIES[layer.viz_type].from_zero).any():
            errors.append(SpecError(
                Code.EMPTY_RESULT, f"{path}.domain",
                "no value of this layer falls inside its axis domain",
                hint="widen or drop 'domain', or move the layer to the other axis"))


def limit_role(channels: dict[str, BoundChannel]) -> str | None:
    """The channel whose categories `data.limit` counts: x, else the first one
    drawn from a column. The transform stage asks the same question, here."""
    if "x" in channels and channels["x"].field is not None:
        return "x"
    return next((r for r, ch in channels.items() if ch.field is not None), None)


def _check_limit(spec: Spec, cap: Capability, channels, errors) -> None:
    """`limit` keeps the first N categories, not N rows.

    On a continuous axis every distinct value is a "category", so the limit
    cuts the axis wherever the Nth value happens to fall and the chart still
    looks complete. Asking for 500 points of a scatter drew the lowest 500
    x values: the range stopped well short of the real maximum, without a
    word. Refused unless the cut is one the contract states:
    - charts that draw one mark per row (scatter, hist…) have no categories
      to count, so there is no N that means anything;
    - charts that aggregate do, so there the limit stands as long as a `sort`
      says which end of the axis to keep ("-x": the latest N).
    """
    n = spec.data.limit
    role = limit_role(channels)
    if not n or role is None:
        return
    ch = channels[role]
    if ch.type not in ("quantitative", "temporal") or ch.bin is not None \
            or ch.time_unit is not None:
        return
    thin = ("to show fewer points, sample or filter the DataFrame before "
            "plotting; to show part of the range, use a 'between' filter in "
            "data.filters")
    if not cap.aggregates:
        errors.append(SpecError(
            Code.INVALID_VALUE, "data.limit",
            f"'limit' keeps the first {n} distinct values of '{ch.field}', not "
            f"{n} rows; on a continuous {role} axis in a '{spec.viz_type}' that "
            f"silently cuts the range short",
            hint=f"drop 'limit': {thin}",
        ))
    elif spec.data.sort is None:
        errors.append(SpecError(
            Code.INVALID_VALUE, "data.limit",
            f"with no 'sort', 'limit' keeps the {n} lowest values of "
            f"'{ch.field}' and silently cuts the rest of the {role} axis",
            hint=f"add a 'sort' that says which {n} to keep (\"-x\" for the "
                 f"last {n}, \"-y\" for the top {n}), or drop 'limit': {thin}",
        ))


def column_error(name: str, columns, path: str) -> SpecError:
    return SpecError(
        Code.COLUMN_NOT_FOUND, path,
        f"column {name!r} is not in the DataFrame",
        hint="use one of the columns returned by describe_dataframe(df)",
        did_you_mean=close_matches(name, columns),
    )


def _duplicated(name: str, path: str) -> SpecError:
    return SpecError(
        Code.INVALID_VALUE, path,
        f"the DataFrame has several columns called {name!r}",
        hint="rename them before plotting")


def _default_title(ch: Channel) -> str:
    base = ch.field or "count"
    if ch.aggregate == "count":
        return "count"
    if ch.aggregate:
        return f"{ch.aggregate}({base})"
    return base


def cap_name(cap: Capability) -> str:
    for name, c in CAPABILITIES.items():
        if c is cap:
            return name
    return "?"
