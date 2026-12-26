"""The half of stage 3 that needs no data: can these options be honoured?

The rule, here and in `binder`, is that nothing in a contract is silently
ignored. An option is either drawn or reported. The one allowance is a no-op
that leaves the reader looking at the chart they would have got anyway —
`stacked` on bars with a single series, `legend: "right"` with nothing to put
in it, `scale: "linear"` — because a contract that is redundant is not wrong,
and models write those all the time.
"""

from __future__ import annotations

from ..spec.capabilities import CAPABILITIES, LAYER_BASES, Capability
from ..spec.models import Spec
from ..theme import PALETTES, THEMES
from ..transform import ops
from .errors import Code, SpecError, close_matches


def check_options(spec: Spec) -> list[SpecError]:
    """Every option this viz_type and backend cannot honour."""
    errors: list[SpecError] = []
    _check_names(spec, errors)
    _check_style(spec, errors)
    _check_hist_count(spec, errors)
    _check_domains(spec, errors)
    _check_reference_lines(spec, errors)
    _check_layers(spec, errors)

    if min(spec.style.figsize) <= 0:
        errors.append(SpecError(
            Code.INVALID_VALUE, "style.figsize",
            "width and height must be positive",
            hint="[width, height] in inches, for example [10, 6]",
        ))
    size = spec.encoding.size
    if size is not None:
        if min(size.range) < 0:
            errors.append(SpecError(Code.INVALID_VALUE, "encoding.size.range",
                                    "marker areas cannot be negative",
                                    hint="[min, max] in points², for example [20, 320]"))
        if size.title is not None:
            errors.append(SpecError(
                Code.INVALID_VALUE, "encoding.size.title",
                "size has no legend title of its own, so this would not be shown",
                hint="drop 'title'; say what the size means in style.subtitle",
            ))
    return errors


def counts_rows(spec: Spec) -> bool:
    """A histogram that spells out its own bar height: `y: count`.

    Vega-Lite writes every histogram that way, and it is correct, so it is
    accepted as the no-op it is. Its title and scale still apply.
    """
    y = spec.encoding.y
    return spec.viz_type == "hist" and y is not None and y.aggregate == "count"


# --------------------------------------------------------------------------


def _unknown(path: str, what: str, name: str, known) -> SpecError:
    return SpecError(
        Code.INVALID_VALUE, path, f"unknown {what}: {name!r}",
        hint=f"valid values: {', '.join(sorted(known))}",
        did_you_mean=close_matches(name, known),
    )


def _check_names(spec: Spec, errors: list[SpecError]) -> None:
    if spec.style.theme not in THEMES:
        errors.append(_unknown("style.theme", "theme", spec.style.theme, THEMES))
    if spec.style.palette not in PALETTES:
        errors.append(_unknown("style.palette", "palette", spec.style.palette, PALETTES))


def _types_that(flag: str) -> str:
    return ", ".join(n for n, c in CAPABILITIES.items() if getattr(c, flag))


def _check_style(spec: Spec, errors: list[SpecError]) -> None:
    cap, style, viz = CAPABILITIES[spec.viz_type], spec.style, spec.viz_type

    def refuse(path, message, hint):
        errors.append(SpecError(Code.INVALID_VALUE, path, message, hint=hint))

    if style.stacked and not cap.stacks:
        refuse("style.stacked", f"'{viz}' cannot be stacked",
               f"drop 'stacked', or use one of: {_types_that('stacks')}")
    elif (style.stacked and spec.backend == "seaborn" and viz == "bar"
          and spec.encoding.color is not None):
        refuse("style.stacked", "the seaborn backend does not stack bars",
               "set backend to 'matplotlib', or drop 'stacked'")
    if style.orientation == "horizontal" and not cap.orients:
        refuse("style.orientation", f"'{viz}' cannot be drawn horizontally",
               f"drop 'orientation', or use one of: {_types_that('orients')}")
    if style.annotate and not cap.annotates:
        refuse("style.annotate", f"'{viz}' marks are not annotated with values",
               f"drop 'annotate', or use one of: {_types_that('annotates')}")


def _check_hist_count(spec: Spec, errors: list[SpecError]) -> None:
    y = spec.encoding.y
    if spec.viz_type != "hist" or y is None or y.aggregate is None:
        return
    if y.aggregate != "count":
        errors.append(SpecError(
            Code.AGGREGATE_INVALID, "encoding.y.aggregate",
            f"a histogram's height is the number of rows; it cannot be "
            f"{y.aggregate!r}",
            hint="drop 'y'; to draw an aggregated value per bin, use a 'bar' "
                 "with 'bin' on x",
        ))
        return
    for key in ("bin", "time_unit"):
        if getattr(y, key) is not None:
            errors.append(SpecError(
                Code.INVALID_VALUE, f"encoding.y.{key}",
                f"'{key}' does nothing to a count of rows",
                hint=f"drop '{key}'; bins belong on x",
            ))


# --------------------------------------------------------------------------
# Axis ranges and reference lines
# --------------------------------------------------------------------------


def side_by_side(cap: Capability, role: str) -> bool:
    """Whether the `role` axis places categories rather than measuring."""
    return (role == "x" and cap.positional_x) or (role == "y" and cap.positional_y)


def _check_domains(spec: Spec, errors: list[SpecError]) -> None:
    cap = CAPABILITIES[spec.viz_type]
    for role, ch in spec.encoding.items():
        if ch.domain is None:
            continue
        path = f"encoding.{role}.domain"
        if role not in ("x", "y"):
            errors.append(SpecError(
                Code.INVALID_VALUE, path, f"the '{role}' channel has no axis",
                hint="drop 'domain'; it applies to x and y"))
        elif side_by_side(cap, role):
            errors.append(SpecError(
                Code.INVALID_VALUE, path,
                f"the {role} axis of a '{spec.viz_type}' places categories side "
                f"by side; it has no range",
                hint="drop 'domain'; choose what is shown with data.filters"))
        else:
            _check_domain(ch.domain, path, ch.scale,
                          cap.from_zero and role == "y", errors)
    y = spec.encoding.y
    if (spec.viz_type == "hist" and y is not None and y.domain is not None
            and isinstance(y.domain[1], (int, float)) and y.domain[1] <= 0):
        errors.append(SpecError(
            Code.INVALID_VALUE, "encoding.y.domain",
            "the bars of a histogram count rows; none would be visible",
            hint="give a positive maximum, or null"))


def _check_domain(domain, path: str, scale, from_zero: bool, errors) -> None:
    """The parts of a `domain` that can be judged without the data."""

    def refuse(message, hint):
        errors.append(SpecError(Code.INVALID_VALUE, path, message, hint=hint))

    given = [v for v in domain if v is not None]
    if len({isinstance(v, str) for v in given}) > 1:
        return refuse("'domain' mixes a number and a date",
                      "use two numbers, or two ISO dates such as '2024-01-31'")
    try:
        lo, hi = (None if v is None else ops.axis_number(v) for v in domain)
    except ValueError:
        return refuse(f"'domain' takes numbers or ISO dates, not {domain!r}",
                      "[min, max], either may be null; dates as 'YYYY-MM-DD'")
    if lo is not None and hi is not None and lo >= hi:
        return refuse("'domain' is [min, max] and min has to be below max",
                      "swap the two values; there are no inverted axes")
    if scale == "log" and any(isinstance(v, (int, float)) and v <= 0 for v in given):
        return refuse("a log axis has no zero or negative values",
                      "use positive bounds or null, or scale 'symlog'")
    if from_zero and ((lo is not None and lo > 0) or (hi is not None and hi < 0)):
        refuse("bars and areas are drawn from zero, and this domain cuts zero off, "
               "which would exaggerate the differences",
               "include 0 (for example [0, max]), leave that bound null, or use a "
               "'line' or 'scatter' to zoom in")


def _check_reference_lines(spec: Spec, errors: list[SpecError]) -> None:
    cap = CAPABILITIES[spec.viz_type]
    for i, line in enumerate(spec.style.reference_lines or []):
        path, role = f"style.reference_lines[{i}]", line.axis

        def refuse(key, message, hint, path=path):
            errors.append(SpecError(Code.INVALID_VALUE, f"{path}.{key}",
                                    message, hint=hint))

        if side_by_side(cap, role):
            refuse("axis", f"the {role} axis of a '{spec.viz_type}' places "
                           f"categories side by side; there is no value to mark",
                   "drop the line, or draw it on the measure axis")
            continue
        try:
            value = ops.axis_number(line.value)
        except ValueError:
            refuse("value", f"not a number or an ISO date: {line.value!r}",
                   "for example 100, or '2024-06-30' on a date axis")
            continue
        ch = getattr(spec.encoding, role)
        if ch is None:
            continue
        if ch.scale == "log" and not isinstance(line.value, str) and value <= 0:
            refuse("value", "a log axis has no zero or negative values",
                   "use a positive value, or scale 'symlog'")
        if ch.domain is not None and _outside(line.value, value, ch.domain):
            refuse("value", f"{line.value!r} is outside the {role} domain, so the "
                            f"line would not be visible",
                   f"widen 'encoding.{role}.domain' or drop the line")


def _outside(raw, value: float, domain) -> bool:
    for bound, below in zip(domain, (True, False)):
        if bound is None or isinstance(bound, str) != isinstance(raw, str):
            continue  # a kind mismatch is reported against the column's type
        try:
            limit = ops.axis_number(bound)
        except ValueError:
            continue
        if (value < limit) if below else (value > limit):
            return True
    return False


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------


def _check_layers(spec: Spec, errors: list[SpecError]) -> None:
    """What `layers` cannot be combined with."""
    layers = spec.layers
    if not layers:
        return

    def refuse(path, message, hint, code=Code.INVALID_VALUE):
        errors.append(SpecError(code, path, message, hint=hint))

    if spec.viz_type not in LAYER_BASES:
        refuse("layers", f"layers cannot be drawn over a '{spec.viz_type}'",
               f"the base viz_type must be one of: {', '.join(LAYER_BASES)}")
    if spec.backend != "matplotlib":
        refuse("layers", f"the {spec.backend} backend does not draw layers",
               "set backend to 'matplotlib', or drop 'layers'")
    for role in ("color", "style", "facet"):
        if getattr(spec.encoding, role) is not None:
            refuse(f"encoding.{role}",
                   f"'{role}' cannot be combined with 'layers' in this version",
                   f"drop '{role}' or drop 'layers'", Code.CHANNEL_NOT_SUPPORTED)
    if spec.style.orientation == "horizontal":
        refuse("style.orientation", "layered charts are vertical only",
               "drop 'orientation' or drop 'layers'")
    palette = PALETTES.get(spec.style.palette)
    if palette is not None and 1 + len(layers) > len(palette):
        refuse("layers", f"the '{spec.style.palette}' palette has {len(palette)} "
               f"colors and the chart needs {1 + len(layers)}",
               "drop a layer or use the 'default' palette")

    base = spec.encoding.y
    for i, layer in enumerate(layers):
        for key in ("bin", "time_unit"):
            if getattr(layer.y, key) is not None:
                refuse(f"layers[{i}].y.{key}", f"'{key}' does nothing to a measure",
                       f"drop '{key}'; layers share the base chart's x")
        if layer.axis == "left":  # the base chart owns the left axis
            for key in ("scale", "domain"):
                value = getattr(layer.y, key)
                if value is not None and value != getattr(base, key, None):
                    refuse(f"layers[{i}].y.{key}",
                           f"the left axis takes its '{key}' from encoding.y",
                           f"move '{key}' to encoding.y, or set 'axis': 'right'")

    left_bars = any(la.axis == "left" and CAPABILITIES[la.viz_type].from_zero
                    for la in layers)
    if (left_bars and base is not None and base.domain is not None
            and not CAPABILITIES[spec.viz_type].from_zero):
        _check_domain(base.domain, "encoding.y.domain", base.scale, True, errors)

    right = [(i, la) for i, la in enumerate(layers) if la.axis == "right"]
    for key in ("scale", "domain"):
        stated = [(i, getattr(la.y, key)) for i, la in right
                  if getattr(la.y, key) is not None]
        for i, value in stated[1:]:
            if value != stated[0][1]:
                refuse(f"layers[{i}].y.{key}",
                       f"the layers on the right axis ask for different '{key}'",
                       f"one axis has one {key}; state it on one layer")
    shared = right_axis(spec)
    for i, layer in right:
        if layer.y.domain is not None:
            _check_domain(layer.y.domain, f"layers[{i}].y.domain", shared["scale"],
                          shared["from_zero"], errors)


def right_axis(spec: Spec) -> dict:
    """The one scale and domain of the right axis, gathered from its layers."""
    right = [la for la in spec.layers or [] if la.axis == "right"]
    return {
        "scale": next((la.y.scale for la in right if la.y.scale), None),
        "domain": next((la.y.domain for la in right if la.y.domain), None),
        "from_zero": any(CAPABILITIES[la.viz_type].from_zero for la in right),
    }
