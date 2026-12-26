"""Contract + DataFrame -> a Vega-Lite specification.

The second output of the library, and it shares everything with the first up to
the drawing: the same `resolve`, the same plot frame, the same colors, bins and
box statistics. Every number Vega receives is final. The spec asks it for no
filter, aggregate, bin, stack or sort, so the interactive chart cannot disagree
with the PNG about the data — only about how a mark looks.

What has no faithful Vega-Lite form (violins, renderers registered by an
extension) is a `SpecErrorGroup`, never an approximation.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..api import resolve
from ..binding.errors import Code, SpecError, SpecErrorGroup
from ..render import driver
from ..render import layers as layering
from ..render.base import RenderContext
from ..render.registry import _BUILTIN, get_renderer
from ..theme import themes
from ..transform.pipeline import build_layer_frames, build_plot_frame
from . import _theme
from ._marks import BUILDERS, Part, View, layer_parts, reference_parts
from ._values import labels_for

#: The Vega-Lite version current Streamlit bundles. Nothing used here is newer
#: than 5.0, so older renderers draw it too.
SCHEMA_URL = "https://vega.github.io/schema/vega-lite/v6.json"

#: The most marks (rows of inline data) one spec may carry. A browser draws far
#: beyond this badly, and the JSON alone runs to several megabytes.
MAX_MARKS = 50_000


def to_vega_lite(spec: Any, df: pd.DataFrame, *, transparent: bool | None = None,
                 max_marks: int = MAX_MARKS) -> dict:
    """A complete Vega-Lite spec with the data inline, ready to `json.dumps`.

    `style` is honoured (titles, labels, legend, palette, theme, `figsize` as
    pixels, grid, stacking, orientation, annotations, reference lines); of
    `output` only `transparent` applies, which the argument overrides.

    Raises `SpecErrorGroup` when the contract cannot be executed, when the
    chart type has no Vega-Lite form, or when it needs more than `max_marks`
    marks.
    """
    bound = resolve(spec, df)
    _check_representable(bound)
    pf = build_plot_frame(bound)
    if bound.viz_type not in ("hist", "box"):  # these two summarize their rows
        _check_size(len(pf), max_marks)

    style = bound.style
    frames = build_layer_frames(bound, pf)
    pf = driver._series_labels(bound, pf)
    mode = themes.mode_of(style.theme)
    ctx = RenderContext.build(bound, pf, mode)
    facets = driver._facet_values(pf)
    facet = bound.spec.encoding.facet
    names = labels_for(facets, None)

    views = []
    for value in facets or [None]:
        sub = pf if value is None else pf[pf["facet"] == value]
        view = View(ctx.subset(sub), frames)
        parts = BUILDERS[bound.viz_type](view)
        parts += reference_parts(view)
        right = []
        if bound.layers:
            parts, right = layer_parts(view, parts, frames)
        views.append((parts, right, None if value is None else
                      (f"{facet.title}: {names[value]}" if facet.title
                       else names[value])))

    _check_size(sum(_count(parts + right) for parts, right, _ in views), max_marks)

    clear = bound.spec.output.transparent if transparent is None else transparent
    chart: dict = {"$schema": SCHEMA_URL, "config": _theme.config(style.theme, clear)}
    title = _title(style)
    if title:
        chart["title"] = title
    width, height = (round(v * _theme.PX_PER_INCH) for v in style.figsize)

    if not facets:
        parts, right, _ = views[0]
        chart.update(width=width, height=height, **_assemble(bound, parts, right))
        return chart

    columns = driver.facet_columns(facet, len(facets))
    rows = -(-len(facets) // columns)
    share_x, share_y = facet.share_x, facet.share_y
    if style.orientation == "horizontal":  # a rotated chart swaps the axes
        share_x, share_y = share_y, share_x
    shared = {axis: "shared" for axis, on in (("x", share_x), ("y", share_y)) if on}
    chart.update(
        columns=columns,
        concat=[{"title": {"text": name, "fontSize": 13, "anchor": "middle"},
                 "width": max(width // columns - 40, 80),
                 "height": max(round(height / max(1, min(2, rows))) - 20, 80),
                 **_assemble(bound, parts, right)}
                for parts, right, name in views],
        # pad: the other autosize modes do not work on a grid of views
        autosize={"type": "pad", "contains": "padding"},
    )
    if shared:
        chart["resolve"] = {"scale": shared}
    return chart


# --------------------------------------------------------------------------


def _refuse(code: str, path: str, message: str, hint: str):
    raise SpecErrorGroup([SpecError(code, path, message, hint=hint)])


def _check_representable(bound) -> None:
    renderer, err = get_renderer(bound.viz_type, bound.spec.backend)
    if renderer is None:
        raise SpecErrorGroup([err])
    supported = ", ".join(BUILDERS)
    if bound.viz_type not in BUILDERS:
        _refuse(Code.RENDERER_NOT_FOUND, "viz_type",
                f"'{bound.viz_type}' has no Vega-Lite output",
                f"use one of: {supported}; or draw it as an image with plot()")
    if renderer is not _BUILTIN.get((bound.viz_type, bound.spec.backend)):
        _refuse(Code.RENDERER_NOT_FOUND, "viz_type",
                f"'{bound.viz_type}' is drawn by a registered renderer, which "
                f"Vega-Lite output cannot reproduce",
                "draw it as an image with plot()")


def _check_size(marks: int, limit: int) -> None:
    if marks > limit:
        _refuse(Code.CARDINALITY_TOO_HIGH, "data",
                f"the chart needs {marks:,} marks, more than the {limit:,} an "
                f"interactive spec carries",
                "aggregate, narrow with data.filters, or draw it as an image "
                "with plot()")


def _count(parts: list[Part]) -> int:
    """Rows of data, each counted once however many marks are drawn from it."""
    return sum({id(p.rows): len(p.rows) for p in parts}.values())


def _title(style) -> dict | None:
    if not style.title and not style.subtitle:
        return None
    title = {"text": style.title or ""}
    if style.subtitle:
        title["subtitle"] = style.subtitle
    return title


def _layered(parts: list[Part]) -> dict:
    """Several marks as one view; data they all share is written once."""
    shared = parts[0].rows if all(p.rows is parts[0].rows for p in parts) else None
    layers = []
    for part in parts:
        layer = {"mark": part.mark, "encoding": part.encoding}
        if shared is None:
            layer = {"data": {"values": part.rows}, **layer}
        layers.append(layer)
    if len(layers) == 1:
        return {"data": {"values": parts[0].rows}, "mark": parts[0].mark,
                "encoding": parts[0].encoding}
    out = {"layer": layers}
    if shared is not None:
        out = {"data": {"values": shared}, **out}
    return out


def _assemble(bound, parts: list[Part], right: list[Part]) -> dict:
    if not right:
        return _layered(parts)
    groups = [_group(parts), _group(right)]
    # as matplotlib: the right side paints over the left, unless that would put
    # its bars over the left side's lines
    on_right = [la.viz_type for la in bound.layers if la.axis == "right"]
    on_left = [bound.viz_type] + [la.viz_type for la in bound.layers
                                  if la.axis == "left"]
    if (not set(on_right) & set(layering.THIN)) and set(on_left) & set(layering.THIN):
        groups.reverse()
    return {"layer": groups, "resolve": {"scale": {"y": "independent"}}}


def _group(parts: list[Part]) -> dict:
    """One side of a two-axis chart: a layer of its own, so it has its own y."""
    out = _layered(parts)
    return out if "layer" in out else {"layer": [out]}
