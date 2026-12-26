"""One builder per chart type: plot frame -> marks.

A `View` is one set of axes (the chart, or one facet). It hands out the channel
definitions, so that every mark on it names the same scale, title and order.
Where matplotlib computes something while drawing — bin edges, box statistics,
stacks, marker areas, the order of a heatmap — the same function is called here
and its result is written into the data.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.cbook import boxplot_stats

from ..binding.options import right_axis, side_by_side
from ..render import driver
from ..render import layers as layering
from ..render.base import RenderContext, palette_of
from ..render.mpl import _shared as sh
from ..render.mpl.distribution import hist_edges
from ..render.mpl.heatmap import _ink, _order
from ..render.mpl.scatter import DEFAULT_SIZE, ScatterRenderer
from ..spec.capabilities import CAPABILITIES
from ..theme import palettes, themes
from . import _theme
from ._values import MS_PER_DAY, clean, date_labels, labels_for, millis, number_millis

#: `DASHES` and `MARKERS` of the matplotlib renderers, as Vega writes them.
DASHES = ([1, 0], [6, 4], [8, 3, 2, 3], [2, 3])
SHAPES = ("circle", "square", "triangle-up", "diamond", "triangle-down", "cross")


@dataclass
class Part:
    rows: list
    mark: dict
    encoding: dict


class View:
    def __init__(self, ctx: RenderContext, frames: list[pd.DataFrame] | None = None):
        self.ctx = ctx
        self.frames = frames or []
        self.bound = bound = ctx.bound
        self.style = bound.style
        self.horizontal = self.style.orientation == "horizontal"
        self.ink = _theme.inks(self.style.theme)
        x = bound.get("x")
        #: share of each category's band left empty; None: Vega's own
        bars = "bar" in [bound.viz_type, *(la.viz_type for la in bound.layers)]
        self.band_gap: float | None = 0.2 if bars else None
        #: whether x places categories side by side rather than measuring
        self.categorical = x is None or x.is_discrete or bound.capability.positional_x
        self.temporal = x is not None and x.type == "temporal"
        self.xlabel, self.ylabel = driver._label(bound, "x", self.style.x_label), \
            driver._label(bound, "y", self.style.y_label)
        if x is None:  # a box plot of one column: a single unnamed category
            self.categories = {None: bound.get("y").title}
        elif self.categorical:
            values = sh.categories(ctx.x_values(), "x")
            self.categories = labels_for(values, x)
        else:
            self.categories = {}
        self.series = labels_for(ctx.series, None)
        self.styles = labels_for(sh.categories(ctx.full, "style"), None)

    @property
    def from_zero(self) -> bool:
        """Whether anything read on the left axis has to start at zero."""
        return self.bound.capability.from_zero or any(
            CAPABILITIES[la.viz_type].from_zero
            for la in self.bound.layers if la.axis == "left")

    @cached_property
    def floor(self) -> float | None:
        """Where bars start on a log axis, which has no zero to start from: one
        place for every facet and layer, or their lengths would not compare."""
        y = self.bound.spec.encoding.y
        if y is None or y.scale != "log":
            return None
        return _floor_of([self.ctx.full["y"]] + [
            f["y"] for la, f in zip(self.bound.layers, self.frames) if la.axis == "left"])

    # -- where things go -----------------------------------------------------

    def screen(self, role: str) -> str:
        """The Vega channel a contract's x or y is drawn along."""
        return {"x": "y", "y": "x"}[role] if self.horizontal else role

    def _grid(self, role: str) -> bool:
        cap = self.bound.capability
        if cap.positional_x and cap.positional_y:
            return False
        return self.style.grid in (role, "both")

    def _scale(self, role: str) -> dict:
        """`scale` and `domain` as the contract states them."""
        ch = getattr(self.bound.spec.encoding, role)
        if ch is None:
            return {}
        return scale_of(ch.scale, ch.domain)

    def category(self, field: str = "x", role: str = "x", values=None,
                 title: str | None = None) -> dict:
        labels = list(self.categories.values()) if values is None else values
        title = (self.xlabel if role == "x" else self.ylabel) if title is None else title
        out = {"field": field, "type": "nominal", "title": title or None,
               "scale": {"domain": labels}, "axis": {"grid": False}}
        gap = self.band_gap
        if gap is not None:
            out["scale"].update(paddingInner=gap, paddingOuter=gap / 2)
        if self.screen(role) == "x":
            crowded = len(labels) > 8 or max((len(s) for s in labels), default=0) > 8
            out["axis"]["labelAngle"] = -30 if crowded else 0
        return out

    def position(self, field: str = "x") -> dict:
        """The x channel: categories, dates or numbers."""
        if self.categorical:
            return self.category(field)
        scale = self._scale("x")
        axis = {"grid": self._grid("x")}
        if self.temporal:
            scale["type"] = "utc"
            return {"field": field, "type": "temporal", "title": self.xlabel or None,
                    "scale": scale, "axis": axis}
        scale.setdefault("zero", False)
        return {"field": field, "type": "quantitative", "title": self.xlabel or None,
                "scale": scale, "axis": axis}

    def measure(self, field: str = "y") -> dict:
        scale = self._scale("y")
        scale["zero"] = self.from_zero and scale.get("type") != "log"
        axis = {"grid": self._grid("y")}
        compact(axis, self.ctx.full.get("y"))
        return {"field": field, "type": "quantitative", "title": self.ylabel or None,
                "scale": scale, "axis": axis, "stack": None}

    def stacked_measure(self, rows: list[dict]) -> dict:
        """The y channel of stacked parts, whose totals decide the notation."""
        out = self.measure("_y1")
        compact(out["axis"], pd.Series([r[k] for r in rows for k in ("_y0", "_y1")],
                                       dtype=float))
        return out

    @property
    def clips(self) -> bool:
        return any(ch.domain is not None for _, ch in self.bound.spec.encoding.items())

    def mark(self, kind: str, **props) -> dict:
        if self.clips:
            props.setdefault("clip", True)
        return {"type": kind, **props}

    # -- color and tooltips --------------------------------------------------

    def legend(self, entries: int) -> dict | None:
        """Matplotlib's rule: only with two or more series, above up to four."""
        placement = self.style.legend
        if placement == "none" or entries < 2:
            return None
        if placement == "auto":
            placement = "top" if entries <= driver.LEGEND_INLINE_MAX else "right"
        return {"orient": placement}

    def color(self, encoding: dict) -> None:
        """Add the categorical color channel, if the chart has series."""
        if not self.ctx.has_color:
            return
        encoding["color"] = {
            "field": "color", "type": "nominal",
            "title": driver._legend_title(self.bound),
            "scale": {"domain": list(self.series.values()),
                      "range": [self.ctx.colors[s] for s in self.series]},
            "legend": self.legend(len(self.series)),
        }

    def fill(self) -> dict:
        """The mark color when no channel decides it."""
        return {} if self.ctx.has_color else {"color": self.ctx.base_color()}

    def tooltip(self, *extra: tuple[str, str]) -> list[dict]:
        """(field, title) pairs, after one entry per channel of the contract."""
        out = []
        for role in ("x", "y", "color", "size", "style", "facet"):
            ch = self.bound.get(role)
            if ch is None:
                continue
            title = {"x": self.xlabel, "y": self.ylabel}.get(role) or ch.title
            field = "x_label" if role == "x" and self.temporal \
                and not self.categorical else role
            numeric = ch.type == "quantitative" and not (role == "x" and self.categorical)
            out.append({"field": field, "title": title,
                        "type": "quantitative" if numeric else "nominal"})
        out += [{"field": f, "title": t, "type": "quantitative"} for f, t in extra]
        return out

    # -- rows ----------------------------------------------------------------

    def rows(self, pf: pd.DataFrame) -> list[dict]:
        """The plot frame as records, every value ready for JSON."""
        columns: dict[str, list] = {}
        for role in pf.columns:
            values = pf[role]
            if role == "x" and self.categorical:
                columns["x"] = [self.categories[v] for v in values]
            elif role == "x" and self.temporal:
                columns["x"] = millis(values)
                columns["x_label"] = date_labels(values)
            elif role == "color" and self.ctx.has_color:
                columns[role] = [self.series[v] for v in values]
            elif role == "style":
                columns[role] = [self.styles[v] for v in values]
            elif pd.api.types.is_datetime64_any_dtype(values):
                columns[role] = date_labels(values)
            else:
                columns[role] = [clean(v) for v in values]
        return [dict(zip(columns, row)) for row in zip(*columns.values())]


def scale_of(kind: str | None, domain) -> dict:
    out: dict = {}
    if kind and kind != "linear":
        out["type"] = kind
        if kind == "symlog":
            out["constant"] = 2  # matplotlib's linthresh
    for key, value in zip(("domainMin", "domainMax"), domain or (None, None)):
        if value is not None:
            out[key] = number_millis(value) if isinstance(value, str) else value
    return out


def compact(axis: dict, values) -> None:
    """650k rather than 650,000, past the magnitude matplotlib switches at."""
    if values is None:
        return
    top = pd.to_numeric(values, errors="coerce").abs().replace(np.inf, np.nan).max()
    if pd.notna(top) and top >= driver.COMPACT_ABOVE:
        # only the large ones: `~s` would write 0.05 as "50m"
        axis["labelExpr"] = ("abs(datum.value) >= 1000"
                             " ? replace(format(datum.value, '~s'), 'G', 'B')"
                             " : format(datum.value, '~g')")


def _finite(rows: list[dict], *fields: str) -> list[dict]:
    return [r for r in rows if all(r.get(f) is not None for f in fields)]


def _decade_below(value: float) -> float:
    """The power of ten strictly under `value`, so that a bar reaching it from
    there has a height even when the value is itself a power of ten."""
    return float(10 ** (np.ceil(np.round(np.log10(value), 9)) - 1))


def _floor_of(columns: list[pd.Series]) -> float | None:
    values = pd.concat(columns).astype(float)
    values = values[(values > 0) & np.isfinite(values)]
    return _decade_below(values.min()) if len(values) else None


def _text(view: View, rows: list, encoding: dict, **props) -> Part:
    keys = [k for k in ("x", "y", "xOffset", "yOffset") if k in encoding]
    channels = {k: encoding[k] for k in keys}
    channels["text"] = {"field": "_text"}
    return Part(rows, view.mark("text", color=view.ink["label"], fontSize=11,
                                **props), channels)


def _point_labels(view: View, rows: list, channels: dict) -> Part:
    for row in rows:
        row["_text"] = sh.fmt_number(row["y"])
    return _text(view, rows, channels, dy=-9, baseline="bottom")


def _stack(view: View, pf: pd.DataFrame, index: list) -> list[dict]:
    """Rows with `_y0`, `_y1` and `_mid`, piled as matplotlib piles them: series
    in order, a missing part as zero, negative parts downwards."""
    stack = sh.Stack(len(index))
    out = []
    for cat, part in view.ctx.groups():
        ys = part.set_index("x")["y"].reindex(index).fillna(0).to_numpy(dtype=float)
        base = stack.push(ys)
        frame = pd.DataFrame({"x": index, "y": ys, "color": cat})
        if "facet" in pf.columns:
            frame["facet"] = pf["facet"].iloc[0]
        rows = view.rows(frame)
        for row, y, b in zip(rows, ys, base):
            row["_y0"], row["_y1"] = clean(float(b)), clean(float(b + y))
            row["_mid"] = clean(float(b + y / 2))
            if view.floor is not None:  # nothing on a log axis is at zero
                for key in ("_y0", "_y1"):
                    row[key] = max(row[key] or 0, view.floor)
        out += rows
    return out


def _segment_labels(view: View, rows: list, encoding: dict,
                    category: str) -> list[Part]:
    """Each part's value inside it, in the ink that reads on its color."""
    measure = view.screen("y")
    channels = {view.screen("x"): encoding[category],
                measure: {**encoding[measure], "field": "_mid"},
                "text": {"field": "_text"}}
    inked: dict[str, list] = {}
    for cat, label in view.series.items():
        inked.setdefault(_ink(view.ctx.colors[cat]), []).extend(
            {**r, "_text": sh.fmt_number(r["y"])}
            for r in rows if r["color"] == label and r["y"])
    return [Part(labelled, view.mark("text", color=ink, fontSize=11,
                                     baseline="middle"), channels)
            for ink, labelled in inked.items()]


# --------------------------------------------------------------------------
# Bars
# --------------------------------------------------------------------------


def bar(view: View) -> list[Part]:
    ctx = view.ctx
    cat_axis, value_axis = view.screen("x"), view.screen("y")
    encoding = {cat_axis: view.category()}
    stacked = view.style.stacked and ctx.has_color
    if stacked:
        rows = _stack(view, ctx.pf, list(view.categories))
        encoding[value_axis] = view.stacked_measure(rows)
        encoding[f"{value_axis}2"] = {"field": "_y0"}
        extra = {"stroke": view.ink["surface"], "strokeWidth": 1}
    else:
        rows = _finite(view.rows(ctx.pf), "y")
        encoding[value_axis] = view.measure()
        if view.floor is not None:
            for row in rows:
                row["_y0"] = view.floor
            encoding[f"{value_axis}2"] = {"field": "_y0"}
        if ctx.has_color:
            encoding[f"{cat_axis}Offset"] = {
                "field": "color", "type": "nominal",
                "scale": {"domain": list(view.series.values())}}
        extra = {}
    view.color(encoding)
    encoding["tooltip"] = view.tooltip()
    parts = [Part(rows, view.mark("bar", **view.fill(), **extra), encoding)]

    if view.style.annotate:
        if stacked:
            parts += _segment_labels(view, rows, encoding, cat_axis)
        else:
            labelled = [{**r, "_text": sh.fmt_number(r["y"])} for r in rows]
            channels = {k: v for k, v in encoding.items()
                        if k in ("x", "y", "xOffset", "yOffset")}
            offset = ({"dx": 4, "align": "left", "baseline": "middle"}
                      if view.horizontal else {"dy": -4, "baseline": "bottom"})
            parts.append(_text(view, labelled, channels, **offset))
    return parts


# --------------------------------------------------------------------------
# Lines and areas
# --------------------------------------------------------------------------


def line(view: View, fill: bool = False) -> list[Part]:
    ctx = view.ctx
    pf = ctx.pf.sort_values("x", kind="stable") if not view.categorical else ctx.pf
    rows = view.rows(pf)
    encoding = {"x": view.position(), "y": view.measure()}
    view.color(encoding)
    if view.styles:
        encoding["strokeDash"] = {
            "field": "style", "type": "nominal", "title": view.bound.get("style").title,
            "scale": {"domain": list(view.styles.values()),
                      "range": [DASHES[i % len(DASHES)]
                                for i in range(len(view.styles))]},
            "legend": view.legend(len(view.styles)),
        }
    encoding["tooltip"] = view.tooltip()

    parts = []
    if fill:
        # an area is one item to a pointer, which would always be told its
        # first row: the points of the line answer instead
        area = {k: v for k, v in encoding.items() if k not in ("strokeDash", "tooltip")}
        if view.styles:
            area["detail"] = {"field": "style"}
        parts.append(Part(rows, view.mark("area", opacity=0.18, **view.fill()), area))
    # the points are what a pointer can hover; they show only where a series
    # has a single value, which a line alone would not draw
    groups = [c for c in ("color", "style") if c in pf.columns]
    alone = len(pf.groupby(groups, dropna=False).size()) if groups else 1
    point = {"opacity": 1 if len(pf) <= alone else 0, "size": 70, "filled": True}
    parts.append(Part(rows, view.mark("line", strokeWidth=2, point=point,
                                      **view.fill()), encoding))
    if view.style.annotate:
        parts.append(_point_labels(view, _finite(rows, "y"), encoding))
    return parts


def area(view: View) -> list[Part]:
    ctx = view.ctx
    if not (view.style.stacked and ctx.has_color):
        return line(view, fill=True)
    index = (sh.categories(ctx.x_values(), "x") if view.categorical
             else sorted(sh.categories(ctx.pf, "x")))
    rows = _stack(view, ctx.pf, index)
    encoding = {"x": view.position(), "y": view.stacked_measure(rows),
                "y2": {"field": "_y0"}}
    view.color(encoding)
    parts = [Part(rows, view.mark("area", opacity=0.9), encoding)]
    # one item per value, for the pointer to find: an area is a single one
    points = {**{k: v for k, v in encoding.items() if k != "y2"},
              "tooltip": view.tooltip()}
    drawn = [row for row in rows if row["y"]]
    parts.append(Part(rows if len(drawn) == len(rows) else drawn,
                      view.mark("point", filled=True, size=70, opacity=0), points))
    if view.style.annotate:
        parts += _segment_labels(view, rows, encoding, "x")
    return parts


# --------------------------------------------------------------------------
# Scatter
# --------------------------------------------------------------------------


def scatter(view: View) -> list[Part]:
    ctx, bound = view.ctx, view.bound
    color_ch = bound.get("color")
    continuous = color_ch is not None and color_ch.type == "quantitative"
    sizes = ScatterRenderer()._sizes(ctx)
    rows = view.rows(ctx.pf)
    if sizes is not None:  # points² on paper are px² here
        for row, area_ in zip(rows, sizes):
            row["_area"] = clean(float(area_))
    needed = ["x", "y"] + ["_area"] * (sizes is not None) + ["color"] * continuous
    rows = _finite(rows, *needed)

    encoding = {"x": view.position(), "y": view.measure()}
    if continuous:
        values = ctx.full["color"].astype(float)
        encoding["color"] = {
            "field": "color", "type": "quantitative",
            "title": view.style.legend_title or color_ch.title,
            "scale": {"domain": [clean(values.min()), clean(values.max())],
                      "range": _theme.ramp(bound.spec.encoding.color.scheme)},
        }
        if view.style.legend == "none":
            encoding["color"]["legend"] = None
    else:
        view.color(encoding)
    if view.styles:
        encoding["shape"] = {
            "field": "style", "type": "nominal", "title": bound.get("style").title,
            "scale": {"domain": list(view.styles.values()),
                      "range": [SHAPES[i % len(SHAPES)]
                                for i in range(len(view.styles))]},
            "legend": view.legend(len(view.styles)),
        }
    if sizes is not None:
        encoding["size"] = {"field": "_area", "type": "quantitative",
                            "scale": None, "legend": None}
    encoding["tooltip"] = view.tooltip()
    props = {"filled": True, "opacity": 1 if continuous else 0.85,
             "stroke": view.ink["surface"], "strokeWidth": 0.8}
    if sizes is None:
        props["size"] = DEFAULT_SIZE
    if not continuous:
        props.update(view.fill())
    return [Part(rows, view.mark("point", **props), encoding)]


# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------


def _with_lines(view: View, low: float, high: float) -> tuple[float, float]:
    """The range of the bins, widened to show any reference line on x. The room
    past a line is measured as the axis draws it: on a log scale a share of the
    plain range would reach below zero."""
    kind = view.bound.spec.encoding.x.scale
    if kind == "log":
        there, back = np.log10, lambda v: 10.0 ** v
    elif kind == "symlog":
        there = lambda v: np.sign(v) * np.log1p(abs(v) / 2)  # noqa: E731
        back = lambda v: np.sign(v) * 2 * np.expm1(abs(v))  # noqa: E731
    else:
        there = back = float
    pad = 0.06 * (there(high) - there(low))
    for line_ in view.style.reference_lines or []:
        if line_.axis == "x":
            at = number_millis(line_.value) if isinstance(line_.value, str) else line_.value
            low = min(low, float(back(there(at) - pad))) if at <= low else low
            high = max(high, float(back(there(at) + pad))) if at >= high else high
    return low, high


def hist(view: View) -> list[Part]:
    ctx = view.ctx
    edges = np.asarray(hist_edges(ctx), dtype=float)
    groups = list(ctx.groups())
    counts = []
    for _, part in groups:
        values = mdates.date2num(part["x"]) if view.temporal else part["x"].to_numpy()
        counts.append(np.histogram(np.asarray(values, dtype=float), bins=edges)[0])

    if view.temporal:
        at = [number_millis(pd.Timestamp(mdates.num2date(e))) for e in edges]
        texts = date_labels(pd.Series(pd.to_datetime(at, unit="ms")))
    else:
        at = [float(e) for e in edges]
        texts = sh.spaced_numbers(at, sep=",")
        if view.bound.spec.encoding.x.scale == "log" and at[0] <= 0:
            # a step can start the first bin at zero, which a log axis has not
            values = ctx.full["x"].astype(float)
            at[0] = float(values[values > 0].min())

    top = np.zeros(len(edges) - 1)
    floor = 0.5 if (y := view.bound.spec.encoding.y) and y.scale == "log" else 0.0
    rows = []
    for (cat, _), count in zip(groups, counts):
        for i, n in enumerate(count):
            if n:
                row = {"x0": at[i], "x1": at[i + 1], "_bin": f"{texts[i]} – {texts[i + 1]}",
                       "count": int(n), "_y0": max(float(top[i]), floor),
                       "_y1": float(top[i] + n)}
                if cat is not None:
                    row["color"] = view.series[cat]
                rows.append(row)
        top += count

    x = view.position("x0")
    x["bin"] = "binned"
    low, high = _with_lines(view, at[0], at[-1])
    x["scale"] = {"domainMin": low, "domainMax": high, **x["scale"], "nice": False}
    y_def = view.measure("_y1")
    compact(y_def["axis"], pd.Series(top))
    encoding = {"x": x, "x2": {"field": "x1"}, "y": y_def, "y2": {"field": "_y0"}}
    view.color(encoding)
    tooltip = [{"field": "_bin", "type": "nominal", "title": view.xlabel},
               {"field": "count", "type": "quantitative", "title": view.ylabel}]
    if ctx.has_color:
        tooltip.append({"field": "color", "type": "nominal",
                        "title": view.bound.get("color").title})
    encoding["tooltip"] = tooltip
    mark = view.mark("bar", stroke=view.ink["surface"], strokeWidth=1,
                     binSpacing=0, **view.fill())
    return [Part(rows, mark, encoding)]


def box(view: View) -> list[Part]:
    ctx, pf = view.ctx, view.ctx.pf
    keys = [r for r in ("x", "facet") if r in ctx.full.columns]
    dodge = ctx.has_color and (
        ctx.full[keys + ["color"]].drop_duplicates().duplicated(keys).any()
        if keys else len(ctx.series) > 1)
    view.band_gap = 0.2 if dodge else 0.45  # matplotlib's box widths

    stats, outliers = [], []
    for cat in ctx.series or [None]:
        mine = pf if cat is None else pf[pf["color"] == cat]
        for value, label in view.categories.items():
            ys = mine["y"] if value is None else mine.loc[mine["x"] == value, "y"]
            ys = ys.dropna().to_numpy(dtype=float)
            if not len(ys):
                continue
            s = boxplot_stats(ys)[0]  # what `Axes.boxplot` draws
            key = {"x": label}
            if cat is not None:
                key["color"] = view.series[cat]
            stats.append({**key, "low": clean(float(s["whislo"])),
                          "q1": clean(float(s["q1"])), "median": clean(float(s["med"])),
                          "q3": clean(float(s["q3"])), "high": clean(float(s["whishi"])),
                          "n": len(ys)})
            outliers += [{**key, "y": clean(float(v))} for v in s["fliers"]]

    cat_axis, value_axis = view.screen("x"), view.screen("y")
    base = {cat_axis: view.category()}
    if dodge:
        base[f"{cat_axis}Offset"] = {"field": "color", "type": "nominal",
                                     "scale": {"domain": list(view.series.values())}}
    color: dict = {}
    view.color(color)

    def part(rows, mark, field, to=None, **channels):
        encoding = {**base, value_axis: view.measure(field), **channels}
        if to:
            encoding[f"{value_axis}2"] = {"field": to}
        return Part(rows, mark, encoding)

    tooltip = [{"field": f, "type": "quantitative", "title": t} for f, t in
               (("high", "upper whisker"), ("q3", "75%"), ("median", "median"),
                ("q1", "25%"), ("low", "lower whisker"), ("n", "rows"))]
    tooltip.insert(0, {"field": "x", "type": "nominal",
                       "title": view.xlabel or view.ylabel})
    if ctx.has_color:
        tooltip.insert(1, {"field": "color", "type": "nominal",
                           "title": view.bound.get("color").title})
    fill = view.fill()
    outline = dict(color) if color else {}
    cap = view.mark("tick", color=themes.INK_SOFT, thickness=1,
                    size=14 if dodge else 24,
                    orient="vertical" if view.horizontal else "horizontal")
    parts = [
        part(stats, view.mark("rule", color=themes.INK_SOFT), "low", "high"),
        part(stats, cap, "low"),
        part(stats, cap, "high"),
        part(stats, view.mark("bar", fillOpacity=0.45, strokeWidth=1.2,
                              **({"stroke": fill["color"]} if fill else {}), **fill),
             "q1", "q3", tooltip=tooltip, **outline),
        part(stats, view.mark("tick", color=view.ink["title"], thickness=2),
             "median", tooltip=tooltip),
    ]
    if outliers:
        parts.append(part(outliers, view.mark("point", filled=True, size=14,
                                              opacity=0.5, color=themes.INK_SOFT), "y"))
    return parts


# --------------------------------------------------------------------------
# Heatmap
# --------------------------------------------------------------------------


def heatmap(view: View) -> list[Part]:
    ctx, bound = view.ctx, view.bound
    xs = labels_for(_order(ctx, "x"), bound.get("x"))
    ys = labels_for(_order(ctx, "y"), bound.get("y"))
    rows = []
    for x, y, value in zip(ctx.pf["x"], ctx.pf["y"], ctx.pf["color"]):
        if (value := clean(float(value))) is not None:
            rows.append({"x": xs[x], "y": ys[y], "color": value})

    values = ctx.full["color"].astype(float)
    lo, hi = clean(float(values.min())), clean(float(values.max()))
    colors = _theme.ramp(bound.spec.encoding.color.scheme)
    title = view.style.legend_title or bound.get("color").title
    axes = {"x": view.category("x", "x", list(xs.values())),
            "y": view.category("y", "y", list(ys.values()))}
    legend = None
    if view.style.legend != "none":
        legend = {"orient": "right"}
        compact(legend, values)
    encoding = {
        **axes,
        "color": {"field": "color", "type": "quantitative", "title": title,
                  "scale": {"domain": [lo, hi], "range": colors}, "legend": legend},
        "tooltip": [{"field": "x", "type": "nominal", "title": view.xlabel},
                    {"field": "y", "type": "nominal", "title": view.ylabel},
                    {"field": "color", "type": "quantitative", "title": title}],
    }
    mark = {}
    grid = view.style.grid
    if "grid" in view.style.model_fields_set and grid != "none":
        mark = {"stroke": view.ink["surface"], "strokeWidth": 1}
    parts = [Part(rows, view.mark("rect", **mark), encoding)]

    if view.style.annotate:
        # one layer per ink: dark on light cells, white on dark ones
        span = (hi - lo) or 1.0
        inked: dict[str, list] = {}
        for row in rows:
            cell = colors[round((row["color"] - lo) / span * (len(colors) - 1))]
            inked.setdefault(_ink(cell), []).append(
                {**row, "_text": sh.fmt_number(row["color"])})
        for ink, labelled in inked.items():
            parts.append(Part(labelled, {"type": "text", "color": ink, "fontSize": 11},
                              {**axes, "text": {"field": "_text"}}))
    return parts


BUILDERS = {"bar": bar, "line": line, "area": area, "scatter": scatter,
            "hist": hist, "box": box, "heatmap": heatmap}


# --------------------------------------------------------------------------
# Reference lines and layers
# --------------------------------------------------------------------------


def reference_parts(view: View) -> list[Part]:
    """Dashed lines at the values asked for. Sharing the chart's scale is what
    widens the axis to show them."""
    parts = []
    for line_ in view.style.reference_lines or []:
        if side_by_side(view.bound.capability, line_.axis):
            continue
        axis = view.screen(line_.axis)
        value = (number_millis(line_.value) if isinstance(line_.value, str)
                 else line_.value)
        rows = [{"_at": value, "_text": line_.label}]
        # the same definition as the marks' axis, so title and scale agree
        shared = view.position("_at") if line_.axis == "x" else view.measure("_at")
        shared.pop("bin", None)
        parts.append(Part(rows, view.mark("rule", color=view.ink["label"],
                                          strokeDash=[5, 3], strokeWidth=1.2),
                          {axis: shared}))
        if not line_.label:
            continue
        if axis == "x":  # upright line: the label hangs from the top
            place = {"y": {"value": 0}}
            props = {"align": "left", "baseline": "top", "dx": 4, "dy": 4}
        else:
            place = {"x": {"value": "width"}}
            props = {"align": "right", "baseline": "bottom", "dx": -2, "dy": -3}
        parts.append(Part(rows, view.mark("text", color=view.ink["label"],
                                          fontSize=11, **props),
                          {axis: shared, **place, "text": {"field": "_text"}}))
    return parts


def layer_parts(view: View, base: list[Part],
                frames: list[pd.DataFrame]) -> tuple[list[Part], list[Part]]:
    """The base chart plus `layers`, split by the y axis they are read on."""
    ctx, bound = view.ctx, view.bound
    names = layering.labels(bound)
    colors = palettes.series_colors(palette_of(bound), len(names), ctx.mode)
    color = {"field": "_series", "type": "nominal",
             "title": driver._legend_title(bound),
             "scale": {"domain": names, "range": colors},
             "legend": view.legend(len(names))}

    # bars sit side by side: the base's, then each layer of bars
    bars = [i for i, la in enumerate(bound.layers, 1) if la.viz_type == "bar"]
    if bound.viz_type == "bar":
        bars.insert(0, 0)
    offset = {"field": "_series", "type": "nominal",
              "scale": {"domain": [names[i] for i in bars]}}
    unit = 1.0
    if not view.categorical:  # bars on a continuous axis: as wide as its spacing
        xs = ctx.pf["x"]
        numbers = np.asarray(millis(xs) if view.temporal else xs, dtype=float)
        gaps = np.diff(np.unique(numbers[np.isfinite(numbers)]))
        unit = float(gaps.min()) if len(gaps) else (MS_PER_DAY if view.temporal else 1.0)

    seen: set[int] = set()
    for part in base:
        if part.mark["type"] == "rule" or "color" in part.encoding:
            continue  # reference lines are not series
        if part.mark["type"] == "text":  # annotations sit beside their bar
            if part.rows and "y" in part.rows[0]:
                for row in part.rows:
                    row["_series"] = names[0]
                if bound.viz_type == "bar" and len(bars) > 1:
                    part.encoding["xOffset"] = offset
            continue
        if id(part.rows) not in seen:
            seen.add(id(part.rows))
            for row in part.rows:
                row["_series"] = names[0]
        part.mark.pop("color", None)
        part.encoding["color"] = color
        if bound.viz_type == "bar" and len(bars) > 1:
            part.encoding["xOffset"] = offset
    right_opts = right_axis(bound.spec)
    titles = ", ".join(dict.fromkeys(
        la.y.title for la in bound.layers if la.axis == "right"))
    left, right = list(base), []
    right_floor = _floor_of([f["y"] for la, f in zip(bound.layers, frames)
                             if la.axis == "right"] or [pd.Series(dtype=float)])
    for i, (layer, frame) in enumerate(zip(bound.layers, frames), 1):
        rows = view.rows(frame)
        rows = _finite(rows, "x", "y") if layer.viz_type != "line" else rows
        for row in rows:
            row["_series"] = names[i]
        if layer.axis == "right":
            scale = scale_of(right_opts["scale"], right_opts["domain"])
            scale["zero"] = right_opts["from_zero"] and scale.get("type") != "log"
            axis = {"grid": False, "orient": "right"}
            compact(axis, pd.concat(
                [f["y"] for la, f in zip(bound.layers, frames) if la.axis == "right"]))
            y = {"field": "y", "type": "quantitative", "title": titles,
                 "scale": scale, "axis": axis, "stack": None}
        else:
            y = view.measure()
        tooltip = [view.tooltip()[0],
                   {"field": "y", "type": "quantitative", "title": layer.y.title},
                   {"field": "_series", "type": "nominal", "title": "series"}]
        encoding = {"x": view.position(), "y": y, "color": color, "tooltip": tooltip}
        props: dict = {}
        if layer.viz_type == "bar":
            if y["scale"].get("type") == "log" and rows:
                floor = right_floor if layer.axis == "right" else view.floor
                for row in rows:
                    row["_y0"] = floor
                encoding["y2"] = {"field": "_y0"}
            if view.categorical:
                encoding["xOffset"] = offset
            else:  # an explicit span: this axis has no band to take a width from
                slot = layering.bar_slots(bound)[1][i - 1]
                for row in rows:
                    row["_x0"] = row["x"] + (slot[0] - slot[1] / 2) * unit
                    row["_x1"] = row["x"] + (slot[0] + slot[1] / 2) * unit
                    row["_xm"] = row["x"] + slot[0] * unit
                encoding["x"] = view.position("_x0")
                encoding["x2"] = {"field": "_x1"}
                encoding.setdefault("y2", {"datum": 0})
            kind = "bar"
        elif layer.viz_type == "scatter":
            kind, props = "point", {"filled": True, "size": DEFAULT_SIZE, "opacity": 1}
        else:
            kind = "line"
            props = {"strokeWidth": 2, "point": {"filled": True, "size": 70,
                                                 "opacity": 1 if len(rows) == 1 else 0}}
        marks = [Part(rows, view.mark(kind, **props), encoding)]
        if layer.viz_type == "area":
            marks.insert(0, Part(rows, view.mark("area", opacity=0.18),
                                 {k: v for k, v in encoding.items() if k != "tooltip"}))
        if view.style.annotate:
            channels = {k: v for k, v in encoding.items() if k in ("x", "y", "xOffset")}
            if layer.viz_type == "bar" and not view.categorical:
                channels["x"] = view.position("_xm")
            marks.append(_point_labels(view, _finite(rows, "y"), channels))
        (right if layer.axis == "right" else left).extend(marks)
    return left, right
